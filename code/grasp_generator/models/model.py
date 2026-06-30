from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .decoder import GraspDiffusionDecoder
from .diffusion import DDPMSchedule
from .encoder import GraspEncoder
from .latent import PosteriorEncoder, PriorEncoder


@dataclass(frozen=True)
class GraspGeneratorOutput:
    latent: torch.Tensor
    condition_feature: torch.Tensor
    full_feature: torch.Tensor
    posterior_mu: torch.Tensor
    posterior_logvar: torch.Tensor
    prior_mu: torch.Tensor
    prior_logvar: torch.Tensor
    grasp_target: torch.Tensor
    mano_params: torch.Tensor
    wrist_se3: torch.Tensor
    noise_prediction: torch.Tensor
    wrist_noise_prediction: torch.Tensor
    mano_noise_prediction: torch.Tensor
    prior_noise_prediction: torch.Tensor
    prior_wrist_noise_prediction: torch.Tensor
    prior_mano_noise_prediction: torch.Tensor


class GraspGeneratorModel(nn.Module):
    def __init__(
        self,
        *,
        point_dim: int = 3,
        feature_dim: int = 384,
        latent_dim: int = 128,
        wrist_dim: int = 9,
        mano_param_dim: int = 48,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = GraspEncoder(
            point_dim=point_dim,
            latent_input_dim=feature_dim,
        )
        grasp_target_dim = wrist_dim + mano_param_dim
        self.posterior_encoder = PosteriorEncoder(
            feature_dim=feature_dim,
            grasp_target_dim=grasp_target_dim,
            latent_dim=latent_dim,
        )
        self.prior_encoder = PriorEncoder(
            feature_dim=feature_dim,
            latent_dim=latent_dim,
        )
        self.decoder = GraspDiffusionDecoder(
            condition_dim=feature_dim,
            latent_dim=latent_dim,
            wrist_dim=wrist_dim,
            mano_param_dim=mano_param_dim,
        )
        self.latent_dim = latent_dim
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for module in (self.encoder, self.decoder):
            for param in module.parameters():
                param.requires_grad_(False)

    def forward(
        self,
        partial_points: torch.Tensor,
        full_points: torch.Tensor,
        grasp_target: torch.Tensor,
        timesteps: torch.Tensor,
        noisy_grasp_target: torch.Tensor | None = None,
        sample_latent: bool = True,
    ) -> GraspGeneratorOutput:
        partial_encoded = self.encoder(partial_points)
        full_encoded = self.encoder(full_points)
        prior = self.prior_encoder(
            partial_feature=partial_encoded.latent_input,
            sample_latent=sample_latent,
        )
        posterior = self.posterior_encoder(
            full_feature=full_encoded.latent_input,
            grasp_target=grasp_target,
            sample_latent=sample_latent,
        )
        posterior_decoded = self.decoder(
            partial_encoded.latent_input,
            posterior.latent,
            timesteps,
            noisy_grasp_target=noisy_grasp_target,
        )
        prior_decoded = self.decoder(
            partial_encoded.latent_input,
            prior.latent,
            timesteps,
            noisy_grasp_target=noisy_grasp_target,
        )
        wrist_se3, mano_params = torch.split(
            grasp_target,
            [self.decoder.wrist_dim, self.decoder.mano_param_dim],
            dim=-1,
        )
        return GraspGeneratorOutput(
            latent=posterior.latent,
            condition_feature=partial_encoded.latent_input,
            full_feature=full_encoded.latent_input,
            posterior_mu=posterior.mu,
            posterior_logvar=posterior.logvar,
            prior_mu=prior.mu,
            prior_logvar=prior.logvar,
            grasp_target=grasp_target,
            mano_params=mano_params,
            wrist_se3=wrist_se3,
            noise_prediction=posterior_decoded.noise_prediction,
            wrist_noise_prediction=posterior_decoded.wrist_noise_prediction,
            mano_noise_prediction=posterior_decoded.mano_noise_prediction,
            prior_noise_prediction=prior_decoded.noise_prediction,
            prior_wrist_noise_prediction=prior_decoded.wrist_noise_prediction,
            prior_mano_noise_prediction=prior_decoded.mano_noise_prediction,
        )

    @torch.no_grad()
    def sample(
        self,
        partial_points: torch.Tensor,
        *,
        diffusion_schedule: DDPMSchedule | None = None,
        sample_latent: bool = True,
    ) -> GraspGeneratorOutput:
        partial_encoded = self.encoder(partial_points)
        if diffusion_schedule is None:
            diffusion_schedule = DDPMSchedule.create(device=partial_points.device)
        prior = self.prior_encoder(
            partial_feature=partial_encoded.latent_input,
            sample_latent=sample_latent,
        )
        latent = prior.latent
        grasp, final_decoded = self._sample_grasp_from_latent(
            condition_feature=partial_encoded.latent_input,
            latent=latent,
            diffusion_schedule=diffusion_schedule,
        )
        wrist_se3, mano_params = torch.split(
            grasp,
            [self.decoder.wrist_dim, self.decoder.mano_param_dim],
            dim=-1,
        )
        empty = torch.empty(
            0,
            dtype=partial_points.dtype,
            device=partial_points.device,
        )
        return GraspGeneratorOutput(
            latent=latent,
            condition_feature=partial_encoded.latent_input,
            full_feature=empty,
            posterior_mu=empty,
            posterior_logvar=empty,
            prior_mu=prior.mu,
            prior_logvar=prior.logvar,
            grasp_target=grasp,
            mano_params=mano_params,
            wrist_se3=wrist_se3,
            noise_prediction=final_decoded.noise_prediction,
            wrist_noise_prediction=final_decoded.wrist_noise_prediction,
            mano_noise_prediction=final_decoded.mano_noise_prediction,
            prior_noise_prediction=final_decoded.noise_prediction,
            prior_wrist_noise_prediction=final_decoded.wrist_noise_prediction,
            prior_mano_noise_prediction=final_decoded.mano_noise_prediction,
        )

    @torch.no_grad()
    def sample_posterior(
        self,
        partial_points: torch.Tensor,
        full_points: torch.Tensor,
        grasp_target: torch.Tensor,
        *,
        diffusion_schedule: DDPMSchedule | None = None,
        sample_latent: bool = False,
    ) -> GraspGeneratorOutput:
        partial_encoded = self.encoder(partial_points)
        full_encoded = self.encoder(full_points)
        if diffusion_schedule is None:
            diffusion_schedule = DDPMSchedule.create(device=partial_points.device)
        prior = self.prior_encoder(
            partial_feature=partial_encoded.latent_input,
            sample_latent=sample_latent,
        )
        posterior = self.posterior_encoder(
            full_feature=full_encoded.latent_input,
            grasp_target=grasp_target,
            sample_latent=sample_latent,
        )
        grasp, final_decoded = self._sample_grasp_from_latent(
            condition_feature=partial_encoded.latent_input,
            latent=posterior.latent,
            diffusion_schedule=diffusion_schedule,
        )
        wrist_se3, mano_params = torch.split(
            grasp,
            [self.decoder.wrist_dim, self.decoder.mano_param_dim],
            dim=-1,
        )
        return GraspGeneratorOutput(
            latent=posterior.latent,
            condition_feature=partial_encoded.latent_input,
            full_feature=full_encoded.latent_input,
            posterior_mu=posterior.mu,
            posterior_logvar=posterior.logvar,
            prior_mu=prior.mu,
            prior_logvar=prior.logvar,
            grasp_target=grasp,
            mano_params=mano_params,
            wrist_se3=wrist_se3,
            noise_prediction=final_decoded.noise_prediction,
            wrist_noise_prediction=final_decoded.wrist_noise_prediction,
            mano_noise_prediction=final_decoded.mano_noise_prediction,
            prior_noise_prediction=final_decoded.noise_prediction,
            prior_wrist_noise_prediction=final_decoded.wrist_noise_prediction,
            prior_mano_noise_prediction=final_decoded.mano_noise_prediction,
        )

    def _sample_grasp_from_latent(
        self,
        *,
        condition_feature: torch.Tensor,
        latent: torch.Tensor,
        diffusion_schedule: DDPMSchedule,
    ) -> tuple[torch.Tensor, object]:
        grasp = torch.randn(
            condition_feature.shape[0],
            self.decoder.grasp_target_dim,
            dtype=condition_feature.dtype,
            device=condition_feature.device,
        )
        decoded = None
        for step in reversed(range(diffusion_schedule.num_steps)):
            timesteps = torch.zeros(
                (condition_feature.shape[0],),
                dtype=torch.long,
                device=condition_feature.device,
            )
            timesteps.fill_(step)
            decoded = self.decoder(
                condition_feature,
                latent,
                timesteps,
                noisy_grasp_target=grasp,
            )
            grasp = diffusion_schedule.denoise_step(
                noisy=grasp,
                noise_prediction=decoded.noise_prediction,
                timesteps=timesteps,
            )
        if decoded is None:
            raise RuntimeError("diffusion schedule has no denoising steps")
        grasp = _project_wrist_rot6d(grasp, wrist_dim=self.decoder.wrist_dim)
        final_decoded = self.decoder(
            condition_feature,
            latent,
            torch.zeros(
                (condition_feature.shape[0],),
                dtype=torch.long,
                device=condition_feature.device,
            ),
            noisy_grasp_target=grasp,
        )
        return grasp, final_decoded


def _project_wrist_rot6d(grasp: torch.Tensor, *, wrist_dim: int) -> torch.Tensor:
    if wrist_dim < 9:
        raise ValueError("wrist_dim must include translation and 6D rotation")
    wrist = grasp[:, :wrist_dim]
    rotation = wrist[:, 3:9]
    first = torch.nn.functional.normalize(rotation[:, :3], dim=-1, eps=1e-8)
    second_raw = rotation[:, 3:6]
    second_raw = second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first
    second = torch.nn.functional.normalize(second_raw, dim=-1, eps=1e-8)
    projected_wrist = torch.cat([wrist[:, :3], first, second, wrist[:, 9:]], dim=-1)
    return torch.cat([projected_wrist, grasp[:, wrist_dim:]], dim=-1)
