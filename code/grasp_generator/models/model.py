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
        decoded = self.decoder(
            partial_encoded.latent_input,
            posterior.latent,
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
            noise_prediction=decoded.noise_prediction,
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
        grasp = torch.randn(
            partial_points.shape[0],
            self.decoder.grasp_target_dim,
            dtype=partial_points.dtype,
            device=partial_points.device,
        )
        decoded = None
        for step in reversed(range(diffusion_schedule.num_steps)):
            timesteps = torch.zeros(
                (partial_points.shape[0],),
                dtype=torch.long,
                device=partial_points.device,
            )
            timesteps.fill_(step)
            decoded = self.decoder(
                partial_encoded.latent_input,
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
        final_decoded = self.decoder(
            partial_encoded.latent_input,
            latent,
            torch.zeros(
                (partial_points.shape[0],),
                dtype=torch.long,
                device=partial_points.device,
            ),
            noisy_grasp_target=grasp,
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
        )
