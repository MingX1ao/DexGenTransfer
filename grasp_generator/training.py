"""Generator losses and exponential moving average."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from grasp_generator.models import GraspGeneratorOutput


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, *, decay: float = 0.999) -> None:
        if decay <= 0.0 or decay >= 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.decay = float(decay)
        self.shadow = OrderedDict(
            (name, param.detach().clone())
            for name, param in model.state_dict().items()
            if torch.is_floating_point(param)
        )

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for name, shadow_value in self.shadow.items():
            value = state[name]
            shadow_value.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "shadow": OrderedDict((name, value.clone()) for name, value in self.shadow.items()),
        }

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        state = model.state_dict()
        backup = OrderedDict((name, state[name].detach().clone()) for name in self.shadow)
        try:
            state.update(self.shadow)
            model.load_state_dict(state)
            yield
        finally:
            state = model.state_dict()
            state.update(backup)
            model.load_state_dict(state)


@dataclass(frozen=True)
class GraspGeneratorLoss:
    total: torch.Tensor
    grasp_pose: torch.Tensor
    hand_pose: torch.Tensor
    diffusion: torch.Tensor
    grasp_pose_diffusion: torch.Tensor
    hand_pose_diffusion: torch.Tensor
    posterior_diffusion: torch.Tensor
    posterior_grasp_pose_diffusion: torch.Tensor
    posterior_hand_pose_diffusion: torch.Tensor
    prior_diffusion: torch.Tensor
    prior_grasp_pose_diffusion: torch.Tensor
    prior_hand_pose_diffusion: torch.Tensor
    kl: torch.Tensor
    latent_alignment: torch.Tensor
    latent_logvar_alignment: torch.Tensor


def compute_grasp_generator_loss(
    output: GraspGeneratorOutput,
    batch: dict[str, torch.Tensor],
    *,
    grasp_pose_weight: float = 1.0,
    hand_pose_weight: float = 1.0,
    diffusion_weight: float = 0.0,
    kl_weight: float = 1e-3,
    latent_alignment_weight: float = 0.0,
    latent_logvar_alignment_weight: float = 0.0,
    prior_denoise_weight: float = 0.0,
    diffusion_noise: torch.Tensor | None = None,
) -> GraspGeneratorLoss:
    if diffusion_noise is None:
        posterior_grasp_pose = output.noise_prediction.sum() * 0.0
        posterior_hand_pose = output.noise_prediction.sum() * 0.0
        prior_grasp_pose = output.prior_noise_prediction.sum() * 0.0
        prior_hand_pose = output.prior_noise_prediction.sum() * 0.0
    else:
        grasp_pose_noise, hand_pose_noise = torch.split(
            diffusion_noise,
            [batch["grasp_pose"].shape[-1], batch["hand_pose"].shape[-1]],
            dim=-1,
        )
        posterior_grasp_pose = F.mse_loss(
            output.grasp_pose_noise_prediction,
            grasp_pose_noise,
        )
        posterior_hand_pose = F.mse_loss(output.hand_pose_noise_prediction, hand_pose_noise)
        prior_grasp_pose = F.mse_loss(
            output.prior_grasp_pose_noise_prediction,
            grasp_pose_noise,
        )
        prior_hand_pose = F.mse_loss(output.prior_hand_pose_noise_prediction, hand_pose_noise)
    posterior_diffusion = (
        float(grasp_pose_weight) * posterior_grasp_pose
        + float(hand_pose_weight) * posterior_hand_pose
    )
    prior_diffusion = (
        float(grasp_pose_weight) * prior_grasp_pose
        + float(hand_pose_weight) * prior_hand_pose
    )
    diffusion = posterior_diffusion + float(prior_denoise_weight) * prior_diffusion
    kl = _gaussian_kl(
        output.posterior_mu,
        output.posterior_logvar,
        output.prior_mu,
        output.prior_logvar,
    )
    latent_alignment = F.mse_loss(output.prior_mu, output.posterior_mu.detach())
    latent_logvar_alignment = F.mse_loss(output.prior_logvar, output.posterior_logvar.detach())
    total = (
        float(diffusion_weight) * diffusion
        + float(kl_weight) * kl
        + float(latent_alignment_weight) * latent_alignment
        + float(latent_logvar_alignment_weight) * latent_logvar_alignment
    )
    return GraspGeneratorLoss(
        total=total,
        grasp_pose=posterior_grasp_pose,
        hand_pose=posterior_hand_pose,
        diffusion=diffusion,
        grasp_pose_diffusion=posterior_grasp_pose,
        hand_pose_diffusion=posterior_hand_pose,
        posterior_diffusion=posterior_diffusion,
        posterior_grasp_pose_diffusion=posterior_grasp_pose,
        posterior_hand_pose_diffusion=posterior_hand_pose,
        prior_diffusion=prior_diffusion,
        prior_grasp_pose_diffusion=prior_grasp_pose,
        prior_hand_pose_diffusion=prior_hand_pose,
        kl=kl,
        latent_alignment=latent_alignment,
        latent_logvar_alignment=latent_logvar_alignment,
    )


def _gaussian_kl(
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mu: torch.Tensor,
    p_logvar: torch.Tensor,
) -> torch.Tensor:
    if q_mu.shape != q_logvar.shape or q_mu.shape != p_mu.shape or q_mu.shape != p_logvar.shape:
        raise ValueError("all Gaussian parameters must have matching shape")
    q_var = q_logvar.exp()
    p_var = p_logvar.exp()
    kl_per_dim = p_logvar - q_logvar + (q_var + (q_mu - p_mu).square()) / p_var - 1.0
    return 0.5 * torch.mean(kl_per_dim)
