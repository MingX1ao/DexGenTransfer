from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from grasp_generator.models import GraspGeneratorOutput


@dataclass(frozen=True)
class GraspGeneratorLoss:
    total: torch.Tensor
    wrist: torch.Tensor
    mano: torch.Tensor
    diffusion: torch.Tensor
    wrist_diffusion: torch.Tensor
    mano_diffusion: torch.Tensor
    kl: torch.Tensor
    latent_alignment: torch.Tensor


def compute_grasp_generator_loss(
    output: GraspGeneratorOutput,
    batch: dict[str, torch.Tensor],
    *,
    wrist_weight: float = 1.0,
    mano_weight: float = 1.0,
    diffusion_weight: float = 0.0,
    kl_weight: float = 1e-3,
    latent_alignment_weight: float = 0.0,
    diffusion_noise: torch.Tensor | None = None,
) -> GraspGeneratorLoss:
    if diffusion_noise is None:
        wrist = output.noise_prediction.sum() * 0.0
        mano = output.noise_prediction.sum() * 0.0
    else:
        wrist_noise, mano_noise = torch.split(
            diffusion_noise,
            [batch["wrist_se3"].shape[-1], batch["mano_params"].shape[-1]],
            dim=-1,
        )
        wrist = F.mse_loss(output.wrist_noise_prediction, wrist_noise)
        mano = F.mse_loss(output.mano_noise_prediction, mano_noise)
    diffusion = float(wrist_weight) * wrist + float(mano_weight) * mano
    kl = _gaussian_kl(
        output.posterior_mu,
        output.posterior_logvar,
        output.prior_mu,
        output.prior_logvar,
    )
    latent_alignment = F.mse_loss(output.prior_mu, output.posterior_mu.detach())
    total = (
        float(diffusion_weight) * diffusion
        + float(kl_weight) * kl
        + float(latent_alignment_weight) * latent_alignment
    )
    return GraspGeneratorLoss(
        total=total,
        wrist=wrist,
        mano=mano,
        diffusion=diffusion,
        wrist_diffusion=wrist,
        mano_diffusion=mano,
        kl=kl,
        latent_alignment=latent_alignment,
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
