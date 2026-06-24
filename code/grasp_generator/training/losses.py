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
    hand: torch.Tensor
    diffusion: torch.Tensor
    kl: torch.Tensor


def compute_grasp_generator_loss(
    output: GraspGeneratorOutput,
    batch: dict[str, torch.Tensor],
    *,
    wrist_weight: float = 1.0,
    mano_weight: float = 1.0,
    hand_weight: float = 0.1,
    diffusion_weight: float = 0.0,
    kl_weight: float = 1e-3,
    diffusion_noise: torch.Tensor | None = None,
) -> GraspGeneratorLoss:
    wrist = F.mse_loss(output.wrist_se3, batch["wrist_se3"])
    mano = F.mse_loss(output.mano_params, batch["mano_params"])
    hand = F.mse_loss(output.final_hand_target, batch["hand_target"])
    if diffusion_noise is None:
        diffusion = output.noise_prediction.sum() * 0.0
    else:
        diffusion = F.mse_loss(output.noise_prediction, diffusion_noise)
    kl = _standard_normal_kl(output.posterior_mu, output.posterior_logvar)
    total = (
        float(wrist_weight) * wrist
        + float(mano_weight) * mano
        + float(hand_weight) * hand
        + float(diffusion_weight) * diffusion
        + float(kl_weight) * kl
    )
    return GraspGeneratorLoss(
        total=total,
        wrist=wrist,
        mano=mano,
        hand=hand,
        diffusion=diffusion,
        kl=kl,
    )


def _standard_normal_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    if mu.shape != logvar.shape:
        raise ValueError("mu and logvar must have matching shape")
    return -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
