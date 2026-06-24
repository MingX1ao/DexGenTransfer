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


def compute_grasp_generator_loss(
    output: GraspGeneratorOutput,
    batch: dict[str, torch.Tensor],
    *,
    wrist_weight: float = 1.0,
    mano_weight: float = 1.0,
    hand_weight: float = 0.1,
    diffusion_weight: float = 0.0,
    diffusion_noise: torch.Tensor | None = None,
) -> GraspGeneratorLoss:
    wrist = F.mse_loss(output.wrist_se3, batch["wrist_se3"])
    mano = F.mse_loss(output.mano_params, batch["mano_params"])
    hand = F.mse_loss(output.final_hand_target, batch["hand_target"])
    if diffusion_noise is None:
        diffusion = output.noise_prediction.sum() * 0.0
    else:
        diffusion = F.mse_loss(output.noise_prediction, diffusion_noise)
    total = (
        float(wrist_weight) * wrist
        + float(mano_weight) * mano
        + float(hand_weight) * hand
        + float(diffusion_weight) * diffusion
    )
    return GraspGeneratorLoss(
        total=total,
        wrist=wrist,
        mano=mano,
        hand=hand,
        diffusion=diffusion,
    )

