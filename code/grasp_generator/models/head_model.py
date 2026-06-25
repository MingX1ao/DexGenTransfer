from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .heads import ManoOnlyHeadModel, HandEmbodimentHeadOutput


@dataclass(frozen=True)
class ManoHeadModelOutput:
    base_hand_target: torch.Tensor
    residual: torch.Tensor
    final_hand_target: torch.Tensor


class GraspGeneratorHeadModel(nn.Module):
    """Standalone embodiment head model trained after the MANO backbone."""

    def __init__(
        self,
        *,
        latent_dim: int = 384,
        mano_dim: int = 48,
        hand_dim: int = 22,
    ) -> None:
        super().__init__()
        self.head = ManoOnlyHeadModel(
            latent_dim=latent_dim,
            mano_dim=mano_dim,
            hand_dim=hand_dim,
        )

    def forward(
        self,
        *,
        latent: torch.Tensor,
        mano_params: torch.Tensor,
    ) -> ManoHeadModelOutput:
        output: HandEmbodimentHeadOutput = self.head(
            latent=latent,
            mano_params=mano_params,
        )
        return ManoHeadModelOutput(
            base_hand_target=output.base_hand_target,
            residual=output.residual,
            final_hand_target=output.final_hand_target,
        )
