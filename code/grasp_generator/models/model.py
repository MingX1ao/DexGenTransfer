from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .decoder import GraspDiffusionDecoder
from .encoder import GraspEncoder
from .heads import (
    CriticHead,
    HandEmbodimentHead,
)


@dataclass(frozen=True)
class GraspGeneratorOutput:
    latent: torch.Tensor
    grasp_target: torch.Tensor
    mano_params: torch.Tensor
    wrist_se3: torch.Tensor
    critic_score: torch.Tensor
    base_hand_target: torch.Tensor
    residual: torch.Tensor
    final_hand_target: torch.Tensor


class GraspGeneratorModel(nn.Module):
    def __init__(
        self,
        *,
        point_dim: int = 3,
        context_dim: int = 18,
        latent_dim: int = 384,
        wrist_dim: int = 9,
        mano_param_dim: int = 48,
        hand_dim: int = 22,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = GraspEncoder(
            point_dim=point_dim,
            context_dim=context_dim,
            latent_input_dim=latent_dim,
        )
        self.decoder = GraspDiffusionDecoder(
            latent_dim=latent_dim,
            wrist_dim=wrist_dim,
            mano_param_dim=mano_param_dim,
        )
        self.critic_head = CriticHead(latent_dim=latent_dim)
        self.hand_head = HandEmbodimentHead(
            latent_dim=latent_dim,
            mano_dim=mano_param_dim,
            hand_dim=hand_dim,
        )
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for module in (self.encoder, self.decoder):
            for param in module.parameters():
                param.requires_grad_(False)

    def forward(
        self,
        points: torch.Tensor,
        context: torch.Tensor,
        noisy_grasp_target: torch.Tensor | None = None,
    ) -> GraspGeneratorOutput:
        encoded = self.encoder(points, context)
        decoded = self.decoder(
            encoded.latent_input,
            noisy_grasp_target=noisy_grasp_target,
        )
        critic = self.critic_head(encoded.latent_input)
        hand = self.hand_head(
            latent=encoded.latent_input,
            mano_params=decoded.mano_params,
        )
        return GraspGeneratorOutput(
            latent=encoded.latent_input,
            grasp_target=decoded.grasp_target,
            mano_params=decoded.mano_params,
            wrist_se3=decoded.wrist_se3,
            critic_score=critic.score,
            base_hand_target=hand.base_hand_target,
            residual=hand.residual,
            final_hand_target=hand.final_hand_target,
        )
