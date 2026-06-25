from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CriticHeadOutput:
    score: torch.Tensor


@dataclass(frozen=True)
class ManoRetargetHeadOutput:
    base_hand_target: torch.Tensor


@dataclass(frozen=True)
class ResidualRetargetHeadOutput:
    residual: torch.Tensor


@dataclass(frozen=True)
class HandEmbodimentHeadOutput:
    base_hand_target: torch.Tensor
    residual: torch.Tensor
    final_hand_target: torch.Tensor


class CriticHead(nn.Module):
    def __init__(self, *, latent_dim: int = 384) -> None:
        super().__init__()
        self.net = _HeadMLP(latent_dim, 1)

    def forward(self, latent: torch.Tensor) -> CriticHeadOutput:
        return CriticHeadOutput(score=self.net(latent))


class ManoRetargetHead(nn.Module):
    def __init__(self, *, mano_dim: int = 48, hand_dim: int = 22) -> None:
        super().__init__()
        if mano_dim <= 0:
            raise ValueError("mano_dim must be positive")
        if hand_dim <= 0:
            raise ValueError("hand_dim must be positive")
        mapping = _default_mano_to_shadow_mapping(hand_dim=hand_dim, mano_dim=mano_dim)
        self.register_buffer("mapping", mapping, persistent=False)
        self.hand_dim = hand_dim

    def forward(self, mano_params: torch.Tensor) -> ManoRetargetHeadOutput:
        if mano_params.ndim != 2 or mano_params.shape[-1] != self.mapping.shape[1]:
            raise ValueError(
                "mano_params must have shape "
                f"(B, {self.mapping.shape[1]}), got {tuple(mano_params.shape)}"
            )
        return ManoRetargetHeadOutput(base_hand_target=mano_params @ self.mapping.T)


class ResidualRetargetHead(nn.Module):
    def __init__(
        self,
        *,
        latent_dim: int = 384,
        mano_dim: int = 48,
        hand_dim: int = 22,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.mano_dim = mano_dim
        self.hand_dim = hand_dim
        self.net = _HeadMLP(latent_dim + mano_dim + hand_dim, hand_dim)

    def forward(
        self,
        *,
        latent: torch.Tensor,
        mano_params: torch.Tensor,
        base_hand_target: torch.Tensor,
    ) -> ResidualRetargetHeadOutput:
        _validate_2d("latent", latent, self.latent_dim)
        _validate_2d("mano_params", mano_params, self.mano_dim)
        _validate_2d("base_hand_target", base_hand_target, self.hand_dim)
        return ResidualRetargetHeadOutput(
            residual=self.net(torch.cat([latent, mano_params, base_hand_target], dim=-1))
        )


class HandEmbodimentHead(nn.Module):
    """Hand-specific head with deterministic retargeting plus learned residual."""

    def __init__(
        self,
        *,
        latent_dim: int = 384,
        mano_dim: int = 48,
        hand_dim: int = 22,
    ) -> None:
        super().__init__()
        self.retarget = ManoRetargetHead(mano_dim=mano_dim, hand_dim=hand_dim)
        self.residual = ResidualRetargetHead(
            latent_dim=latent_dim,
            mano_dim=mano_dim,
            hand_dim=hand_dim,
        )

    def forward(
        self,
        *,
        latent: torch.Tensor,
        mano_params: torch.Tensor,
    ) -> HandEmbodimentHeadOutput:
        base = self.retarget(mano_params).base_hand_target
        residual = self.residual(
            latent=latent,
            mano_params=mano_params,
            base_hand_target=base,
        ).residual
        return HandEmbodimentHeadOutput(
            base_hand_target=base,
            residual=residual,
            final_hand_target=base + residual,
        )


class ManoOnlyHeadModel(nn.Module):
    """Standalone MANO->hand head used in later-stage training."""

    def __init__(
        self,
        *,
        latent_dim: int = 384,
        mano_dim: int = 48,
        hand_dim: int = 22,
    ) -> None:
        super().__init__()
        self.retarget = ManoRetargetHead(mano_dim=mano_dim, hand_dim=hand_dim)
        self.residual = ResidualRetargetHead(
            latent_dim=latent_dim,
            mano_dim=mano_dim,
            hand_dim=hand_dim,
        )

    def forward(
        self,
        *,
        latent: torch.Tensor,
        mano_params: torch.Tensor,
    ) -> HandEmbodimentHeadOutput:
        base = self.retarget(mano_params).base_hand_target
        residual = self.residual(
            latent=latent,
            mano_params=mano_params,
            base_hand_target=base,
        ).residual
        return HandEmbodimentHeadOutput(
            base_hand_target=base,
            residual=residual,
            final_hand_target=base + residual,
        )


class _HeadMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        if in_dim <= 0:
            raise ValueError("in_dim must be positive")
        if out_dim <= 0:
            raise ValueError("out_dim must be positive")
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2:
            raise ValueError(f"values must have shape (B, C), got {tuple(values.shape)}")
        return self.net(values)


def _validate_2d(name: str, value: torch.Tensor, dim: int) -> None:
    if value.ndim != 2 or value.shape[-1] != dim:
        raise ValueError(f"{name} must have shape (B, {dim}), got {tuple(value.shape)}")


def _default_mano_to_shadow_mapping(*, hand_dim: int, mano_dim: int) -> torch.Tensor:
    mapping = torch.zeros(hand_dim, mano_dim, dtype=torch.float32)
    # MANO param layout in this package is global_orient(3) + hand_pose(45).
    # This deterministic base branch maps semantic finger flexion axes into
    # the 22D Shadow Hand-style target space; learned residuals handle the
    # remaining embodiment-specific correction.
    pairs = (
        (1, 3 + 2),
        (2, 6 + 2),
        (3, 9 + 2),
        (5, 12 + 2),
        (6, 15 + 2),
        (7, 18 + 2),
        (9, 30 + 2),
        (10, 33 + 2),
        (11, 36 + 2),
        (13, 21 + 2),
        (14, 24 + 2),
        (15, 27 + 2),
        (18, 39 + 2),
        (19, 42 + 2),
        (20, 45 + 2),
        (21, 45 + 2),
    )
    for hand_index, mano_index in pairs:
        if hand_index < hand_dim and mano_index < mano_dim:
            mapping[hand_index, mano_index] = 1.0
    return mapping
