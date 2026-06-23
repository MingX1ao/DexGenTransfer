from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GraspDiffusionDecoderOutput:
    grasp_target: torch.Tensor
    wrist_se3: torch.Tensor
    mano_params: torch.Tensor
    noise_prediction: torch.Tensor
    hidden: torch.Tensor


class GraspDiffusionDecoder(nn.Module):
    """Diffusion-style joint grasp decoder shell.

    The decoder models wrist and MANO parameters as one grasp target so the
    generated hand pose and wrist frame stay coupled.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 384,
        wrist_dim: int = 9,
        mano_param_dim: int = 48,
        hidden_dims: tuple[int, ...] = (512, 256, 256),
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if wrist_dim <= 0:
            raise ValueError("wrist_dim must be positive")
        if mano_param_dim <= 0:
            raise ValueError("mano_param_dim must be positive")
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty")
        self.latent_dim = latent_dim
        self.wrist_dim = wrist_dim
        self.mano_param_dim = mano_param_dim
        self.grasp_target_dim = wrist_dim + mano_param_dim
        self.backbone = _MLP(latent_dim + self.grasp_target_dim, hidden_dims)
        self.noise_head = nn.Linear(hidden_dims[-1], self.grasp_target_dim)
        self.target_head = nn.Linear(hidden_dims[-1], self.grasp_target_dim)

    def forward(
        self,
        latent: torch.Tensor,
        noisy_grasp_target: torch.Tensor | None = None,
    ) -> GraspDiffusionDecoderOutput:
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape (B, {self.latent_dim}), got {tuple(latent.shape)}"
            )
        if noisy_grasp_target is None:
            noisy_grasp_target = torch.zeros(
                latent.shape[0],
                self.grasp_target_dim,
                dtype=latent.dtype,
                device=latent.device,
            )
        if (
            noisy_grasp_target.ndim != 2
            or noisy_grasp_target.shape[-1] != self.grasp_target_dim
        ):
            raise ValueError(
                "noisy_grasp_target must have shape "
                f"(B, {self.grasp_target_dim}), got {tuple(noisy_grasp_target.shape)}"
            )
        hidden = self.backbone(torch.cat([latent, noisy_grasp_target], dim=-1))
        noise_prediction = self.noise_head(hidden)
        grasp_target = self.target_head(hidden)
        wrist_se3, mano_params = torch.split(
            grasp_target,
            [self.wrist_dim, self.mano_param_dim],
            dim=-1,
        )
        return GraspDiffusionDecoderOutput(
            grasp_target=grasp_target,
            wrist_se3=wrist_se3,
            mano_params=mano_params,
            noise_prediction=noise_prediction,
            hidden=hidden,
        )

    def sample(self, latent: torch.Tensor, steps: int = 1) -> torch.Tensor:
        if steps <= 0:
            raise ValueError("steps must be positive")
        params = torch.zeros(
            latent.shape[0],
            self.grasp_target_dim,
            dtype=latent.dtype,
            device=latent.device,
        )
        for _ in range(steps):
            params = self.forward(latent, params).grasp_target
        return params


# Backward-compatible names for earlier skeleton imports.
ManoDiffusionDecoder = GraspDiffusionDecoder
ManoDiffusionDecoderOutput = GraspDiffusionDecoderOutput


class _MLP(nn.Module):
    def __init__(self, in_dim: int, dims: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = in_dim
        for index, dim in enumerate(dims):
            layers.append(nn.Linear(current_dim, dim))
            if index != len(dims) - 1:
                layers.append(nn.ReLU(inplace=True))
            current_dim = dim
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)
