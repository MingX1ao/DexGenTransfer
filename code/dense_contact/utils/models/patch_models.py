from __future__ import annotations

import torch
from torch import nn


class SurfacePatchEncoder(nn.Module):
    def __init__(self, in_dim: int = 6, hidden_dim: int = 128, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        if patch.ndim != 3:
            raise ValueError(f"patch must have shape (B, K, C), got {tuple(patch.shape)}")
        features = self.net(patch)
        return features.max(dim=1).values


class LocalPatchContactRegressor(nn.Module):
    def __init__(self, patch_dim: int = 6, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = SurfacePatchEncoder(patch_dim, hidden_dim=hidden_dim, out_dim=hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(patch)
        return self.head(latent).squeeze(-1)

