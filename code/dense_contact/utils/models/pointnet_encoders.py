from __future__ import annotations

import torch
from torch import nn


class PointNetEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = 6,
        hidden_dim: int = 128,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3:
            raise ValueError(f"points must have shape (B, N, C), got {tuple(points.shape)}")
        if points.shape[-1] <= 0:
            raise ValueError(f"points last dimension must be positive, got {points.shape[-1]}")
        features = self.point_mlp(points)
        return features.max(dim=1).values


class ObjectRegionEncoder(nn.Module):
    def __init__(
        self,
        point_dim: int = 6,
        hidden_dim: int = 128,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.object_encoder = PointNetEncoder(point_dim, hidden_dim=hidden_dim, out_dim=out_dim)
        self.region_encoder = PointNetEncoder(point_dim, hidden_dim=hidden_dim, out_dim=out_dim)

    def encode_object(self, object_points: torch.Tensor) -> torch.Tensor:
        return self.object_encoder(object_points)

    def encode_region(self, region_points: torch.Tensor) -> torch.Tensor:
        return self.region_encoder(region_points)

    def forward(
        self,
        object_points: torch.Tensor,
        region_points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_object(object_points), self.encode_region(region_points)
