from __future__ import annotations

import torch
from torch import nn

from ..common.validation import validate_torch_tensor


class AffordanceQueryDecoder(nn.Module):
    def __init__(
        self,
        *,
        query_dim: int = 6,
        local_feature_dim: int = 64,
        global_feature_dim: int = 128,
        latent_dim: int = 32,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(
                query_dim + local_feature_dim + global_feature_dim + latent_dim,
                hidden_dim,
            ),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        query_points: torch.Tensor,
        query_normals: torch.Tensor,
        query_features: torch.Tensor,
        global_feature: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        validate_torch_tensor("query_points", query_points, ndim=3, last_dim=3)
        validate_torch_tensor("query_normals", query_normals, ndim=3, last_dim=3)
        validate_torch_tensor("query_features", query_features, ndim=3)
        validate_torch_tensor("global_feature", global_feature, ndim=2)
        validate_torch_tensor("latent", latent, ndim=2)
        if query_points.shape != query_normals.shape:
            raise ValueError("query_points and query_normals must have matching shape")
        if query_points.shape[:2] != query_features.shape[:2]:
            raise ValueError("query_features must match query batch and point dimensions")
        if global_feature.shape[0] != query_points.shape[0] or latent.shape[0] != query_points.shape[0]:
            raise ValueError("batch size mismatch between query tensors and conditioning features")

        query_input = torch.cat([query_points, query_normals], dim=-1)
        query_count = query_input.shape[1]
        global_expanded = global_feature.unsqueeze(1).expand(-1, query_count, -1)
        latent_expanded = latent.unsqueeze(1).expand(-1, query_count, -1)
        decoder_input = torch.cat(
            [query_input, query_features, global_expanded, latent_expanded],
            dim=-1,
        )
        return self.net(decoder_input).squeeze(-1)
