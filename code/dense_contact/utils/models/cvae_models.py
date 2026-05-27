from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .pointnet_encoders import ObjectRegionEncoder
from ..common.validation import validate_torch_tensor


@dataclass(frozen=True)
class RegionConditionedAffordanceCVAEOutput:
    query_logits: torch.Tensor
    posterior_mu: torch.Tensor
    posterior_logvar: torch.Tensor
    prior_mu: torch.Tensor
    prior_logvar: torch.Tensor
    latent: torch.Tensor
    c_global: torch.Tensor
    r_region_set: torch.Tensor


class RegionConditionedAffordanceCVAE(nn.Module):
    def __init__(
        self,
        *,
        point_dim: int = 6,
        feature_dim: int = 128,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        local_neighbor_count: int = 32,
        local_feature_dim: int = 64,
    ) -> None:
        super().__init__()
        if local_neighbor_count <= 0:
            raise ValueError("local_neighbor_count must be positive")
        self.local_neighbor_count = local_neighbor_count
        self.encoder = ObjectRegionEncoder(
            point_dim=point_dim,
            hidden_dim=hidden_dim,
            out_dim=feature_dim,
        )
        self.local_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, local_feature_dim),
            nn.ReLU(inplace=True),
        )
        self.posterior_head = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.prior_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.query_decoder = nn.Sequential(
            nn.Linear(feature_dim + latent_dim + local_feature_dim + 6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        region_points: torch.Tensor,
        region_normals: torch.Tensor,
        region_mask: torch.Tensor,
        query_points: torch.Tensor,
        query_normals: torch.Tensor,
        *,
        sample_latent: bool = True,
        use_posterior: bool = True,
    ) -> RegionConditionedAffordanceCVAEOutput:
        validate_torch_tensor("object_points", object_points, ndim=3, last_dim=3)
        validate_torch_tensor("object_normals", object_normals, ndim=3, last_dim=3)
        validate_torch_tensor("region_points", region_points, ndim=4, last_dim=3)
        validate_torch_tensor("region_normals", region_normals, ndim=4, last_dim=3)
        validate_torch_tensor("query_points", query_points, ndim=3, last_dim=3)
        validate_torch_tensor("query_normals", query_normals, ndim=3, last_dim=3)
        if region_mask.ndim != 2:
            raise ValueError(f"region_mask must have shape (B, R), got {tuple(region_mask.shape)}")
        if region_points.shape != region_normals.shape:
            raise ValueError("region_points and region_normals must have matching shape")
        if region_points.shape[:2] != region_mask.shape:
            raise ValueError("region_mask must match region_points batch and region dimensions")
        if not torch.any(region_mask):
            raise ValueError("region_mask must contain at least one valid region")

        object_input = torch.cat([object_points, object_normals], dim=-1)
        region_input = torch.cat([region_points, region_normals], dim=-1)
        c_global = self.encoder.encode_object(object_input)
        r_region_set = self._encode_region_set(region_input, region_mask)

        posterior_mu, posterior_logvar = self._split_params(
            self.posterior_head(torch.cat([c_global, r_region_set], dim=-1))
        )
        prior_mu, prior_logvar = self._split_params(self.prior_head(c_global))

        if use_posterior:
            latent = self._sample_latent(posterior_mu, posterior_logvar, sample_latent)
        else:
            latent = self._sample_latent(prior_mu, prior_logvar, sample_latent)

        query_logits = self.decode_query(
            query_points,
            query_normals,
            object_points,
            object_normals,
            c_global,
            latent,
        )
        return RegionConditionedAffordanceCVAEOutput(
            query_logits=query_logits,
            posterior_mu=posterior_mu,
            posterior_logvar=posterior_logvar,
            prior_mu=prior_mu,
            prior_logvar=prior_logvar,
            latent=latent,
            c_global=c_global,
            r_region_set=r_region_set,
        )

    def decode_query(
        self,
        query_points: torch.Tensor,
        query_normals: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        c_global: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        validate_torch_tensor("query_points", query_points, ndim=3, last_dim=3)
        validate_torch_tensor("query_normals", query_normals, ndim=3, last_dim=3)
        validate_torch_tensor("object_points", object_points, ndim=3, last_dim=3)
        validate_torch_tensor("object_normals", object_normals, ndim=3, last_dim=3)
        validate_torch_tensor("c_global", c_global, ndim=2)
        validate_torch_tensor("latent", latent, ndim=2)
        if query_points.shape != query_normals.shape:
            raise ValueError("query_points and query_normals must have matching shape")
        if object_points.shape != object_normals.shape:
            raise ValueError("object_points and object_normals must have matching shape")
        if c_global.shape[0] != query_points.shape[0] or latent.shape[0] != query_points.shape[0]:
            raise ValueError("batch size mismatch between query tensors and latent features")

        query_input = torch.cat([query_points, query_normals], dim=-1)
        local_features = self._encode_query_local_geometry(
            query_points,
            object_points,
            object_normals,
        )
        query_count = query_input.shape[1]
        global_expanded = c_global.unsqueeze(1).expand(-1, query_count, -1)
        latent_expanded = latent.unsqueeze(1).expand(-1, query_count, -1)
        decoder_input = torch.cat(
            [query_input, local_features, global_expanded, latent_expanded],
            dim=-1,
        )
        return self.query_decoder(decoder_input).squeeze(-1)

    def _encode_query_local_geometry(
        self,
        query_points: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
    ) -> torch.Tensor:
        neighbor_count = min(self.local_neighbor_count, object_points.shape[1])
        distances = torch.cdist(query_points, object_points)
        neighbor_indices = torch.topk(
            distances,
            k=neighbor_count,
            dim=-1,
            largest=False,
        ).indices
        gather_indices = neighbor_indices.unsqueeze(-1).expand(-1, -1, -1, 3)
        object_points_expanded = object_points.unsqueeze(1).expand(
            -1, query_points.shape[1], -1, -1,
        )
        object_normals_expanded = object_normals.unsqueeze(1).expand_as(object_points_expanded)
        neighbor_points = torch.gather(object_points_expanded, dim=2, index=gather_indices)
        neighbor_normals = torch.gather(object_normals_expanded, dim=2, index=gather_indices)
        relative_points = neighbor_points - query_points.unsqueeze(2)
        local_input = torch.cat([relative_points, neighbor_normals], dim=-1)
        local_point_features = self.local_encoder(local_input)
        return local_point_features.max(dim=2).values

    @staticmethod
    def _split_params(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if params.ndim != 2:
            raise ValueError(f"params must have shape (B, 2 * D), got {tuple(params.shape)}")
        if params.shape[-1] % 2 != 0:
            raise ValueError(f"params last dimension must be even, got {params.shape[-1]}")
        mu, logvar = torch.chunk(params, 2, dim=-1)
        return mu, logvar

    def _encode_region_set(
        self,
        region_input: torch.Tensor,
        region_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, region_count, point_count, feature_dim = region_input.shape
        flat_regions = region_input.reshape(batch_size * region_count, point_count, feature_dim)
        flat_features = self.encoder.encode_region(flat_regions)
        region_features = flat_features.reshape(batch_size, region_count, -1)
        mask = region_mask.to(device=region_features.device, dtype=region_features.dtype)
        valid_counts = mask.sum(dim=1, keepdim=True)
        if torch.any(valid_counts <= 0.0):
            raise ValueError("Each sample must contain at least one valid region")
        return (region_features * mask.unsqueeze(-1)).sum(dim=1) / valid_counts

    @staticmethod
    def _sample_latent(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        sample_latent: bool,
    ) -> torch.Tensor:
        if mu.shape != logvar.shape:
            raise ValueError("mu and logvar must have matching shape")
        if not sample_latent:
            return mu
        noise = torch.randn_like(mu)
        std = torch.exp(0.5 * logvar)
        return mu + noise * std
