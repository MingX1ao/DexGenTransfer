from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..common.validation import validate_torch_tensor


@dataclass(frozen=True)
class ContactCVAEOutput:
    contact_logits: torch.Tensor
    posterior_mu: torch.Tensor
    posterior_logvar: torch.Tensor
    latent: torch.Tensor
    local_features: torch.Tensor
    global_feature: torch.Tensor


class ContactCVAEPointNet(nn.Module):
    """Contact2Grasp-style ContactCVAE for object contact-map generation."""

    def __init__(
        self,
        *,
        local_feature_dim: int = 64,
        global_feature_dim: int = 1024,
        latent_dim: int = 64,
        decoder_dims: tuple[int, ...] = (512, 256, 128),
    ) -> None:
        super().__init__()
        if local_feature_dim <= 0:
            raise ValueError("local_feature_dim must be positive")
        if global_feature_dim <= 0:
            raise ValueError("global_feature_dim must be positive")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if not decoder_dims:
            raise ValueError("decoder_dims must not be empty")

        self.local_feature_dim = local_feature_dim
        self.global_feature_dim = global_feature_dim
        self.latent_dim = latent_dim
        self.condition_encoder = _PointNetConditionEncoder(
            in_dim=3,
            local_feature_dim=local_feature_dim,
            global_feature_dim=global_feature_dim,
        )
        self.posterior_encoder = _PointNetGlobalEncoder(
            in_dim=4,
            global_feature_dim=global_feature_dim,
        )
        self.posterior_head = nn.Sequential(
            nn.Linear(global_feature_dim, decoder_dims[0]),
            nn.ReLU(inplace=True),
            nn.Linear(decoder_dims[0], latent_dim * 2),
        )
        self.decoder = _SharedMLP(
            local_feature_dim + global_feature_dim + latent_dim,
            (*decoder_dims, 1),
        )

    def forward(
        self,
        object_points: torch.Tensor,
        contact_map: torch.Tensor,
        *,
        sample_latent: bool = True,
    ) -> ContactCVAEOutput:
        validate_torch_tensor("object_points", object_points, ndim=3, last_dim=3)
        validate_torch_tensor("contact_map", contact_map, ndim=2)
        if object_points.shape[:2] != contact_map.shape:
            raise ValueError("contact_map must match object_points batch and point dimensions")

        local_features, global_feature = self.encode_condition(object_points)
        posterior_mu, posterior_logvar = self.encode_posterior(object_points, contact_map)
        latent = self._sample_latent(posterior_mu, posterior_logvar, sample_latent)
        contact_logits = self.decode_features(local_features, global_feature, latent)
        return ContactCVAEOutput(
            contact_logits=contact_logits,
            posterior_mu=posterior_mu,
            posterior_logvar=posterior_logvar,
            latent=latent,
            local_features=local_features,
            global_feature=global_feature,
        )

    def encode_condition(self, object_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        validate_torch_tensor("object_points", object_points, ndim=3, last_dim=3)
        return self.condition_encoder(object_points)

    def encode_posterior(
        self,
        object_points: torch.Tensor,
        contact_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        validate_torch_tensor("object_points", object_points, ndim=3, last_dim=3)
        validate_torch_tensor("contact_map", contact_map, ndim=2)
        if object_points.shape[:2] != contact_map.shape:
            raise ValueError("contact_map must match object_points batch and point dimensions")
        posterior_input = torch.cat([object_points, contact_map.unsqueeze(-1)], dim=-1)
        params = self.posterior_head(self.posterior_encoder(posterior_input))
        return self._split_params(params)

    def decode_features(
        self,
        local_features: torch.Tensor,
        global_feature: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        validate_torch_tensor("local_features", local_features, ndim=3)
        validate_torch_tensor("global_feature", global_feature, ndim=2)
        validate_torch_tensor("latent", latent, ndim=2)
        if local_features.shape[0] != global_feature.shape[0]:
            raise ValueError("local_features and global_feature must share batch dimension")
        if local_features.shape[0] != latent.shape[0]:
            raise ValueError("local_features and latent must share batch dimension")
        point_count = local_features.shape[1]
        global_expanded = global_feature.unsqueeze(1).expand(-1, point_count, -1)
        latent_expanded = latent.unsqueeze(1).expand(-1, point_count, -1)
        decoder_input = torch.cat([local_features, global_expanded, latent_expanded], dim=-1)
        return self.decoder(decoder_input).squeeze(-1)

    def decode_prior(
        self,
        object_points: torch.Tensor,
        *,
        sample_latent: bool = True,
    ) -> torch.Tensor:
        local_features, global_feature = self.encode_condition(object_points)
        latent = torch.zeros(
            object_points.shape[0],
            self.latent_dim,
            dtype=object_points.dtype,
            device=object_points.device,
        )
        if sample_latent:
            latent = torch.randn_like(latent)
        return self.decode_features(local_features, global_feature, latent)

    @staticmethod
    def _split_params(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if params.ndim != 2:
            raise ValueError(f"params must have shape (B, 2 * D), got {tuple(params.shape)}")
        if params.shape[-1] % 2 != 0:
            raise ValueError(f"params last dimension must be even, got {params.shape[-1]}")
        return torch.chunk(params, 2, dim=-1)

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
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)


class _PointNetConditionEncoder(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        local_feature_dim: int,
        global_feature_dim: int,
    ) -> None:
        super().__init__()
        self.local_mlp = _SharedMLP(in_dim, (64, local_feature_dim))
        self.global_mlp = _SharedMLP(local_feature_dim, (128, 256, global_feature_dim))

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        validate_torch_tensor("points", points, ndim=3)
        local_features = self.local_mlp(points)
        global_features = self.global_mlp(local_features).max(dim=1).values
        return local_features, global_features


class _PointNetGlobalEncoder(nn.Module):
    def __init__(self, *, in_dim: int, global_feature_dim: int) -> None:
        super().__init__()
        self.net = _SharedMLP(in_dim, (64, 128, 256, global_feature_dim))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        validate_torch_tensor("points", points, ndim=3)
        return self.net(points).max(dim=1).values


class _SharedMLP(nn.Module):
    def __init__(self, in_dim: int, dims: tuple[int, ...]) -> None:
        super().__init__()
        if in_dim <= 0:
            raise ValueError("in_dim must be positive")
        if not dims:
            raise ValueError("dims must not be empty")
        layers: list[nn.Module] = []
        current_dim = in_dim
        for index, dim in enumerate(dims):
            if dim <= 0:
                raise ValueError("MLP dimensions must be positive")
            layers.append(nn.Linear(current_dim, dim))
            if index != len(dims) - 1:
                layers.append(nn.ReLU(inplace=True))
            current_dim = dim
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError(f"values must have shape (B, N, C), got {tuple(values.shape)}")
        return self.net(values)
