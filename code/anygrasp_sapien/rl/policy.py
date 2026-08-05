from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


@dataclass(frozen=True)
class ResidualPolicyConfig:
    """Architecture and initialization for the robot-space residual policy."""

    hidden_sizes: tuple[int, ...] = (256, 256)
    initial_log_std: float = -2.5
    min_log_std: float = -5.0
    max_log_std: float = 1.0
    contact_point_count: int = 0
    contact_point_feature_size: int = 4
    contact_state_size: int = 0
    contact_embedding_size: int = 128


class PolicyOutput(NamedTuple):
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


class SquashedNormal:
    """A diagonal Gaussian transformed to the bounded action interval."""

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor) -> None:
        self.mean = mean
        self.log_std = log_std
        self.normal = Normal(mean, log_std.exp())

    @property
    def deterministic_action(self) -> torch.Tensor:
        return torch.tanh(self.mean)

    def sample(self, *, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        pre_tanh = self.mean if deterministic else self.normal.rsample()
        action = torch.tanh(pre_tanh)
        return action, self._log_prob_from_pre_tanh(pre_tanh)

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        action = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pre_tanh = torch.atanh(action)
        return self._log_prob_from_pre_tanh(pre_tanh)

    def entropy(self) -> torch.Tensor:
        # Exact entropy of a tanh-transformed Gaussian has no closed form. The
        # base entropy is the stable and standard PPO exploration surrogate.
        return self.normal.entropy().sum(dim=-1)

    def _log_prob_from_pre_tanh(self, pre_tanh: torch.Tensor) -> torch.Tensor:
        log_det = 2.0 * (
            math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
        )
        return (self.normal.log_prob(pre_tanh) - log_det).sum(dim=-1)


class ResidualActorCritic(nn.Module):
    """Small actor-critic for one bounded robot-space residual action."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        config: ResidualPolicyConfig | None = None,
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = ResidualPolicyConfig() if config is None else config
        self.encoder = _ObservationEncoder(self.observation_dim, self.config)
        self.actor = _make_mlp(
            self.encoder.output_dim,
            self.action_dim,
            self.config.hidden_sizes,
            output_std=0.01,
            zero_output=True,
        )
        self.critic = _make_mlp(
            self.encoder.output_dim,
            1,
            self.config.hidden_sizes,
            output_std=1.0,
        )
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), float(self.config.initial_log_std))
        )

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observation = _check_observation(observation, self.observation_dim)
        encoded = self.encoder(observation)
        mean = self.actor(encoded)
        log_std = self.log_std.clamp(
            self.config.min_log_std, self.config.max_log_std
        ).expand_as(mean)
        value = self.critic(encoded).squeeze(-1)
        return mean, log_std, value

    def distribution(self, observation: torch.Tensor) -> SquashedNormal:
        mean, log_std, _ = self(observation)
        return SquashedNormal(mean, log_std)

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self(observation)[2]

    def action_mean(self, observation: torch.Tensor) -> torch.Tensor:
        return self.distribution(observation).deterministic_action

    @torch.no_grad()
    def act(self, observation: torch.Tensor, *, deterministic: bool = False) -> PolicyOutput:
        distribution = self.distribution(observation)
        action, log_prob = distribution.sample(deterministic=deterministic)
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            entropy=distribution.entropy(),
            value=self.value(observation),
        )

    def get_action_and_value(
        self,
        observation: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(observation)
        if action is None:
            action, log_prob = distribution.sample()
        else:
            log_prob = distribution.log_prob(action)
        return action, log_prob, distribution.entropy(), self.value(observation)


def _check_observation(observation: torch.Tensor, observation_dim: int) -> torch.Tensor:
    if observation.ndim == 1:
        observation = observation.unsqueeze(0)
    if observation.ndim != 2 or observation.shape[-1] != observation_dim:
        raise ValueError(
            f"observation must have shape (B, {observation_dim}), got "
            f"{tuple(observation.shape)}"
        )
    return observation.float()


class _ObservationEncoder(nn.Module):
    """PointNet-style contact-error encoder fused with compact hand state."""

    def __init__(self, observation_dim: int, config: ResidualPolicyConfig) -> None:
        super().__init__()
        self.point_count = int(config.contact_point_count)
        self.point_feature_size = int(config.contact_point_feature_size)
        self.state_size = int(config.contact_state_size)
        if self.point_count == 0:
            self.point_encoder = None
            self.state_encoder = None
            self.output_dim = observation_dim
            return
        expected = self.point_count * self.point_feature_size + self.state_size
        if expected != observation_dim:
            raise ValueError(
                "contact observation layout does not match observation_dim: "
                f"expected {expected}, got {observation_dim}"
            )
        embedding = int(config.contact_embedding_size)
        if embedding <= 0 or self.state_size <= 0:
            raise ValueError("contact embedding and state sizes must be positive")
        self.point_encoder = nn.Sequential(
            nn.Linear(self.point_feature_size, 64),
            nn.ReLU(),
            nn.Linear(64, embedding),
            nn.ReLU(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_size, 64),
            nn.ReLU(),
        )
        for module in (self.point_encoder, self.state_encoder):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    _init_linear(layer, math.sqrt(2.0))
        self.output_dim = embedding + 64

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if self.point_encoder is None:
            return observation
        split = self.point_count * self.point_feature_size
        points = observation[:, :split].reshape(
            observation.shape[0], self.point_count, self.point_feature_size
        )
        state = observation[:, split:]
        point_embedding = self.point_encoder(points).amax(dim=1)
        return torch.cat((point_embedding, self.state_encoder(state)), dim=1)


def _make_mlp(
    input_dim: int,
    output_dim: int,
    hidden_sizes: tuple[int, ...],
    *,
    output_std: float,
    zero_output: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for hidden_size in hidden_sizes:
        layer = nn.Linear(previous, int(hidden_size))
        _init_linear(layer, math.sqrt(2.0))
        layers.extend((layer, nn.Tanh()))
        previous = int(hidden_size)
    output = nn.Linear(previous, output_dim)
    if zero_output:
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
    else:
        _init_linear(output, output_std)
    layers.append(output)
    return nn.Sequential(*layers)


def _init_linear(layer: nn.Linear, std: float) -> None:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)


ResidualPolicy = ResidualActorCritic
SquashedGaussian = SquashedNormal
