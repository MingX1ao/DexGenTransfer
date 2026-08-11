from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.distributions import Normal

from anygrasp_sapien.rl.observation import (
    PRIOR_LATENT_SIZE,
)
OBS_FIXED_SIZE = PRIOR_LATENT_SIZE + 3 + 3


@dataclass(frozen=True)
class ResidualPolicyConfig:
    hidden_sizes: tuple[int, ...] = (64, 64)
    initial_log_std: float = -1.6
    min_log_std: float = -4.0
    max_log_std: float = 0.0


class PolicyOutput(NamedTuple):
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


class SquashedNormal:
    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor) -> None:
        self.mean = mean
        self.normal = Normal(mean, log_std.exp())

    @property
    def deterministic_action(self) -> torch.Tensor:
        return torch.tanh(self.mean)

    def sample(self, *, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        raw_action = self.mean if deterministic else self.normal.rsample()
        action = torch.tanh(raw_action)
        return action, self._raw_log_prob(raw_action)

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        raw_action = torch.atanh(action.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        return self._raw_log_prob(raw_action)

    def _raw_log_prob(self, raw_action: torch.Tensor) -> torch.Tensor:
        correction = 2.0 * (
            math.log(2.0) - raw_action - torch.nn.functional.softplus(-2.0 * raw_action)
        )
        return (self.normal.log_prob(raw_action) - correction).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return self.normal.entropy().sum(dim=-1)


class ResidualActorCritic(nn.Module):
    """Actor-critic over the generator prior and complete robot hand target."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        config: ResidualPolicyConfig | None = None,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = ResidualPolicyConfig() if config is None else config
        if self.observation_dim < OBS_FIXED_SIZE:
            raise ValueError("observation_dim is too small for the residual observation")
        encoded_size = self.observation_dim
        self.actor = _make_mlp(
            encoded_size,
            self.action_dim,
            self.config.hidden_sizes,
            output_std=0.01,
            zero_output=True,
        )
        self.critic = _make_mlp(
            encoded_size,
            1,
            self.config.hidden_sizes,
            output_std=1.0,
        )
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), float(self.config.initial_log_std))
        )

    def _encode(self, observation: torch.Tensor) -> torch.Tensor:
        return observation

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)
        encoded = self._encode(observation.float())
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
        mean, log_std, value = self(observation)
        distribution = SquashedNormal(mean, log_std)
        action, log_prob = distribution.sample(deterministic=deterministic)
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            entropy=distribution.entropy(),
            value=value,
        )

    def get_action_and_value(
        self,
        observation: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self(observation)
        distribution = SquashedNormal(mean, log_std)
        if action is None:
            action, log_prob = distribution.sample()
        else:
            log_prob = distribution.log_prob(action)
        return action, log_prob, distribution.entropy(), value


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
        nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        previous = int(hidden_size)
    output = nn.Linear(previous, output_dim)
    nn.init.orthogonal_(output.weight, output_std)
    nn.init.zeros_(output.bias)
    if zero_output:
        nn.init.zeros_(output.weight)
    layers.append(output)
    return nn.Sequential(*layers)


ResidualPolicy = ResidualActorCritic
