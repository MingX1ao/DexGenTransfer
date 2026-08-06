from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from anygrasp_sapien.rl.policy import PolicyOutput, ResidualActorCritic


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 5e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_value_loss: bool = True
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    residual_anchor_coef: float = 0.001
    update_epochs: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 0.75
    normalize_advantages: bool = True
    target_kl: float | None = 0.05

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    rewards: torch.Tensor | None = None
    dones: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "RolloutBatch":
        return RolloutBatch(
            *(getattr(self, field).to(device) if getattr(self, field) is not None else None
              for field in (
                  "observations",
                  "actions",
                  "log_probs",
                  "values",
                  "returns",
                  "advantages",
                  "rewards",
                  "dones",
              ))
        )


@dataclass(frozen=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    anchor_loss: float
    approx_kl: float
    clip_fraction: float
    explained_variance: float
    learning_rate: float
    update_epochs: int
    stopped_early: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "losses/policy_loss": self.policy_loss,
            "losses/value_loss": self.value_loss,
            "losses/entropy": self.entropy,
            "losses/residual_anchor": self.anchor_loss,
            "losses/approx_kl": self.approx_kl,
            "losses/clip_fraction": self.clip_fraction,
            "losses/explained_variance": self.explained_variance,
            "charts/learning_rate": self.learning_rate,
            "charts/update_epochs": self.update_epochs,
            "charts/kl_early_stop": self.stopped_early,
        }


class ObservationNormalizer(nn.Module):
    """Running affine normalization stored directly in RL checkpoints."""

    schema_version = 2

    def __init__(
        self,
        observation_dim: int,
        *,
        clip: float = 10.0,
        point_count: int = 0,
        point_feature_size: int = 4,
    ) -> None:
        super().__init__()
        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive")
        self.observation_dim = int(observation_dim)
        self.clip = float(clip)
        self.point_count = int(point_count)
        self.point_feature_size = int(point_feature_size)
        point_dim = self.point_count * self.point_feature_size
        if self.point_count < 0 or self.point_feature_size <= 0 or point_dim > observation_dim:
            raise ValueError("invalid point observation layout")
        self.register_buffer("mean", torch.zeros(self.observation_dim))
        self.register_buffer("var", torch.ones(self.observation_dim))
        self.register_buffer("count", torch.zeros(self.observation_dim))

    @torch.no_grad()
    def update(self, observations: torch.Tensor | np.ndarray) -> None:
        values = torch.as_tensor(observations, dtype=torch.float32, device=self.mean.device)
        values = values.reshape(-1, self.observation_dim)
        if not len(values):
            return
        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)
        batch_count = torch.full_like(self.count, float(len(values)))
        if self.point_count:
            point_dim = self.point_count * self.point_feature_size
            point_values = values[:, :point_dim].reshape(
                -1, self.point_count, self.point_feature_size
            )
            shared_mean = point_values.reshape(-1, self.point_feature_size).mean(dim=0)
            shared_var = point_values.reshape(-1, self.point_feature_size).var(
                dim=0, unbiased=False
            )
            batch_mean[:point_dim] = shared_mean.repeat(self.point_count)
            batch_var[:point_dim] = shared_var.repeat(self.point_count)
            batch_count[:point_dim] = float(len(values) * self.point_count)
        if torch.all(self.count == 0):
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var.clamp_min(1e-6))
            self.count.copy_(batch_count)
            return
        delta = batch_mean - self.mean
        total = self.count + batch_count
        mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        correction = delta.square() * self.count * batch_count / total
        self.var.copy_((m_a + m_b + correction) / total.clamp_min(1.0))
        self.mean.copy_(mean)
        self.count.copy_(total)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        values = observations.float()
        normalized = (values - self.mean) / self.var.clamp_min(1e-6).sqrt()
        return normalized.clamp(-self.clip, self.clip)

    def contract(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "type": "running_mean_variance",
            "observation_dim": self.observation_dim,
            "clip": self.clip,
            "point_count": self.point_count,
            "point_feature_size": self.point_feature_size,
        }


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor | float,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE for [time, batch] rollouts, including one-step episodes."""

    rewards = rewards.float()
    values = values.float()
    dones = dones.float()
    squeeze = rewards.ndim == 1
    if squeeze:
        rewards, values, dones = (
            item.unsqueeze(-1) for item in (rewards, values, dones)
        )
    if rewards.ndim != 2 or values.shape != rewards.shape or dones.shape != rewards.shape:
        raise ValueError("rewards, values, and dones must have matching [T, B] shapes")
    last_value = torch.as_tensor(last_value, dtype=values.dtype, device=values.device)
    last_value = last_value.reshape(-1)
    if last_value.numel() not in (1, rewards.shape[1]):
        raise ValueError("last_value must contain one value or one value per batch item")
    if last_value.numel() == 1:
        last_value = last_value.expand(rewards.shape[1])
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(rewards.shape[1], dtype=rewards.dtype, device=rewards.device)
    for index in reversed(range(rewards.shape[0])):
        next_value = last_value if index == rewards.shape[0] - 1 else values[index + 1]
        nonterminal = 1.0 - dones[index]
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[index] = gae
    returns = advantages + values
    if squeeze:
        return advantages[:, 0], returns[:, 0]
    return advantages, returns


def make_rollout_batch(
    observations: torch.Tensor | np.ndarray,
    actions: torch.Tensor | np.ndarray,
    log_probs: torch.Tensor | np.ndarray,
    rewards: torch.Tensor | np.ndarray,
    dones: torch.Tensor | np.ndarray,
    values: torch.Tensor | np.ndarray,
    last_value: torch.Tensor | float = 0.0,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> RolloutBatch:
    tensors = [torch.as_tensor(value, dtype=torch.float32) for value in (
        observations, actions, log_probs, rewards, dones, values
    )]
    observations_t, actions_t, log_probs_t, rewards_t, dones_t, values_t = tensors
    advantages, returns = compute_gae(
        rewards_t,
        values_t,
        dones_t,
        last_value,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    if observations_t.ndim == 3:
        observations_t = observations_t.reshape(-1, observations_t.shape[-1])
        actions_t = actions_t.reshape(-1, actions_t.shape[-1])
        log_probs_t = log_probs_t.reshape(-1)
        values_t = values_t.reshape(-1)
        returns = returns.reshape(-1)
        advantages = advantages.reshape(-1)
    return RolloutBatch(
        observations=observations_t,
        actions=actions_t,
        log_probs=log_probs_t.reshape(-1),
        values=values_t.reshape(-1),
        returns=returns.reshape(-1),
        advantages=advantages.reshape(-1),
        rewards=rewards_t,
        dones=dones_t,
    )


class PPOTrainer:
    """PPO update glue for the terminal macro-action environment."""

    def __init__(
        self,
        policy: ResidualActorCritic,
        *,
        config: PPOConfig | None = None,
        normalizer: ObservationNormalizer | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.policy = policy
        self.config = PPOConfig() if config is None else config
        self.normalizer = normalizer
        self.optimizer = optimizer or torch.optim.Adam(
            policy.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self.update_count = 0

    @property
    def device(self) -> torch.device:
        return next(self.policy.parameters()).device

    def observe(self, observations: torch.Tensor | np.ndarray) -> None:
        if self.normalizer is not None:
            self.normalizer.update(observations)

    @torch.no_grad()
    def act(
        self,
        observations: torch.Tensor | np.ndarray,
        *,
        deterministic: bool = False,
    ) -> PolicyOutput:
        values = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        )
        if self.normalizer is not None:
            values = self.normalizer(values)
        return self.policy.act(values, deterministic=deterministic)

    def update(
        self,
        batch: RolloutBatch,
        *,
        normalize_observations: bool = True,
    ) -> PPOUpdateMetrics:
        observations = batch.observations.float().to(self.device)
        if self.normalizer is not None and normalize_observations:
            observations = self.normalizer(observations)
        actions = batch.actions.float().to(self.device)
        old_log_probs = batch.log_probs.float().reshape(-1).to(self.device)
        old_values = batch.values.float().reshape(-1).to(self.device)
        returns = batch.returns.float().reshape(-1).to(self.device)
        advantages = batch.advantages.float().reshape(-1).to(self.device)
        if observations.ndim != 2 or observations.shape[0] != actions.shape[0]:
            raise ValueError("rollout observations and actions must have matching batch size")
        if self.config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        indices = np.arange(observations.shape[0])
        minibatch_size = max(1, min(self.config.minibatch_size, len(indices)))
        metrics: list[tuple[float, float, float, float]] = []
        approx_kl = 0.0
        clip_fraction = 0.0
        epochs_completed = 0
        stopped_early = False
        for epoch in range(self.config.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(indices), minibatch_size):
                mb = torch.as_tensor(
                    indices[start : start + minibatch_size],
                    dtype=torch.long,
                    device=self.device,
                )
                _, new_log_prob, entropy, new_value = self.policy.get_action_and_value(
                    observations[mb], actions[mb]
                )
                log_ratio = new_log_prob - old_log_probs[mb]
                ratio = log_ratio.exp()
                mb_advantages = advantages[mb]
                policy_loss = -torch.minimum(
                    mb_advantages * ratio,
                    mb_advantages * ratio.clamp(
                        1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                    ),
                ).mean()
                new_value = new_value.reshape(-1)
                if self.config.clip_value_loss:
                    clipped_value = old_values[mb] + (
                        new_value - old_values[mb]
                    ).clamp(-self.config.clip_coef, self.config.clip_coef)
                    value_loss = 0.5 * torch.maximum(
                        (new_value - returns[mb]).square(),
                        (clipped_value - returns[mb]).square(),
                    ).mean()
                else:
                    value_loss = 0.5 * (new_value - returns[mb]).square().mean()
                anchor_loss = self.policy.action_mean(observations[mb]).square().mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy.mean()
                    + self.config.residual_anchor_coef * anchor_loss
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                metrics.append(
                    (
                        float(policy_loss.item()),
                        float(value_loss.item()),
                        float(entropy.mean().item()),
                        float(anchor_loss.item()),
                    )
                )
            epochs_completed = epoch + 1
            with torch.no_grad():
                _, current_log_probs, _, _ = self.policy.get_action_and_value(
                    observations, actions
                )
                full_log_ratio = current_log_probs - old_log_probs
                full_ratio = full_log_ratio.exp()
                approx_kl = float(
                    ((full_ratio - 1.0) - full_log_ratio).mean().item()
                )
                clip_fraction = float(
                    (
                        full_ratio.sub(1.0).abs() > self.config.clip_coef
                    ).float().mean().item()
                )
            if (
                self.config.target_kl is not None
                and approx_kl > self.config.target_kl
            ):
                stopped_early = epochs_completed < self.config.update_epochs
                break
        if not metrics:
            raise ValueError("rollout batch is empty")
        self.update_count += 1
        values_np = old_values.detach().cpu().numpy()
        returns_np = returns.detach().cpu().numpy()
        variance = float(np.var(returns_np))
        explained_variance = (
            0.0
            if variance == 0.0
            else 1.0 - float(np.var(returns_np - values_np)) / variance
        )
        mean_metrics = np.asarray(metrics, dtype=np.float64).mean(axis=0)
        return PPOUpdateMetrics(
            policy_loss=float(mean_metrics[0]),
            value_loss=float(mean_metrics[1]),
            entropy=float(mean_metrics[2]),
            anchor_loss=float(mean_metrics[3]),
            approx_kl=approx_kl,
            clip_fraction=clip_fraction,
            explained_variance=explained_variance,
            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
            update_epochs=epochs_completed,
            stopped_early=stopped_early,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "config": self.config.as_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.update_count = int(state.get("update_count", 0))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
