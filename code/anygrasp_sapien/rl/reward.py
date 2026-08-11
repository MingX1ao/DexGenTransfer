from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

@dataclass(frozen=True)
class RewardConfig:
    lift_success_threshold_m: float = 0.025
    success_reward: float = 2.0
    inner_contact_weight: float = 0.25
    inner_coverage_weight: float = 0.35
    closure_weight: float = 0.20
    undesired_contact_weight: float = 0.40
    penetration_weight: float = 0.30
    penetration_dead_zone_m: float = 0.004
    penetration_scale_m: float = 0.004

    def __post_init__(self) -> None:
        if self.lift_success_threshold_m <= 0.0:
            raise ValueError("lift_success_threshold_m must be positive")
        for name in (
            "success_reward",
            "inner_contact_weight",
            "inner_coverage_weight",
            "closure_weight",
            "undesired_contact_weight",
            "penetration_weight",
            "penetration_dead_zone_m",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.penetration_scale_m <= 0.0:
            raise ValueError("penetration_scale_m must be positive")


@dataclass(frozen=True)
class GraspReward:
    total: float
    terms: dict[str, float]
    success: bool
    failure: str | None


def compute_reward(
    execution: Any,
    *,
    action: np.ndarray,
    geometry: Any | None = None,
    config: RewardConfig | None = None,
) -> GraspReward:
    config = RewardConfig() if config is None else config
    final_lift = float(execution.final_object_height) - float(
        execution.initial_object_height
    )
    success = bool(execution.is_grasping_after_lift) and (
        final_lift >= config.lift_success_threshold_m
    )
    del action  # Kept in the API for compatibility with existing callers.
    if geometry is None:
        contact_feasibility = 0.0
        inner_contact_coverage = 0.0
        antipodal_score = 0.0
        undesired_contact_score = 1.0
        penetration_depth = float("inf")
    else:
        contact_feasibility = float(geometry.contact_feasibility)
        inner_contact_coverage = float(geometry.inner_contact_coverage)
        antipodal_score = float(geometry.antipodal_score)
        undesired_contact_score = float(geometry.undesired_contact_score)
        penetration_depth = float(geometry.max_penetration_depth_m)
    penetration_excess = max(
        0.0, penetration_depth - config.penetration_dead_zone_m
    )
    penetration_penalty = min(
        penetration_excess / config.penetration_scale_m, 1.0
    )
    terms = {
        "success": config.success_reward if success else 0.0,
        "inner_contact": config.inner_contact_weight * contact_feasibility,
        "inner_coverage": config.inner_coverage_weight * inner_contact_coverage,
        "closure": config.closure_weight * antipodal_score,
        "undesired_contact": (
            -config.undesired_contact_weight * undesired_contact_score
        ),
        "penetration": -config.penetration_weight * penetration_penalty,
    }
    return GraspReward(
        total=float(sum(terms.values())),
        terms={name: float(value) for name, value in terms.items()},
        success=success,
        failure=None if success else classify_failure(execution, final_lift, config),
    )


def classify_failure(
    execution: Any,
    lift_delta: float,
    config: RewardConfig,
) -> str:
    status = str(execution.execution_status)
    reason = str(execution.failure_reason or "")
    if status in {"invalid_action", "execution_exception"}:
        return status
    if "placement" in reason:
        return "terminated_during_placement"
    if any(phase in reason for phase in ("close", "settle")):
        return "terminated_during_close"
    if "lift" in reason:
        return "lost_during_lift"
    if bool(execution.is_grasping_after_close):
        if lift_delta < config.lift_success_threshold_m:
            return "insufficient_lift"
        return "lost_during_lift"
    return "lost_after_close"
