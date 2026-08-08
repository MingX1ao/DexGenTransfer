from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

@dataclass(frozen=True)
class RewardConfig:
    lift_success_threshold_m: float = 0.025
    success_reward: float = 1.0
    surface_contact_weight: float = 0.2
    closure_weight: float = 0.3
    penetration_weight: float = 0.0
    penetration_dead_zone_m: float = 0.004
    penetration_scale_m: float = 0.004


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
        antipodal_score = 0.0
        penetration_depth = float("inf")
    else:
        contact_feasibility = float(geometry.contact_feasibility)
        antipodal_score = float(geometry.antipodal_score)
        penetration_depth = float(geometry.max_penetration_depth_m)
    penetration_excess = max(
        0.0, penetration_depth - config.penetration_dead_zone_m
    )
    penetration_penalty = min(
        penetration_excess / config.penetration_scale_m, 1.0
    )
    terms = {
        "success": config.success_reward if success else 0.0,
        "surface_contact": config.surface_contact_weight * contact_feasibility,
        "closure": config.closure_weight * antipodal_score,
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
