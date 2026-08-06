from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    lift_height_m: float = 0.10
    lift_success_threshold_m: float = 0.025
    success_lift_bonus: float = 10.0
    # A small diagnostic bonus; successful lifting remains the main objective.
    grasp_after_close_bonus: float = 0.25
    lift_progress_weight: float = 3.0
    finger_contact_weight: float = 0.5
    finger_impulse_weight: float = 0.05
    multi_finger_bonus: float = 1.0
    palm_contact_penalty_weight: float = 0.1
    initial_collision_penalty: float = 2.0
    early_termination_penalty: float = 1.0
    residual_penalty_weight: float = 0.05
    retarget_penalty_weight: float = 0.1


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
    retarget_error: float,
    config: RewardConfig | None = None,
) -> GraspReward:
    config = RewardConfig() if config is None else config
    lift_delta = max(
        0.0,
        float(execution.final_object_height) - float(execution.initial_object_height),
    )
    success = bool(execution.is_grasping_after_lift) and (
        lift_delta >= config.lift_success_threshold_m
    )
    failure = None if success else classify_failure(execution, lift_delta, config)
    initial_collision = failure == "initial_collision"
    shaped_lift_delta = 0.0 if initial_collision else lift_delta
    early_termination = str(execution.execution_status) == "terminated_early"
    finger_count = int(getattr(execution, "max_finger_contact_count", 0))
    palm_count = int(getattr(execution, "max_palm_contact_count", 0))
    finger_impulse = float(getattr(execution, "max_finger_contact_impulse", 0.0))
    palm_impulse = float(getattr(execution, "max_palm_contact_impulse", 0.0))
    terms = {
        "success_lift_bonus": config.success_lift_bonus if success else 0.0,
        "grasp_after_close_bonus": (
            config.grasp_after_close_bonus
            if bool(execution.is_grasping_after_close)
            else 0.0
        ),
        "lift_progress": config.lift_progress_weight
        * min(shaped_lift_delta / config.lift_height_m, 1.0),
        "finger_contact": config.finger_contact_weight * min(finger_count, 5) / 5.0,
        "finger_contact_impulse": config.finger_impulse_weight * min(finger_impulse, 1.0),
        "multi_finger_contact": config.multi_finger_bonus if finger_count >= 2 else 0.0,
        "palm_contact_penalty": -config.palm_contact_penalty_weight * palm_count,
        "initial_collision": (
            -config.initial_collision_penalty if initial_collision else 0.0
        ),
        "early_termination": (
            -config.early_termination_penalty if early_termination else 0.0
        ),
        "residual_penalty": -config.residual_penalty_weight
        * float(np.linalg.norm(np.asarray(action, dtype=np.float32))),
        "retarget_penalty": -config.retarget_penalty_weight * max(0.0, retarget_error),
    }
    return GraspReward(
        total=float(sum(terms.values())),
        terms=terms,
        success=success,
        failure=failure,
    )


def classify_failure(
    execution: Any,
    lift_delta: float,
    config: RewardConfig,
) -> str:
    status = str(execution.execution_status)
    reason = str(execution.failure_reason or "")
    if status in {"invalid_action", "retarget_failure", "execution_exception"}:
        return status
    if status == "initial_collision" or "placement" in reason:
        if "terminated_or_truncated" in reason:
            return "terminated_during_placement"
        return "initial_collision"
    if any(phase in reason for phase in ("close", "settle")):
        return "terminated_during_close"
    if "lift" in reason:
        return "lost_during_lift"
    if status == "terminated_early":
        return "early_termination"
    if bool(execution.is_grasping_after_close):
        if lift_delta < config.lift_success_threshold_m:
            return "insufficient_lift"
        return "lost_during_lift"
    return "lost_after_close"
