from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    lift_height_m: float = 0.10
    lift_success_threshold_m: float = 0.025
    success_lift_bonus: float = 10.0
    grasp_after_close_bonus: float = 2.0
    lift_progress_weight: float = 2.0
    pose_failure_penalty: float = 2.0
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
    pose_failure = failure in {"pregrasp_pose_failure", "grasp_pose_failure"}
    early_termination = str(execution.execution_status) == "terminated_early"
    terms = {
        "success_lift_bonus": config.success_lift_bonus if success else 0.0,
        "grasp_after_close_bonus": (
            config.grasp_after_close_bonus
            if bool(execution.is_grasping_after_close)
            else 0.0
        ),
        "lift_progress": config.lift_progress_weight
        * min(lift_delta / config.lift_height_m, 1.0),
        "pose_failure": -config.pose_failure_penalty if pose_failure else 0.0,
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
    if "pregrasp" in reason:
        if "terminated_or_truncated" in reason:
            return "terminated_during_pregrasp"
        return "pregrasp_pose_failure"
    if reason.startswith("grasp_"):
        return "grasp_pose_failure"
    if "approach" in reason:
        return "terminated_during_approach"
    if any(phase in reason for phase in ("close", "settle", "contract")):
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
