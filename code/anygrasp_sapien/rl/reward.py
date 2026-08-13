from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    lift_success_threshold_m: float = 0.025
    success_reward: float = 5.0
    stable_grasp_reward: float = 0.5
    lift_weight: float = 2.0
    followed_hand_reward: float = 0.5
    contact_gain_weight: float = 0.15
    sustained_contact_weight: float = 0.05
    enclosure_weight: float = 0.1
    closing_progress_weight: float = 0.05
    object_motion_weight: float = 5.0
    palm_impulse_weight: float = 0.1
    penetration_weight: float = 0.2
    slip_weight: float = 5.0
    drop_weight: float = 5.0
    action_weight: float = 0.002
    action_delta_weight: float = 0.005
    enclosure_scale_m: float = 0.03
    penetration_dead_zone_m: float = 0.001
    penetration_scale_m: float = 0.004


@dataclass(frozen=True)
class GraspReward:
    total: float
    terms: dict[str, float]
    success: bool
    failure: str | None


def compute_transition_reward(
    *,
    phase: str,
    action: np.ndarray,
    previous_action: np.ndarray,
    previous_contact: dict[str, Any],
    contact: dict[str, Any],
    object_displacement_m: float,
    closing_progress: float,
    config: RewardConfig,
) -> tuple[float, dict[str, float]]:
    contact_gain = max(
        0, int(contact["finger_count"]) - int(previous_contact["finger_count"])
    )
    enclosure = min(
        float(contact["enclosure_extent_m"]) / config.enclosure_scale_m, 1.0
    )
    penetration = max(
        0.0, float(contact["penetration_depth_m"]) - config.penetration_dead_zone_m
    )
    terms = {
        "contact_gain": config.contact_gain_weight * contact_gain,
        "sustained_contact": (
            config.sustained_contact_weight
            if bool(contact["valid_grasp_contact"])
            else 0.0
        ),
        "enclosure": config.enclosure_weight * enclosure,
        "closing_progress": (
            config.closing_progress_weight * max(0.0, closing_progress)
            if phase == "close" and not bool(contact["valid_grasp_contact"])
            else 0.0
        ),
        "object_motion": -config.object_motion_weight * object_displacement_m,
        "palm_impulse": -config.palm_impulse_weight * min(
            float(contact["palm_impulse"]), 1.0
        ),
        "penetration": -config.penetration_weight * min(
            penetration / config.penetration_scale_m, 1.0
        ),
        "action": -config.action_weight * float(np.mean(np.square(action))),
        "action_delta": -config.action_delta_weight
        * float(np.mean(np.square(action - previous_action))),
    }
    return float(sum(terms.values())), terms


def compute_terminal_reward(
    execution: Any, *, config: RewardConfig
) -> GraspReward:
    lift = float(execution.final_object_height) - float(
        execution.initial_object_height
    )
    success = bool(execution.is_grasping_after_lift) and (
        lift >= config.lift_success_threshold_m
    )
    terms = {
        "success": config.success_reward if success else 0.0,
        "stable_grasp": (
            config.stable_grasp_reward
            if bool(execution.is_grasping_after_close)
            else 0.0
        ),
        "lift": config.lift_weight
        * np.clip(lift / config.lift_success_threshold_m, 0.0, 1.0),
        "followed_hand": (
            config.followed_hand_reward if bool(execution.object_followed_hand) else 0.0
        ),
        "slip": -config.slip_weight * float(execution.max_object_slip_m),
        "drop": -config.drop_weight * float(execution.lift_object_drop_m),
    }
    return GraspReward(
        total=float(sum(terms.values())),
        terms={name: float(value) for name, value in terms.items()},
        success=success,
        failure=None if success else classify_failure(execution, lift, config),
    )


def classify_failure(
    execution: Any, lift_delta: float, config: RewardConfig
) -> str:
    status = str(execution.execution_status)
    reason = str(execution.failure_reason or "")
    if status in {"invalid_action", "execution_exception"}:
        return status
    if "generator_target" in reason:
        return "terminated_during_generator_target"
    if "settle" in reason:
        return "terminated_during_settle"
    if "lift" in reason:
        return "terminated_during_lift"
    if not bool(execution.is_grasping_after_close):
        return "unstable_after_close"
    if lift_delta < config.lift_success_threshold_m:
        return "insufficient_lift"
    return "lost_during_lift"
