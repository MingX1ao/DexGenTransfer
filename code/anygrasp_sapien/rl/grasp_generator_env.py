from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.error import ResetNeeded

from anygrasp_sapien.control.free_hand_execute import (
    FreeHandExecutionConfig,
    execute_free_hand_grasp,
    free_hand_joint_limits,
)
from anygrasp_sapien.rl.action_transform import (
    RobotHandTarget,
    RobotResidualLimits,
    RobotResidualTransform,
)
from anygrasp_sapien.rl.observation import GraspRlObservation, ObservationPacker
from anygrasp_sapien.rl.reward import RewardConfig, compute_reward


class GraspGeneratorEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(
        self,
        *,
        simulation_env: gym.Env,
        scene_points_fn: Callable[[gym.Env, Any], np.ndarray],
        generator_runtime: Any,
        action_transform: RobotResidualTransform,
        executor: Callable[..., Any],
        camera_names: tuple[str, ...] = (),
        execution_config: FreeHandExecutionConfig | None = None,
        reward_config: RewardConfig | None = None,
        condition_feature_size: int = 384,
        prior_size: int = 128,
        mano_grasp_size: int = 51,
    ) -> None:
        self.simulation_env = simulation_env
        self.scene_points_fn = scene_points_fn
        self.generator_runtime = generator_runtime
        self.action_transform = action_transform
        self.executor = executor
        self.camera_names = list(camera_names)
        self.execution_config = execution_config or FreeHandExecutionConfig(
            lift_height_m=0.10
        )
        self.reward_config = reward_config or RewardConfig()
        if self.execution_config.lift_height_m != self.reward_config.lift_height_m:
            raise ValueError("execution and reward lift heights must match")
        self.observation_packer = ObservationPacker(action_transform)
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(action_transform.action_size,), dtype=np.float32
        )
        observation_size = (
            int(condition_feature_size)
            + 2 * int(prior_size)
            + int(mano_grasp_size)
            + len(action_transform.joint_names)
            + 13
        )
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(observation_size,), dtype=np.float32
        )
        self._generated = None
        self._baseline_target = None
        self._observation = None
        self._episode_done = True

    @classmethod
    def from_runtime(
        cls,
        *,
        simulation_env: gym.Env,
        scene_points_fn: Callable[[gym.Env, Any], np.ndarray],
        generator_runtime: Any,
        residual_limits: RobotResidualLimits | None = None,
        **kwargs,
    ) -> "GraspGeneratorEnv":
        joint_names = generator_runtime.retargeter.robot_joint_names
        action_transform = RobotResidualTransform(
            joint_names=joint_names,
            joint_limits=free_hand_joint_limits(simulation_env, joint_names),
            limits=residual_limits,
        )
        return cls(
            simulation_env=simulation_env,
            scene_points_fn=scene_points_fn,
            generator_runtime=generator_runtime,
            action_transform=action_transform,
            executor=execute_free_hand_grasp,
            **kwargs,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        simulator_observation, simulator_info = self.simulation_env.reset(
            seed=seed, options=options
        )
        scene_points = self.scene_points_fn(
            self.simulation_env, simulator_observation
        )
        self._generated = self.generator_runtime.run(scene_points)
        self._baseline_target = RobotHandTarget(
            root_translation=self._generated.robot_trans,
            root_orientation=self._generated.robot_global_orient,
            joints=self._generated.robot_joints,
            joint_names=tuple(self._generated.robot_joint_names),
        )
        packed = self.observation_packer.pack(_runtime_observation(self._generated))
        if packed.shape != self.observation_space.shape:
            raise ValueError(
                f"packed observation has shape {packed.shape}, expected "
                f"{self.observation_space.shape}"
            )
        self._observation = packed
        self._episode_done = False
        return packed.copy(), simulator_info

    def step(self, action: np.ndarray):
        if self._episode_done:
            raise ResetNeeded("reset must be called before each macro action")

        action = np.asarray(action, dtype=np.float32)
        invalid_reason = _invalid_action_reason(action, self.action_space)
        exception = None
        if invalid_reason is not None:
            execution = _failed_execution("invalid_action")
        else:
            try:
                corrected = self.action_transform.apply(self._baseline_target, action)
                execution = self.executor(
                    self.simulation_env,
                    refined_hand_trans_world=corrected.root_translation,
                    refined_hand_global_orient_world=corrected.root_orientation,
                    refined_hand_joints=corrected.joints,
                    refined_hand_joint_names=list(corrected.joint_names),
                    object_center_world=self._generated.object_center,
                    camera_names=self.camera_names,
                    config=self.execution_config,
                )
            except Exception as error:
                exception = error
                execution = _failed_execution("execution_exception")
        reward = compute_reward(
            execution,
            action=(
                action
                if invalid_reason is None
                else np.zeros(self.action_space.shape, dtype=np.float32)
            ),
            retarget_error=_retarget_error(self._generated.retarget_fit_error),
            config=self.reward_config,
        )
        info = {
            "success": reward.success,
            "failure": reward.failure,
            "reward_terms": reward.terms,
            "execution": execution,
        }
        if invalid_reason is not None:
            info["invalid_action_reason"] = invalid_reason
        if exception is not None:
            info["execution_exception"] = {
                "type": type(exception).__name__,
                "message": str(exception),
            }
        self._episode_done = True
        return self._observation.copy(), reward.total, True, False, info

    def render(self):
        return self.simulation_env.render()

    def contract(self) -> dict[str, Any]:
        if self._generated is None:
            raise ResetNeeded("reset must be called before reading the contract")
        runtime_observation = _runtime_observation(self._generated)
        return {
            "observation_dim": int(self.observation_space.shape[0]),
            "action_dim": int(self.action_space.shape[0]),
            "observation": self.observation_packer.contract(runtime_observation),
            "action": self.action_transform.contract(),
            "execution": {
                "mode": "free_hand_spawn_at_generated_root",
                "lift_height_m": float(self.execution_config.lift_height_m),
                "placement_steps": int(self.execution_config.placement_steps),
                "close_steps": int(self.execution_config.close_steps),
                "settle_steps": int(self.execution_config.settle_steps),
                "contract_steps": int(self.execution_config.contract_steps),
                "lift_steps": int(self.execution_config.lift_steps),
            },
            "reward": {
                "lift_height_m": float(self.reward_config.lift_height_m),
                "lift_success_threshold_m": float(
                    self.reward_config.lift_success_threshold_m
                ),
            },
        }

    def close(self) -> None:
        self.simulation_env.close()


def _runtime_observation(generated: Any) -> GraspRlObservation:
    extent = np.ptp(np.asarray(generated.object_points), axis=0)
    selected = int(generated.metadata["segmentation_selected_point_count"])
    total = int(generated.metadata["segmentation_input_point_count"])
    return GraspRlObservation(
        condition_feature=generated.condition_feature,
        prior_mu=generated.prior_mu,
        prior_logvar=generated.prior_logvar,
        normalized_mano_grasp=generated.normalized_mano_grasp,
        robot_target=RobotHandTarget(
            root_translation=generated.robot_trans,
            root_orientation=generated.robot_global_orient,
            joints=generated.robot_joints,
            joint_names=tuple(generated.robot_joint_names),
        ),
        object_bbox_center=generated.object_center,
        object_bbox_extent=extent,
        selected_point_fraction=selected / total,
    )


def _retarget_error(fit_error: dict[str, float]) -> float:
    return float(fit_error.get("weighted_landmark_rmse_m", 0.0))


def _invalid_action_reason(action: np.ndarray, space: gym.spaces.Box) -> str | None:
    if action.shape != space.shape:
        return f"expected shape {space.shape}, got {action.shape}"
    if not np.isfinite(action).all():
        return "action contains non-finite values"
    if np.any(action < space.low) or np.any(action > space.high):
        return "action is outside [-1, 1]"
    return None


@dataclass(frozen=True)
class _FailedExecution:
    frames_by_camera: dict[str, list[np.ndarray]] = field(default_factory=dict)
    initial_object_height: float = 0.0
    final_object_height: float = 0.0
    max_object_height: float = 0.0
    placement_object_displacement_m: float = 0.0
    is_grasping_after_close: bool = False
    is_grasping_after_lift: bool = False
    execution_status: str = ""
    failure_reason: str | None = None


def _failed_execution(status: str) -> _FailedExecution:
    return _FailedExecution(execution_status=status, failure_reason=status)
