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
from anygrasp_sapien.rl.virtual_geometry import VirtualContactEvaluator
from anygrasp_sapien.rl.ycb_collision_geometry import (
    current_object_pose_world,
    current_ycb_model_id,
    load_ycb_collision_geometry,
)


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
        virtual_evaluator: VirtualContactEvaluator,
        executor: Callable[..., Any],
        camera_names: tuple[str, ...] = (),
        execution_config: FreeHandExecutionConfig | None = None,
        reward_config: RewardConfig | None = None,
        use_ycb_collision_geometry: bool = False,
    ) -> None:
        self.simulation_env = simulation_env
        self.scene_points_fn = scene_points_fn
        self.generator_runtime = generator_runtime
        self.action_transform = action_transform
        self.virtual_evaluator = virtual_evaluator
        self.executor = executor
        self.camera_names = list(camera_names)
        self.execution_config = execution_config or FreeHandExecutionConfig(
            lift_height_m=0.10
        )
        self.reward_config = reward_config or RewardConfig()
        self.use_ycb_collision_geometry = bool(use_ycb_collision_geometry)
        self.observation_packer = ObservationPacker()
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(action_transform.action_size,), dtype=np.float32
        )
        observation_size = self.observation_packer.observation_size
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(observation_size,), dtype=np.float32
        )
        self._generated = None
        self._baseline_target = None
        self._observation = None
        self._baseline_geometry = None
        self._object_collision_geometry = None
        self._object_pose_world = None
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
            virtual_evaluator=VirtualContactEvaluator(
                generator_runtime.robot_model
            ),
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
        if self.use_ycb_collision_geometry:
            self._object_collision_geometry = load_ycb_collision_geometry(
                current_ycb_model_id(self.simulation_env)
            )
            self._object_pose_world = current_object_pose_world(self.simulation_env)
        self._baseline_geometry = self.virtual_evaluator.evaluate(
            self._baseline_target,
            object_points=self._generated.object_points,
            contact_points=self._generated.contact_points,
            contact_scores=self._generated.contact_scores,
            collision_geometry=self._object_collision_geometry,
            object_pose_world=self._object_pose_world,
        )
        packed = self.observation_packer.pack(
            _runtime_observation(
                self._generated,
                self.action_transform,
                self._baseline_geometry,
            )
        )
        if packed.shape != self.observation_space.shape:
            raise ValueError(
                f"packed observation has shape {packed.shape}, expected "
                f"{self.observation_space.shape}"
            )
        self._observation = packed
        self._episode_done = False
        reset_info = dict(simulator_info)
        reset_info["baseline_virtual_geometry"] = self._baseline_geometry.diagnostics()
        return packed.copy(), reset_info

    def step(self, action: np.ndarray):
        if self._episode_done:
            raise ResetNeeded("reset must be called before each macro action")

        action = np.asarray(action, dtype=np.float32)
        invalid_reason = _invalid_action_reason(action, self.action_space)
        if invalid_reason is not None:
            execution = _failed_execution("invalid_action")
            corrected_geometry = None
        else:
            corrected = self.action_transform.apply(self._baseline_target, action)
            corrected_geometry = self.virtual_evaluator.evaluate(
                corrected,
                object_points=self._generated.object_points,
                contact_points=self._generated.contact_points,
                contact_scores=self._generated.contact_scores,
                collision_geometry=self._object_collision_geometry,
                object_pose_world=self._object_pose_world,
            )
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
        reward = compute_reward(
            execution,
            action=(
                action
                if invalid_reason is None
                else np.zeros(self.action_space.shape, dtype=np.float32)
            ),
            geometry=corrected_geometry,
            config=self.reward_config,
        )
        info = {
            "success": reward.success,
            "failure": reward.failure,
            "reward_terms": reward.terms,
            "execution": execution,
            "virtual_geometry": {
                "baseline": self._baseline_geometry.diagnostics(),
                "corrected": (
                    None if corrected_geometry is None else corrected_geometry.diagnostics()
                ),
            },
        }
        if invalid_reason is not None:
            info["invalid_action_reason"] = invalid_reason
        self._episode_done = True
        return self._observation.copy(), reward.total, True, False, info

    def render(self):
        return self.simulation_env.render()

    def contract(self) -> dict[str, Any]:
        if self._generated is None:
            raise ResetNeeded("reset must be called before reading the contract")
        runtime_observation = _runtime_observation(
            self._generated,
            self.action_transform,
            self._baseline_geometry,
        )
        return {
            "observation_dim": int(self.observation_space.shape[0]),
            "action_dim": int(self.action_space.shape[0]),
            "observation": self.observation_packer.contract(runtime_observation),
            "action": self.action_transform.contract(),
            "execution": {
                "mode": "one_step_virtual_contact_correction_then_free_hand_execution",
                "lift_height_m": float(self.execution_config.lift_height_m),
                "placement_steps": int(self.execution_config.placement_steps),
                "close_steps": int(self.execution_config.close_steps),
                "settle_steps": int(self.execution_config.settle_steps),
                "lift_steps": int(self.execution_config.lift_steps),
            },
            "virtual_geometry": self.virtual_evaluator.contract(),
            "object_geometry_source": (
                "ycb_collision_asset_gpu_surface_samples"
                if self.use_ycb_collision_geometry
                else "generator_object_points"
            ),
            "object_geometry_surface_samples": (
                self._object_collision_geometry.surface_sample_count
                if self._object_collision_geometry is not None
                else None
            ),
            "reward": {
                "lift_success_threshold_m": float(
                    self.reward_config.lift_success_threshold_m
                ),
                "success_reward": float(self.reward_config.success_reward),
                "surface_contact_weight": float(
                    self.reward_config.surface_contact_weight
                ),
                "closure_weight": float(self.reward_config.closure_weight),
                "penetration_weight": float(self.reward_config.penetration_weight),
                "penetration_dead_zone_m": float(
                    self.reward_config.penetration_dead_zone_m
                ),
                "penetration_scale_m": float(
                    self.reward_config.penetration_scale_m
                ),
            },
        }

    def close(self) -> None:
        self.simulation_env.close()


def _runtime_observation(
    generated: Any,
    action_transform: RobotResidualTransform,
    geometry,
) -> GraspRlObservation:
    return GraspRlObservation(
        condition_feature=generated.condition_feature,
        prior_mu=generated.prior_mu,
        candidate_points=geometry.candidate_points,
        candidate_normals=geometry.candidate_normals,
        candidate_scores=geometry.candidate_scores,
        finger_positions=geometry.finger_positions,
        finger_normals=geometry.finger_normals,
        finger_closure=action_transform.finger_closure(generated.robot_joints),
        finger_lateral=action_transform.finger_lateral(generated.robot_joints),
        force_state=np.asarray(
            [
                geometry.contact_feasibility,
                geometry.antipodal_score,
                geometry.force_closure_quality,
                geometry.contact_coverage,
                geometry.wrench_imbalance,
                geometry.qfc_margin,
            ],
            dtype=np.float32,
        ),
    )


def _invalid_action_reason(action: np.ndarray, space: gym.spaces.Box) -> str | None:
    if action.shape != space.shape:
        return f"expected shape {space.shape}, got {action.shape}"
    if not np.isfinite(action).all():
        return "action contains non-finite values"
    return None


@dataclass(frozen=True)
class _FailedExecution:
    frames_by_camera: dict[str, list[np.ndarray]] = field(default_factory=dict)
    initial_object_height: float = 0.0
    final_object_height: float = 0.0
    max_object_height: float = 0.0
    placement_object_displacement_m: float = 0.0
    prelift_object_displacement_m: float = 0.0
    lift_object_drop_m: float = 0.0
    max_object_slip_m: float = 0.0
    max_finger_contact_count: int = 0
    max_palm_contact_count: int = 0
    max_finger_contact_impulse: float = 0.0
    mean_finger_contact_impulse: float = 0.0
    max_palm_contact_impulse: float = 0.0
    mean_active_finger_contact_impulse: float = 0.0
    sustained_contact_fraction: float = 0.0
    mean_contact_enclosure: float = 0.0
    max_contact_penetration_depth_m: float = 0.0
    object_equivalent_radius_m: float = 1.0
    object_followed_hand: bool = False
    is_grasping_after_close: bool = False
    is_grasping_after_lift: bool = False
    execution_status: str = ""
    failure_reason: str | None = None


def _failed_execution(status: str) -> _FailedExecution:
    return _FailedExecution(execution_status=status, failure_reason=status)
