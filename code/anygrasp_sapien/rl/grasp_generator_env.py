from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.error import ResetNeeded
from scipy.spatial.transform import Rotation

from anygrasp_sapien.control.free_hand_execute import (
    ContactConfig,
    FreeHandExecutionConfig,
    SequentialFreeHandExecutor,
    free_hand_joint_limits,
)
from anygrasp_sapien.rl.action_transform import (
    RobotHandTarget,
    RobotResidualLimits,
    RobotResidualTransform,
)
from anygrasp_sapien.rl.observation import GraspRlObservation, ObservationPacker
from anygrasp_sapien.rl.reward import (
    RewardConfig,
    compute_terminal_reward,
    compute_transition_reward,
)


class GraspGeneratorEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(
        self,
        *,
        simulation_env: gym.Env,
        scene_points_fn,
        generator_runtime: Any,
        action_transform: RobotResidualTransform,
        camera_names: tuple[str, ...] = (),
        execution_config: FreeHandExecutionConfig | None = None,
        reward_config: RewardConfig | None = None,
        refine_steps: int = 6,
        close_steps: int = 10,
        control_steps_per_action: int = 4,
    ) -> None:
        self.simulation_env = simulation_env
        self.scene_points_fn = scene_points_fn
        self.generator_runtime = generator_runtime
        self.action_transform = action_transform
        self.camera_names = list(camera_names)
        self.execution_config = execution_config or FreeHandExecutionConfig(
            lift_height_m=0.10
        )
        self.reward_config = reward_config or RewardConfig()
        self.refine_steps = int(refine_steps)
        self.close_steps = int(close_steps)
        self.control_steps_per_action = int(control_steps_per_action)
        if min(
            self.refine_steps,
            self.close_steps,
            self.control_steps_per_action,
        ) <= 0:
            raise ValueError("sequential step counts must be positive")
        self.observation_packer = ObservationPacker(action_transform.joint_names)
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
        self._episode_done = True
        self._rl_step = 0
        self._controller = None
        self._previous_action = np.zeros(self.action_space.shape, dtype=np.float32)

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
        self._controller = SequentialFreeHandExecutor(
            self.simulation_env,
            initial_hand_trans_world=self._baseline_target.root_translation,
            initial_hand_global_orient_world=self._baseline_target.root_orientation,
            initial_hand_joints=self._baseline_target.joints,
            initial_hand_joint_names=self._baseline_target.joint_names,
            camera_names=self.camera_names,
            config=self.execution_config,
            contact_config=ContactConfig(),
        )
        self._rl_step = 0
        self._previous_action.fill(0.0)
        packed = self.observation_packer.pack(
            _runtime_observation(
                self._generated,
                self.action_transform,
                controller=self._controller,
                rl_step=0,
                refine_steps=self.refine_steps,
                close_steps=self.close_steps,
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
        return packed.copy(), reset_info

    def step(self, action: np.ndarray):
        if self._episode_done:
            raise ResetNeeded("reset must be called before starting a new episode")

        action = np.asarray(action, dtype=np.float32)
        invalid_reason = _invalid_action_reason(action, self.action_space)
        if invalid_reason is not None:
            self._episode_done = True
            execution = _failed_execution("invalid_action")
            return self._observation.copy(), -1.0, True, False, {
                "success": False,
                "failure": "invalid_action",
                "reward_terms": {"invalid_action": -1.0},
                "execution": execution,
                "invalid_action_reason": invalid_reason,
            }
        assert self._controller is not None
        current_translation, current_orientation, current_joints = (
            self._controller.current_target()
        )
        current_target = RobotHandTarget(
            root_translation=current_translation,
            root_orientation=current_orientation,
            joints=current_joints,
            joint_names=self.action_transform.joint_names,
        )
        phase = "refine" if self._rl_step < self.refine_steps else "close"
        executed_action = action.copy()
        if phase == "close":
            executed_action[:6] = 0.0
            for index, name in enumerate(self.action_transform.joint_names, start=6):
                if name.endswith(("_FE", "_IP", "_PIP", "_DIP", "_CMC")):
                    executed_action[index] = max(0.0, executed_action[index])
                else:
                    executed_action[index] *= 0.25
        corrected = self.action_transform.apply(current_target, executed_action)
        previous_contact = self._controller.contact_state
        previous_object_position = self._controller.object_positions[-1].copy()
        sim_terminated = self._controller.step_target(
            root_translation=corrected.root_translation,
            root_orientation=corrected.root_orientation,
            joints=corrected.joints,
            control_steps=self.control_steps_per_action,
            phase=phase,
        )
        self._rl_step += 1
        contact = self._controller.contact_state
        transition_reward, transition_terms = compute_transition_reward(
            phase=phase,
            action=executed_action,
            previous_action=self._previous_action,
            previous_contact=previous_contact,
            contact=contact,
            object_displacement_m=float(
                np.linalg.norm(
                    self._controller.object_positions[-1] - previous_object_position
                )
            ),
            closing_progress=float(
                np.mean(corrected.joints - current_joints)
            ),
            config=self.reward_config,
        )
        self._previous_action = executed_action
        terminal = sim_terminated or self._rl_step >= self.refine_steps + self.close_steps
        if not terminal:
            self._observation = self.observation_packer.pack(
                _runtime_observation(
                    self._generated,
                    self.action_transform,
                    controller=self._controller,
                    rl_step=self._rl_step,
                    refine_steps=self.refine_steps,
                    close_steps=self.close_steps,
                )
            )
            return self._observation.copy(), transition_reward, False, False, {
                "success": False,
                "failure": None,
                "reward_terms": transition_terms,
                "phase": phase,
            }
        execution = self._controller.finish_with_fixed_lift()
        terminal_reward = compute_terminal_reward(execution, config=self.reward_config)
        reward_terms = {**transition_terms, **terminal_reward.terms}
        info = {
            "success": terminal_reward.success,
            "failure": terminal_reward.failure,
            "reward_terms": reward_terms,
            "execution": execution,
        }
        self._episode_done = True
        return (
            self._observation.copy(),
            transition_reward + terminal_reward.total,
            True,
            False,
            info,
        )

    def render(self):
        return self.simulation_env.render()

    def contract(self) -> dict[str, Any]:
        if self._generated is None:
            raise ResetNeeded("reset must be called before reading the contract")
        runtime_observation = _runtime_observation(
            self._generated,
            self.action_transform,
        )
        return {
            "observation_dim": int(self.observation_space.shape[0]),
            "action_dim": int(self.action_space.shape[0]),
            "observation": self.observation_packer.contract(runtime_observation),
            "action": self.action_transform.contract(),
            "execution": {
                "mode": "policy_refine_close_then_fixed_settle_lift",
                "refine_steps": self.refine_steps,
                "rl_close_steps": self.close_steps,
                "control_steps_per_action": self.control_steps_per_action,
                "lift_height_m": float(self.execution_config.lift_height_m),
                "placement_steps": int(self.execution_config.placement_steps),
                "close_steps": int(self.execution_config.close_steps),
                "settle_steps": int(self.execution_config.settle_steps),
                "lift_steps": int(self.execution_config.lift_steps),
            },
            "reward": self.reward_config.__dict__,
        }

    def close(self) -> None:
        self.simulation_env.close()


def _runtime_observation(
    generated: Any,
    action_transform: RobotResidualTransform,
    controller=None,
    rl_step: int = 0,
    refine_steps: int = 6,
    close_steps: int = 10,
) -> GraspRlObservation:
    if controller is None:
        root_translation = generated.robot_trans
        root_orientation = generated.robot_global_orient
        robot_joints = generated.robot_joints
    else:
        root_translation, root_orientation, robot_joints = controller.current_target()
    wrist_rotation = Rotation.from_rotvec(
        np.asarray(root_orientation, dtype=np.float32).reshape(3)
    ).as_matrix().astype(np.float32)
    points_world = np.asarray(
        generated.partial_sa2_points_world, dtype=np.float32
    ).reshape(-1, 3)
    palm_offset_root = np.asarray(
        [0.0, 0.0, action_transform.limits.palm_offset_from_hand_root_m],
        dtype=np.float32,
    )
    palm_position_world = (
        np.asarray(root_translation, dtype=np.float32).reshape(3)
        + wrist_rotation @ palm_offset_root
    )
    points_palm = (
        points_world
        - palm_position_world.reshape(1, 3)
    ) @ wrist_rotation
    return GraspRlObservation(
        object_points_palm=points_palm,
        prior_mu=generated.prior_mu,
        wrist_translation=root_translation,
        wrist_orientation=root_orientation,
        robot_joints=robot_joints,
        phase=np.asarray(
            [
                float(rl_step < refine_steps),
                float(rl_step >= refine_steps),
            ],
            dtype=np.float32,
        ),
        progress=np.asarray(
            [rl_step / float(refine_steps + close_steps)],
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
