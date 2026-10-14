"""Free-hand closure, contact tracking, and lift execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sapien_env.perception import extract_base_camera_rgbd, to_numpy


@dataclass(frozen=True)
class FreeHandExecutionConfig:
    lift_height_m: float = 0.10
    preshape_fraction: float = 0.5
    generator_steps: int = 20
    placement_steps: int = 2
    close_steps: int = 40
    settle_steps: int = 20
    lift_steps: int = 50
    lift_success_threshold_m: float = 0.025


@dataclass(frozen=True)
class ContactConfig:
    min_finger_impulse: float = 1e-5
    min_fingers: int = 2
    min_sustained_steps: int = 3
    min_enclosure_extent_m: float = 0.001
    max_penetration_depth_m: float = 0.004
    max_relative_motion_m: float = 0.01


@dataclass(frozen=True)
class FreeHandExecutionResult:
    frames_by_camera: dict[str, list[np.ndarray]]
    phase_records: list[dict[str, Any]]
    target_hand_qpos: np.ndarray
    target_hand_root_world: list[list[float]]
    final_hand_root_world: list[list[float]]
    initial_object_height: float
    final_object_height: float
    max_object_height: float
    placement_object_displacement_m: float
    prelift_object_displacement_m: float
    lift_object_drop_m: float
    max_object_slip_m: float
    is_grasping_after_close: bool
    is_grasping_after_lift: bool
    execution_status: str
    failure_reason: str | None
    max_finger_contact_count: int = 0
    max_palm_contact_count: int = 0
    max_finger_contact_impulse: float = 0.0
    mean_finger_contact_impulse: float = 0.0
    max_palm_contact_impulse: float = 0.0
    mean_active_finger_contact_impulse: float = 0.0
    sustained_contact_fraction: float = 0.0
    mean_contact_enclosure: float = 0.0
    max_contact_penetration_depth_m: float = 0.0
    object_equivalent_radius_m: float = 0.0
    object_followed_hand: bool = False
    finger_contact_links: dict[str, dict[str, Any]] | None = None


class SequentialFreeHandExecutor:
    """Stateful free-hand controller for policy refinement followed by a fixed lift."""

    def __init__(
        self,
        env,
        *,
        initial_hand_trans_world: np.ndarray,
        initial_hand_global_orient_world: np.ndarray,
        initial_hand_joints: np.ndarray,
        initial_hand_joint_names: list[str] | tuple[str, ...],
        camera_names: list[str] | tuple[str, ...] = (),
        config: FreeHandExecutionConfig | None = None,
        contact_config: ContactConfig | None = None,
    ) -> None:
        self.env = env
        self.config = FreeHandExecutionConfig() if config is None else config
        self.contact_config = ContactConfig() if contact_config is None else contact_config
        _validate_config(self.config)
        self.source_joint_names = tuple(initial_hand_joint_names)
        self.camera_names = tuple(camera_names)
        self.frames_by_camera = {name: [] for name in self.camera_names}
        self.agent = env.unwrapped.agent
        self.generator_hand = _map_and_clamp_hand_joints(
            initial_hand_joints,
            self.source_joint_names,
            self.agent.hand_joint_names,
            self.agent.controller,
        )
        open_hand = _open_hand_qpos(
            self.agent.hand_joint_names,
            self.agent.controller,
        )
        spawn_hand = open_hand + np.float32(self.config.preshape_fraction) * (
            self.generator_hand - open_hand
        )
        self.current_hand = self.generator_hand.copy()
        self.current_root = _pose_matrix(
            initial_hand_trans_world, initial_hand_global_orient_world
        )
        self.initial_height = _object_height(env)
        self.initial_position = _object_position(env)
        self.object_heights = [self.initial_height]
        self.object_positions: list[np.ndarray] = []
        self.object_in_hand_positions: list[np.ndarray] = []
        self.contact_history: list[dict[str, Any]] = []
        self.phase_records: list[dict[str, Any]] = []
        self.terminated = False
        self.failure_reason: str | None = None
        _set_hand_state(env, self.current_root, spawn_hand)
        _record_trajectory_state(
            env,
            self.object_positions,
            self.object_in_hand_positions,
            self.contact_history,
            self.contact_config,
        )
        self.terminated = _run_hand_phase(
            env,
            name="generator_target",
            root=self.current_root,
            start_hand=spawn_hand,
            target_hand=self.current_hand,
            steps=self.config.generator_steps,
            camera_names=self.camera_names,
            frames_by_camera=self.frames_by_camera,
            object_heights=self.object_heights,
            object_positions=self.object_positions,
            object_in_hand_positions=self.object_in_hand_positions,
            contact_history=self.contact_history,
            phase_records=self.phase_records,
            contact_config=self.contact_config,
        )
        if self.terminated:
            self.failure_reason = "environment_terminated_or_truncated_during_generator_target"

    @property
    def contact_state(self) -> dict[str, Any]:
        return self.contact_history[-1]

    def current_target(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        root = _current_root_world(self.agent)
        controller_qpos = to_numpy(self.agent.robot.get_qpos())[0].astype(np.float32)
        active_names = [joint.name for joint in self.agent.robot.get_active_joints()]
        by_name = dict(zip(active_names, controller_qpos, strict=True))
        source_qpos = np.asarray(
            [
                by_name[
                    name
                    if name in by_name
                    else f"right_{name.removeprefix('right_')}"
                ]
                for name in self.source_joint_names
            ],
            dtype=np.float32,
        )
        return (
            root[:3, 3].copy(),
            Rotation.from_matrix(root[:3, :3]).as_rotvec().astype(np.float32),
            source_qpos,
        )

    def step_target(
        self,
        *,
        root_translation: np.ndarray,
        root_orientation: np.ndarray,
        joints: np.ndarray,
        control_steps: int,
        phase: str,
    ) -> bool:
        if self.terminated:
            return True
        target_root = _pose_matrix(root_translation, root_orientation)
        target_hand = _map_and_clamp_hand_joints(
            joints,
            self.source_joint_names,
            self.agent.hand_joint_names,
            self.agent.controller,
        )
        self.terminated = _run_root_hand_phase(
            self.env,
            name=phase,
            start_root=self.current_root,
            target_root=target_root,
            start_hand=self.current_hand,
            target_hand=target_hand,
            steps=control_steps,
            camera_names=self.camera_names,
            frames_by_camera=self.frames_by_camera,
            object_heights=self.object_heights,
            object_positions=self.object_positions,
            object_in_hand_positions=self.object_in_hand_positions,
            contact_history=self.contact_history,
            phase_records=self.phase_records,
            contact_config=self.contact_config,
        )
        self.current_root = target_root
        self.current_hand = target_hand
        if self.terminated:
            self.failure_reason = f"environment_terminated_or_truncated_during_{phase}"
        return self.terminated

    def finish_with_fixed_lift(self) -> FreeHandExecutionResult:
        close_state_index = len(self.object_in_hand_positions) - 1
        if not self.terminated:
            self.terminated = _run_hand_phase(
                self.env,
                name="settle",
                root=self.current_root,
                start_hand=self.current_hand,
                target_hand=self.current_hand,
                steps=self.config.settle_steps,
                camera_names=self.camera_names,
                frames_by_camera=self.frames_by_camera,
                object_heights=self.object_heights,
                object_positions=self.object_positions,
                object_in_hand_positions=self.object_in_hand_positions,
                contact_history=self.contact_history,
                phase_records=self.phase_records,
                contact_config=self.contact_config,
            )
            if self.terminated:
                self.failure_reason = "environment_terminated_or_truncated_during_settle"
        is_grasping_after_close = not self.terminated and _is_grasping(
            self.contact_history[close_state_index:], self.contact_config
        )
        lift_state_index = len(self.object_positions) - 1
        if not self.terminated:
            lift_root = self.current_root.copy()
            lift_root[2, 3] += np.float32(self.config.lift_height_m)
            self.terminated = _run_root_lift_phase(
                self.env,
                start_root=self.current_root,
                target_root=lift_root,
                hand_qpos=self.current_hand,
                steps=self.config.lift_steps,
                camera_names=self.camera_names,
                frames_by_camera=self.frames_by_camera,
                object_heights=self.object_heights,
                object_positions=self.object_positions,
                object_in_hand_positions=self.object_in_hand_positions,
                contact_history=self.contact_history,
                phase_records=self.phase_records,
                contact_config=self.contact_config,
            )
            if self.terminated:
                self.failure_reason = "environment_terminated_or_truncated_during_lift"
        return _sequential_result(
            self,
            close_state_index=close_state_index,
            lift_state_index=lift_state_index,
            is_grasping_after_close=is_grasping_after_close,
        )


def free_hand_joint_limits(env, joint_names: list[str]) -> np.ndarray:
    agent = env.unwrapped.agent
    controller_names = _controller_joint_names(agent.controller)
    indices = {
        name.removeprefix("right_"): i
        for i, name in enumerate(controller_names)
        if name in agent.hand_joint_names
    }
    order = [indices[name.removeprefix("right_")] for name in joint_names]
    low = np.asarray(agent.controller.single_action_space.low, dtype=np.float32)
    high = np.asarray(agent.controller.single_action_space.high, dtype=np.float32)
    return np.stack([low[order], high[order]], axis=1).astype(np.float32)


def execute_free_hand_grasp(
    env,
    *,
    refined_hand_trans_world: np.ndarray,
    refined_hand_global_orient_world: np.ndarray,
    refined_hand_joints: np.ndarray,
    refined_hand_joint_names: list[str],
    object_center_world: np.ndarray,
    camera_names: list[str],
    config: FreeHandExecutionConfig | None = None,
) -> FreeHandExecutionResult:
    """Spawn the hand root, close to the corrected target, then lift."""
    del object_center_world
    config = FreeHandExecutionConfig() if config is None else config
    contact_config = ContactConfig()
    _validate_config(config)
    agent = env.unwrapped.agent
    target_hand = _map_and_clamp_hand_joints(
        refined_hand_joints,
        refined_hand_joint_names,
        agent.hand_joint_names,
        agent.controller,
    )
    open_hand = _open_hand_qpos(agent.hand_joint_names, agent.controller)
    preshape_hand = open_hand + np.float32(config.preshape_fraction) * (
        target_hand - open_hand
    )
    target_root = _pose_matrix(
        refined_hand_trans_world, refined_hand_global_orient_world
    )
    lift_root = target_root.copy()
    lift_root[2, 3] += np.float32(config.lift_height_m)

    frames_by_camera = {name: [] for name in camera_names}
    phase_records: list[dict[str, Any]] = []
    initial_height = _object_height(env)
    initial_position = _object_position(env)
    object_heights = [initial_height]
    object_positions: list[np.ndarray] = []
    object_in_hand_positions: list[np.ndarray] = []
    contact_history: list[dict[str, Any]] = []

    _set_hand_state(env, target_root, preshape_hand)
    _record_trajectory_state(
        env, object_positions, object_in_hand_positions, contact_history, contact_config
    )
    terminated = _run_hand_phase(
        env,
        name="placement_check",
        root=target_root,
        start_hand=preshape_hand,
        target_hand=preshape_hand,
        steps=config.placement_steps,
        camera_names=camera_names,
        frames_by_camera=frames_by_camera,
        object_heights=object_heights,
        object_positions=object_positions,
        object_in_hand_positions=object_in_hand_positions,
        contact_history=contact_history,
        phase_records=phase_records,
        contact_config=contact_config,
    )
    placement_displacement = float(
        np.linalg.norm(_object_position(env) - initial_position)
    )
    status = "completed"
    failure_reason = None
    if terminated:
        status = "terminated_early"
        failure_reason = "environment_terminated_or_truncated_during_placement"

    if not terminated:
        terminated = _run_hand_phase(
            env,
            name="close_hand",
            root=target_root,
            start_hand=preshape_hand,
            target_hand=target_hand,
            steps=config.close_steps,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            object_positions=object_positions,
            object_in_hand_positions=object_in_hand_positions,
            contact_history=contact_history,
            phase_records=phase_records,
            contact_config=contact_config,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_close"
    close_state_index = len(object_in_hand_positions) - 1

    if not terminated:
        terminated = _run_hand_phase(
            env,
            name="settle",
            root=target_root,
            start_hand=target_hand,
            target_hand=target_hand,
            steps=config.settle_steps,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            object_positions=object_positions,
            object_in_hand_positions=object_in_hand_positions,
            contact_history=contact_history,
            phase_records=phase_records,
            contact_config=contact_config,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_settle"
    is_grasping_after_close = not terminated and _is_grasping(
        contact_history[close_state_index:], contact_config
    )
    lift_state_index = len(object_positions) - 1
    if not terminated:
        terminated = _run_root_lift_phase(
            env,
            start_root=target_root,
            target_root=lift_root,
            hand_qpos=target_hand,
            steps=config.lift_steps,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            object_positions=object_positions,
            object_in_hand_positions=object_in_hand_positions,
            contact_history=contact_history,
            phase_records=phase_records,
            contact_config=contact_config,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_lift"

    final_root = _current_root_world(agent)
    finger_impulses = [float(state["finger_impulse"]) for state in contact_history]
    grasp_contact_history = contact_history[close_state_index:]
    active_finger_impulses = [
        float(state["finger_impulse"]) / int(state["finger_count"])
        for state in grasp_contact_history
        if int(state["finger_count"]) > 0
    ]
    object_followed_hand = (
        max(position[2] for position in object_positions[lift_state_index:])
        - object_positions[lift_state_index][2]
        >= 0.005
    )
    return FreeHandExecutionResult(
        frames_by_camera=frames_by_camera,
        phase_records=phase_records,
        target_hand_qpos=target_hand,
        target_hand_root_world=target_root.astype(float).tolist(),
        final_hand_root_world=final_root.astype(float).tolist(),
        initial_object_height=initial_height,
        final_object_height=object_heights[-1],
        max_object_height=max(object_heights),
        placement_object_displacement_m=placement_displacement,
        prelift_object_displacement_m=float(
            np.linalg.norm(object_positions[lift_state_index] - initial_position)
        ),
        lift_object_drop_m=max(object_heights[lift_state_index:]) - object_heights[-1],
        max_object_slip_m=(
            max(
                np.linalg.norm(
                    position - object_in_hand_positions[close_state_index]
                )
                for position in object_in_hand_positions[close_state_index:]
            )
            if object_followed_hand
            else 0.0
        ),
        is_grasping_after_close=is_grasping_after_close,
        is_grasping_after_lift=not terminated and _is_grasping(
            contact_history[lift_state_index:], contact_config
        ),
        max_finger_contact_count=max(int(x["finger_count"]) for x in contact_history),
        max_palm_contact_count=max(int(x["palm_count"]) for x in contact_history),
        max_finger_contact_impulse=max(finger_impulses),
        mean_finger_contact_impulse=float(np.mean(finger_impulses)),
        max_palm_contact_impulse=max(
            float(x["palm_impulse"]) for x in contact_history
        ),
        mean_active_finger_contact_impulse=(
            float(np.mean(active_finger_impulses))
            if active_finger_impulses
            else 0.0
        ),
        sustained_contact_fraction=float(
            np.mean(
                [bool(state["valid_grasp_contact"]) for state in grasp_contact_history]
            )
        ),
        mean_contact_enclosure=float(
            np.mean(
                [float(state["enclosure_extent_m"]) for state in grasp_contact_history]
            )
        ),
        max_contact_penetration_depth_m=max(
            float(state["penetration_depth_m"]) for state in contact_history
        ),
        object_equivalent_radius_m=0.0,
        object_followed_hand=object_followed_hand,
        execution_status=status,
        failure_reason=failure_reason,
        finger_contact_links=_summarize_finger_contact_links(grasp_contact_history),
    )


def _run_hand_phase(
    env,
    *,
    name,
    root,
    start_hand,
    target_hand,
    steps,
    camera_names,
    frames_by_camera,
    object_heights,
    object_positions,
    object_in_hand_positions,
    contact_history,
    phase_records,
    contact_config,
) -> bool:
    completed = 0
    terminated_early = False
    for step in range(int(steps)):
        alpha = _smoothstep((step + 1) / max(int(steps), 1))
        hand = start_hand + alpha * (target_hand - start_hand)
        observation, _, terminated, truncated, _ = env.step(
            _compose_action(env.unwrapped.agent, root, hand)
        )
        _record_frames(observation, camera_names, frames_by_camera)
        object_heights.append(_object_height(env))
        _record_trajectory_state(
            env,
            object_positions,
            object_in_hand_positions,
            contact_history,
            contact_config,
        )
        completed += 1
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            terminated_early = True
            break
    phase_records.append(
        {
            "name": name,
            "requested_steps": int(steps),
            "completed_steps": completed,
            "terminated_early": terminated_early,
        }
    )
    return terminated_early


def _run_root_hand_phase(
    env,
    *,
    name,
    start_root,
    target_root,
    start_hand,
    target_hand,
    steps,
    camera_names,
    frames_by_camera,
    object_heights,
    object_positions,
    object_in_hand_positions,
    contact_history,
    phase_records,
    contact_config,
) -> bool:
    completed = 0
    terminated_early = False
    relative_rotvec = Rotation.from_matrix(
        start_root[:3, :3].T @ target_root[:3, :3]
    ).as_rotvec()
    for step in range(int(steps)):
        alpha = _smoothstep((step + 1) / max(int(steps), 1))
        root = np.eye(4, dtype=np.float32)
        root[:3, 3] = start_root[:3, 3] + alpha * (
            target_root[:3, 3] - start_root[:3, 3]
        )
        root[:3, :3] = start_root[:3, :3] @ Rotation.from_rotvec(
            alpha * relative_rotvec
        ).as_matrix()
        hand = start_hand + alpha * (target_hand - start_hand)
        observation, _, terminated, truncated, _ = env.step(
            _compose_action(env.unwrapped.agent, root, hand)
        )
        _record_frames(observation, camera_names, frames_by_camera)
        object_heights.append(_object_height(env))
        _record_trajectory_state(
            env,
            object_positions,
            object_in_hand_positions,
            contact_history,
            contact_config,
        )
        completed += 1
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            terminated_early = True
            break
    phase_records.append(
        {
            "name": name,
            "requested_steps": int(steps),
            "completed_steps": completed,
            "terminated_early": terminated_early,
        }
    )
    return terminated_early


def _run_root_lift_phase(
    env,
    *,
    start_root,
    target_root,
    hand_qpos,
    steps,
    camera_names,
    frames_by_camera,
    object_heights,
    object_positions,
    object_in_hand_positions,
    contact_history,
    phase_records,
    contact_config,
) -> bool:
    completed = 0
    terminated_early = False
    for step in range(int(steps)):
        alpha = _smoothstep((step + 1) / max(int(steps), 1))
        root = start_root.copy()
        root[:3, 3] = start_root[:3, 3] + alpha * (
            target_root[:3, 3] - start_root[:3, 3]
        )
        observation, _, terminated, truncated, _ = env.step(
            _compose_action(env.unwrapped.agent, root, hand_qpos)
        )
        _record_frames(observation, camera_names, frames_by_camera)
        object_heights.append(_object_height(env))
        _record_trajectory_state(
            env,
            object_positions,
            object_in_hand_positions,
            contact_history,
            contact_config,
        )
        completed += 1
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            terminated_early = True
            break
    phase_records.append(
        {
            "name": "lift",
            "requested_steps": int(steps),
            "completed_steps": completed,
            "terminated_early": terminated_early,
        }
    )
    return terminated_early


def _sequential_result(
    controller: SequentialFreeHandExecutor,
    *,
    close_state_index: int,
    lift_state_index: int,
    is_grasping_after_close: bool,
) -> FreeHandExecutionResult:
    contacts = controller.contact_history
    positions = controller.object_positions
    in_hand = controller.object_in_hand_positions
    finger_impulses = [float(state["finger_impulse"]) for state in contacts]
    grasp_contacts = contacts[close_state_index:]
    active_impulses = [
        float(state["finger_impulse"]) / int(state["finger_count"])
        for state in grasp_contacts
        if int(state["finger_count"]) > 0
    ]
    lift_positions = positions[lift_state_index:]
    object_followed_hand = (
        max(position[2] for position in lift_positions) - lift_positions[0][2]
        >= 0.005
    )
    final_root = _current_root_world(controller.agent)
    return FreeHandExecutionResult(
        frames_by_camera=controller.frames_by_camera,
        phase_records=controller.phase_records,
        target_hand_qpos=controller.current_hand,
        target_hand_root_world=controller.current_root.astype(float).tolist(),
        final_hand_root_world=final_root.astype(float).tolist(),
        initial_object_height=controller.initial_height,
        final_object_height=controller.object_heights[-1],
        max_object_height=max(controller.object_heights),
        placement_object_displacement_m=float(
            np.linalg.norm(positions[0] - controller.initial_position)
        ),
        prelift_object_displacement_m=float(
            np.linalg.norm(positions[lift_state_index] - controller.initial_position)
        ),
        lift_object_drop_m=max(controller.object_heights[lift_state_index:])
        - controller.object_heights[-1],
        max_object_slip_m=(
            max(
                np.linalg.norm(position - in_hand[close_state_index])
                for position in in_hand[close_state_index:]
            )
            if object_followed_hand
            else 0.0
        ),
        is_grasping_after_close=is_grasping_after_close,
        is_grasping_after_lift=not controller.terminated and _is_grasping(
            contacts[lift_state_index:], controller.contact_config
        ),
        execution_status="terminated_early" if controller.terminated else "completed",
        failure_reason=controller.failure_reason,
        max_finger_contact_count=max(int(state["finger_count"]) for state in contacts),
        max_palm_contact_count=max(int(state["palm_count"]) for state in contacts),
        max_finger_contact_impulse=max(finger_impulses),
        mean_finger_contact_impulse=float(np.mean(finger_impulses)),
        max_palm_contact_impulse=max(float(state["palm_impulse"]) for state in contacts),
        mean_active_finger_contact_impulse=(
            float(np.mean(active_impulses)) if active_impulses else 0.0
        ),
        sustained_contact_fraction=float(
            np.mean([bool(state["valid_grasp_contact"]) for state in grasp_contacts])
        ),
        mean_contact_enclosure=float(
            np.mean([float(state["enclosure_extent_m"]) for state in grasp_contacts])
        ),
        max_contact_penetration_depth_m=max(
            float(state["penetration_depth_m"]) for state in contacts
        ),
        object_equivalent_radius_m=0.0,
        object_followed_hand=object_followed_hand,
        finger_contact_links=_summarize_finger_contact_links(grasp_contacts),
    )


def _set_hand_state(env, root: np.ndarray, qpos: np.ndarray) -> None:
    agent = env.unwrapped.agent
    mount_qpos = _root_pose_to_mount_qpos(agent, root)
    values = dict(zip(agent.free_root_joint_names, mount_qpos, strict=True))
    values.update(dict(zip(agent.hand_joint_names, qpos, strict=True)))
    active_names = [joint.name for joint in agent.robot.get_active_joints()]
    qpos_tensor = torch.as_tensor(
        [values[name] for name in active_names],
        dtype=agent.robot.get_qpos().dtype,
        device=agent.robot.get_qpos().device,
    ).reshape(1, -1)
    agent.robot.set_qpos(qpos_tensor)
    agent.robot.set_qvel(torch.zeros_like(agent.robot.get_qvel()))
    _sync_after_state_write(env)
    agent.controller.reset()


def _compose_action(agent, root: np.ndarray, hand_qpos: np.ndarray) -> np.ndarray:
    mount_qpos = _root_pose_to_mount_qpos(agent, root)
    values = dict(zip(agent.free_root_joint_names, mount_qpos, strict=True))
    values.update(dict(zip(agent.hand_joint_names, hand_qpos, strict=True)))
    return np.asarray(
        [values[name] for name in _controller_joint_names(agent.controller)],
        dtype=np.float32,
    )


def _root_pose_to_mount_qpos(agent, transform: np.ndarray) -> np.ndarray:
    base_world = to_numpy(agent.robot.pose.to_transformation_matrix())[0].astype(
        np.float32
    )
    mount_pose = np.linalg.inv(base_world) @ np.asarray(transform, dtype=np.float32)
    return np.concatenate(
        [
            mount_pose[:3, 3],
            Rotation.from_matrix(mount_pose[:3, :3]).as_euler("XYZ"),
        ]
    ).astype(np.float32)


def _controller_joint_names(controller) -> list[str]:
    return list(controller.config.joint_names)


def _sync_after_state_write(env) -> None:
    scene = env.unwrapped.scene
    if getattr(scene, "gpu_sim_enabled", False):
        scene._gpu_apply_all()
        scene.px.gpu_update_articulation_kinematics()
        scene._gpu_fetch_all()


def _map_and_clamp_hand_joints(joints, source_names, target_names, controller):
    source = np.asarray(joints, dtype=np.float32).reshape(-1)
    values = {
        name.removeprefix("right_"): value
        for name, value in zip(source_names, source, strict=True)
    }
    normalized_targets = [name.removeprefix("right_") for name in target_names]
    missing = [name for name in normalized_targets if name not in values]
    if missing or len(values) != len(normalized_targets):
        raise ValueError(f"hand joint-name mismatch; missing={missing}")
    ordered = np.asarray([values[name] for name in normalized_targets], dtype=np.float32)
    controller_names = _controller_joint_names(controller)
    indices = [controller_names.index(name) for name in target_names]
    return np.clip(
        ordered,
        np.asarray(controller.single_action_space.low, dtype=np.float32)[indices],
        np.asarray(controller.single_action_space.high, dtype=np.float32)[indices],
    ).astype(np.float32)


def _open_hand_qpos(target_names, controller) -> np.ndarray:
    """Return a zero-like open pose clipped into each hand joint's limits."""
    controller_names = _controller_joint_names(controller)
    indices = [controller_names.index(name) for name in target_names]
    low = np.asarray(controller.single_action_space.low, dtype=np.float32)[indices]
    high = np.asarray(controller.single_action_space.high, dtype=np.float32)[indices]
    return np.clip(np.zeros(len(target_names), dtype=np.float32), low, high)


def _record_frames(observation, camera_names, frames_by_camera):
    for camera_name in camera_names:
        frame = extract_base_camera_rgbd(observation, camera_name)
        frames_by_camera[camera_name].append(
            np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
        )


def _is_grasping(
    contact_history: list[dict[str, Any]], config: ContactConfig
) -> bool:
    if len(contact_history) < config.min_sustained_steps:
        return False
    recent = contact_history[-config.min_sustained_steps :]
    if not all(bool(state["valid_grasp_contact"]) for state in recent):
        return False
    origin = np.asarray(recent[0]["object_in_hand_position"], dtype=np.float32)
    return max(
        np.linalg.norm(
            np.asarray(state["object_in_hand_position"], dtype=np.float32) - origin
        )
        for state in recent
    ) <= config.max_relative_motion_m


def _contact_stats(env, config: ContactConfig) -> dict[str, Any]:
    agent = env.unwrapped.agent
    result: dict[str, Any] = {
        "finger_count": 0,
        "palm_count": 0,
        "finger_impulse": 0.0,
        "palm_impulse": 0.0,
        "enclosure_extent_m": 0.0,
        "penetration_depth_m": 0.0,
        "finger_links": {},
        "valid_fingers": (),
        "valid_grasp_contact": False,
    }
    contacts = env.unwrapped.scene.get_contacts()
    obj = env.unwrapped.obj._objs[0]
    finger_impulses: dict[str, float] = {}
    finger_points: list[np.ndarray] = []
    finger_normals: list[np.ndarray] = []
    finger_labels: list[str] = []
    explicit_finger_links = getattr(
        env.unwrapped.agent, "finger_contact_link_map", {}
    )
    for contact in contacts:
        actors = (contact.bodies[0].entity, contact.bodies[1].entity)
        if obj not in actors:
            continue
        hand = actors[1] if actors[0] is obj else actors[0]
        object_normal_sign = 1.0 if actors[0] is obj else -1.0
        label = hand.name.lower()
        impulse = sum(
            float(np.linalg.norm(point.impulse)) for point in contact.points
        )
        explicit_finger = explicit_finger_links.get(hand.name)
        for finger_name in getattr(
            agent, "finger_names", ("thumb", "index", "middle", "ring", "pinky")
        ):
            matches_finger = (
                explicit_finger == finger_name
                if explicit_finger is not None
                else finger_name in label
            )
            if matches_finger:
                finger_impulses[finger_name] = (
                    finger_impulses.get(finger_name, 0.0) + impulse
                )
                result["finger_impulse"] = (
                    float(result["finger_impulse"]) + impulse
                )
                link_stats = result["finger_links"].setdefault(
                    hand.name,
                    {
                        "finger": finger_name,
                        "contact_manifold_count": 0,
                        "contact_point_count": 0,
                        "impulse": 0.0,
                    },
                )
                link_stats["contact_manifold_count"] += 1
                link_stats["contact_point_count"] += len(contact.points)
                link_stats["impulse"] += impulse
                for point in contact.points:
                    finger_points.append(to_numpy(point.position).astype(np.float32))
                    finger_normals.append(
                        object_normal_sign
                        * to_numpy(point.normal).astype(np.float32)
                    )
                    finger_labels.append(finger_name)
                result["penetration_depth_m"] = max(
                    float(result["penetration_depth_m"]),
                    _contact_penetration_depth(contact),
                )
                break
        else:
            if any(token in label for token in ("palm", "wrist", "hand")):
                result["palm_count"] = int(result["palm_count"]) + 1
                result["palm_impulse"] = (
                    float(result["palm_impulse"]) + impulse
                )
                result["penetration_depth_m"] = max(
                    float(result["penetration_depth_m"]),
                    _contact_penetration_depth(contact),
                )
    valid_fingers = tuple(
        sorted(
            name
            for name, impulse in finger_impulses.items()
            if impulse >= config.min_finger_impulse
        )
    )
    result["finger_count"] = len(valid_fingers)
    result["valid_fingers"] = valid_fingers
    result["enclosure_extent_m"] = _contact_enclosure_extent(
        finger_points, finger_normals, finger_labels
    )
    result["valid_grasp_contact"] = bool(
        len(valid_fingers) >= config.min_fingers
        and float(result["enclosure_extent_m"]) >= config.min_enclosure_extent_m
        and float(result["penetration_depth_m"]) <= config.max_penetration_depth_m
    )
    return result


def _summarize_finger_contact_links(
    contact_history: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    accumulated: dict[str, dict[str, Any]] = {}
    for state in contact_history:
        for link_name, link_state in state.get("finger_links", {}).items():
            summary = accumulated.setdefault(
                link_name,
                {
                    "finger": link_state["finger"],
                    "active_steps": 0,
                    "max_contact_manifold_count": 0,
                    "max_contact_point_count": 0,
                    "max_impulse": 0.0,
                    "impulse_sum": 0.0,
                },
            )
            summary["active_steps"] += 1
            summary["max_contact_manifold_count"] = max(
                summary["max_contact_manifold_count"],
                int(link_state["contact_manifold_count"]),
            )
            summary["max_contact_point_count"] = max(
                summary["max_contact_point_count"],
                int(link_state["contact_point_count"]),
            )
            summary["max_impulse"] = max(
                summary["max_impulse"], float(link_state["impulse"])
            )
            summary["impulse_sum"] += float(link_state["impulse"])

    result = {}
    step_count = len(contact_history)
    for link_name in sorted(accumulated):
        summary = accumulated[link_name]
        active_steps = int(summary["active_steps"])
        result[link_name] = {
            "finger": summary["finger"],
            "active_steps": active_steps,
            "active_fraction": active_steps / step_count if step_count else 0.0,
            "max_contact_manifold_count": int(
                summary["max_contact_manifold_count"]
            ),
            "max_contact_point_count": int(summary["max_contact_point_count"]),
            "max_impulse": float(summary["max_impulse"]),
            "mean_active_impulse": (
                float(summary["impulse_sum"]) / active_steps
                if active_steps
                else 0.0
            ),
        }
    return result


def _contact_enclosure_extent(
    points: list[np.ndarray],
    normals: list[np.ndarray],
    labels: list[str],
) -> float:
    pairs = [
        (i, j)
        for i in range(len(points))
        for j in range(i + 1, len(points))
        if labels[i] != labels[j]
    ]
    if not pairs:
        return 0.0
    return float(
        max(
            np.linalg.norm(points[i] - points[j])
            * max(0.0, -float(np.dot(normals[i], normals[j])))
            for i, j in pairs
        )
    )


def _contact_penetration_depth(contact) -> float:
    return max(
        (max(0.0, -float(point.separation)) for point in contact.points),
        default=0.0,
    )


def _record_trajectory_state(
    env,
    object_positions: list[np.ndarray],
    object_in_hand_positions: list[np.ndarray],
    contact_history: list[dict[str, float | int]],
    contact_config: ContactConfig,
) -> None:
    object_position = _object_position(env)
    hand_root = _current_root_world(env.unwrapped.agent)
    object_positions.append(object_position)
    object_in_hand_positions.append(
        hand_root[:3, :3].T @ (object_position - hand_root[:3, 3])
    )
    contact_state = _contact_stats(env, contact_config)
    contact_state["object_in_hand_position"] = object_in_hand_positions[-1].copy()
    contact_history.append(contact_state)


def _object_position(env) -> np.ndarray:
    return to_numpy(env.unwrapped.obj.pose.p)[0].astype(np.float32)


def _object_height(env) -> float:
    return float(_object_position(env)[2])


def _current_root_world(agent) -> np.ndarray:
    root_link = getattr(agent, "control_root_link", None)
    if root_link is None:
        root_link = agent.hand_root_link
    return to_numpy(root_link.pose.to_transformation_matrix())[0].astype(
        np.float32
    )


def _pose_matrix(translation, orientation) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = Rotation.from_rotvec(
        np.asarray(orientation, dtype=np.float32).reshape(3)
    ).as_matrix()
    transform[:3, 3] = np.asarray(translation, dtype=np.float32).reshape(3)
    return transform


def _smoothstep(alpha: float) -> np.float32:
    alpha = np.float32(np.clip(alpha, 0.0, 1.0))
    return np.float32(alpha * alpha * (3.0 - 2.0 * alpha))


def _validate_config(config: FreeHandExecutionConfig) -> None:
    if config.lift_height_m <= 0.0 or config.lift_success_threshold_m <= 0.0:
        raise ValueError("lift heights must be positive")
    if not 0.0 <= config.preshape_fraction <= 1.0:
        raise ValueError("preshape_fraction must be between 0 and 1")
    for name in (
        "generator_steps",
        "placement_steps",
        "close_steps",
        "settle_steps",
        "lift_steps",
    ):
        if int(getattr(config, name)) <= 0:
            raise ValueError(f"{name} must be positive")


def execute_refined_free_hand_grasp(
    env,
    *,
    refined_hand_trans_world: np.ndarray,
    refined_hand_global_orient_world: np.ndarray,
    refined_hand_joints: np.ndarray,
    refined_hand_joint_names: list[str],
    camera_names: list[str],
    config: FreeHandExecutionConfig,
    contract_fraction: float,
    four_finger_contract_fraction: float | None,
    contract_steps: int,
):
    controller = SequentialFreeHandExecutor(
        env,
        initial_hand_trans_world=refined_hand_trans_world,
        initial_hand_global_orient_world=refined_hand_global_orient_world,
        initial_hand_joints=refined_hand_joints,
        initial_hand_joint_names=refined_hand_joint_names,
        camera_names=camera_names,
        config=config,
    )
    joint_limits = free_hand_joint_limits(env, refined_hand_joint_names)
    target_joints = np.clip(
        np.asarray(refined_hand_joints, dtype=np.float32),
        joint_limits[:, 0],
        joint_limits[:, 1],
    )
    contract_fractions = joint_contract_fractions(
        refined_hand_joint_names,
        default_fraction=contract_fraction,
        four_finger_fraction=four_finger_contract_fraction,
    )
    contracted_joints = target_joints + contract_fractions * (
        joint_limits[:, 1] - target_joints
    )
    controller.step_target(
        root_translation=refined_hand_trans_world,
        root_orientation=refined_hand_global_orient_world,
        joints=contracted_joints,
        control_steps=contract_steps,
        phase="contract_hand",
    )
    return controller.finish_with_fixed_lift()


def joint_contract_fractions(
    joint_names: list[str],
    *,
    default_fraction: float,
    four_finger_fraction: float | None,
) -> np.ndarray:
    fractions = np.full(len(joint_names), default_fraction, dtype=np.float32)
    if four_finger_fraction is None:
        return fractions
    four_fingers = ("index", "middle", "ring", "pinky")
    mask = np.asarray(
        [any(finger in name.lower() for finger in four_fingers) for name in joint_names]
    )
    fractions[mask] = np.float32(four_finger_fraction)
    return fractions
