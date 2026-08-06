from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sapien
import torch
from scipy.spatial.transform import Rotation

from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd, to_numpy


@dataclass(frozen=True)
class FreeHandExecutionConfig:
    lift_height_m: float = 0.10
    preshape_fraction: float = 0.5
    placement_steps: int = 2
    close_steps: int = 40
    settle_steps: int = 20
    lift_steps: int = 50
    lift_success_threshold_m: float = 0.025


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
    is_grasping_after_close: bool
    is_grasping_after_lift: bool
    execution_status: str
    failure_reason: str | None
    max_finger_contact_count: int = 0
    max_palm_contact_count: int = 0
    max_finger_contact_impulse: float = 0.0
    max_palm_contact_impulse: float = 0.0


def free_hand_joint_limits(env, joint_names: list[str]) -> np.ndarray:
    agent = env.unwrapped.agent
    controller_names = list(agent.hand_joint_names)
    indices = {name.removeprefix("right_"): i for i, name in enumerate(controller_names)}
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
    _validate_config(config)
    agent = env.unwrapped.agent
    target_hand = _map_and_clamp_hand_joints(
        refined_hand_joints,
        refined_hand_joint_names,
        agent.hand_joint_names,
        agent.controller,
    )
    open_hand = np.zeros_like(target_hand)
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
    contact_history: list[dict[str, float | int]] = []

    _set_hand_state(env, target_root, preshape_hand)
    terminated = _run_hand_phase(
        env,
        name="placement_check",
        start_hand=preshape_hand,
        target_hand=preshape_hand,
        steps=config.placement_steps,
        camera_names=camera_names,
        frames_by_camera=frames_by_camera,
        object_heights=object_heights,
        phase_records=phase_records,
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
            start_hand=preshape_hand,
            target_hand=target_hand,
            steps=config.close_steps,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_close"
    is_grasping_after_close = not terminated and _is_grasping(env)
    contact_history.append(_contact_stats(env))

    if not terminated:
        terminated = _run_hand_phase(
            env,
            name="settle",
            start_hand=target_hand,
            target_hand=target_hand,
            steps=config.settle_steps,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_settle"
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
            phase_records=phase_records,
        )
        if terminated:
            status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_lift"

    final_root = _current_root_world(agent)
    contact_history.append(_contact_stats(env))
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
        is_grasping_after_close=is_grasping_after_close,
        is_grasping_after_lift=not terminated and _is_grasping(env),
        max_finger_contact_count=max((int(x["finger_count"]) for x in contact_history), default=0),
        max_palm_contact_count=max((int(x["palm_count"]) for x in contact_history), default=0),
        max_finger_contact_impulse=max((float(x["finger_impulse"]) for x in contact_history), default=0.0),
        max_palm_contact_impulse=max((float(x["palm_impulse"]) for x in contact_history), default=0.0),
        execution_status=status,
        failure_reason=failure_reason,
    )


def _run_hand_phase(
    env,
    *,
    name,
    start_hand,
    target_hand,
    steps,
    camera_names,
    frames_by_camera,
    object_heights,
    phase_records,
) -> bool:
    completed = 0
    terminated_early = False
    for step in range(int(steps)):
        alpha = _smoothstep((step + 1) / max(int(steps), 1))
        hand = start_hand + alpha * (target_hand - start_hand)
        observation, _, terminated, truncated, _ = env.step(hand)
        _record_frames(observation, camera_names, frames_by_camera)
        object_heights.append(_object_height(env))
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
    phase_records,
) -> bool:
    completed = 0
    terminated_early = False
    for step in range(int(steps)):
        alpha = _smoothstep((step + 1) / max(int(steps), 1))
        root = start_root.copy()
        root[:3, 3] = start_root[:3, 3] + alpha * (
            target_root[:3, 3] - start_root[:3, 3]
        )
        _set_root_pose(env, root)
        observation, _, terminated, truncated, _ = env.step(hand_qpos)
        _record_frames(observation, camera_names, frames_by_camera)
        object_heights.append(_object_height(env))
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


def _set_hand_state(env, root: np.ndarray, qpos: np.ndarray) -> None:
    agent = env.unwrapped.agent
    _set_root_pose(env, root)
    qpos_tensor = torch.as_tensor(
        qpos, dtype=agent.robot.get_qpos().dtype, device=agent.robot.get_qpos().device
    ).reshape(1, -1)
    agent.robot.set_qpos(qpos_tensor)
    agent.robot.set_qvel(torch.zeros_like(agent.robot.get_qvel()))
    _sync_after_state_write(env)
    agent.controller.reset()


def _set_root_pose(env, transform: np.ndarray) -> None:
    rotation_xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    quaternion_wxyz = np.roll(rotation_xyzw, 1)
    env.unwrapped.agent.robot.set_root_pose(
        sapien.Pose(transform[:3, 3], quaternion_wxyz)
    )
    _sync_after_state_write(env)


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
    return np.clip(
        ordered,
        np.asarray(controller.single_action_space.low, dtype=np.float32),
        np.asarray(controller.single_action_space.high, dtype=np.float32),
    ).astype(np.float32)


def _record_frames(observation, camera_names, frames_by_camera):
    for camera_name in camera_names:
        frame = extract_base_camera_rgbd(observation, camera_name)
        frames_by_camera[camera_name].append(
            np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
        )


def _is_grasping(env) -> bool:
    agent = env.unwrapped.agent
    object_position = _object_position(env)
    tip_positions = np.stack(
        [to_numpy(link.pose.p)[0].astype(np.float32) for link in agent.tip_links]
    )
    distances = np.linalg.norm(tip_positions - object_position[None, :], axis=1)
    return bool(np.count_nonzero(distances < 0.07) >= 2 and distances.mean() < 0.09)


def _contact_stats(env) -> dict[str, float | int]:
    """Best-effort SAPIEN contact summary; unavailable contacts yield zeros."""
    result: dict[str, float | int] = {
        "finger_count": 0, "palm_count": 0,
        "finger_impulse": 0.0, "palm_impulse": 0.0,
    }
    try:
        contacts = env.unwrapped.scene.get_contacts()
        obj = env.unwrapped.obj
    except Exception:
        return result
    fingers: set[str] = set()
    for contact in contacts:
        actors = (getattr(contact, "actor0", None), getattr(contact, "actor1", None))
        if obj not in actors:
            continue
        hand = actors[1] if actors[0] is obj else actors[0]
        label = str(getattr(hand, "name", "")).lower()
        impulse = sum(
            float(np.linalg.norm(np.asarray(getattr(point, "impulse", (0, 0, 0)), dtype=np.float32)))
            for point in getattr(contact, "points", ())
        )
        if any(token in label for token in ("finger", "thumb", "index", "middle", "ring", "pinky")):
            fingers.add(label)
            result["finger_impulse"] = float(result["finger_impulse"]) + impulse
        elif any(token in label for token in ("palm", "wrist", "hand")):
            result["palm_count"] = int(result["palm_count"]) + 1
            result["palm_impulse"] = float(result["palm_impulse"]) + impulse
    result["finger_count"] = len(fingers)
    return result


def _object_position(env) -> np.ndarray:
    return to_numpy(env.unwrapped.obj.pose.p)[0].astype(np.float32)


def _object_height(env) -> float:
    return float(_object_position(env)[2])


def _current_root_world(agent) -> np.ndarray:
    return to_numpy(agent.robot.pose.to_transformation_matrix())[0].astype(np.float32)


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
        "placement_steps",
        "close_steps",
        "settle_steps",
        "lift_steps",
    ):
        if int(getattr(config, name)) <= 0:
            raise ValueError(f"{name} must be positive")
