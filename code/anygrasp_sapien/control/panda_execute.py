from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd, to_numpy


@dataclass
class ExecutionResult:
    frames_by_camera: dict[str, list[np.ndarray]]
    initial_object_height: float
    final_object_height: float
    max_object_height: float
    final_tcp_world: list[float]
    is_grasping_after_close: bool
    is_grasping_after_lift: bool


def execute_anygrasp_pose_grasp(
    env,
    grasp_center_world: np.ndarray,
    camera_names: list[str],
    tcp_rotation_world: np.ndarray,
    pregrasp_height: float = 0.18,
    lift_height: float = 0.25,
    steps_per_phase: int = 50,
    grasp_world_z_offset_m: float = 0.0,
    grasp_approach_offset_m: float = 0.0,
) -> ExecutionResult:
    frames_by_camera: dict[str, list[np.ndarray]] = {name: [] for name in camera_names}
    initial_object_height = _object_height(env)
    object_heights = [initial_object_height]

    grasp_offset = np.array([0.0, 0.0, grasp_world_z_offset_m], dtype=np.float32)
    grasp_offset += tcp_rotation_world[:, 2].astype(np.float32) * np.float32(grasp_approach_offset_m)
    grasp_pos = grasp_center_world + grasp_offset
    pregrasp_pos = grasp_pos + np.array([0.0, 0.0, pregrasp_height], dtype=np.float32)
    lift_pos = grasp_pos + np.array([0.0, 0.0, lift_height], dtype=np.float32)
    tcp_euler = Rotation.from_matrix(tcp_rotation_world).as_euler("xyz").astype(np.float32)

    _step_pose(env, pregrasp_pos, tcp_euler, gripper=1.0, steps=steps_per_phase, camera_names=camera_names, frames_by_camera=frames_by_camera, object_heights=object_heights)
    _step_pose(env, grasp_pos, tcp_euler, gripper=1.0, steps=steps_per_phase, camera_names=camera_names, frames_by_camera=frames_by_camera, object_heights=object_heights)
    _step_pose(env, grasp_pos, tcp_euler, gripper=-1.0, steps=steps_per_phase, camera_names=camera_names, frames_by_camera=frames_by_camera, object_heights=object_heights)
    is_grasping_after_close = _is_grasping(env)
    _step_pose(env, lift_pos, tcp_euler, gripper=-1.0, steps=steps_per_phase, camera_names=camera_names, frames_by_camera=frames_by_camera, object_heights=object_heights)

    final_object_height = object_heights[-1]
    return ExecutionResult(
        frames_by_camera=frames_by_camera,
        initial_object_height=initial_object_height,
        final_object_height=final_object_height,
        max_object_height=max(object_heights),
        final_tcp_world=_tcp_world_position(env).tolist(),
        is_grasping_after_close=is_grasping_after_close,
        is_grasping_after_lift=_is_grasping(env),
    )


def _step_pose(
    env,
    position: np.ndarray,
    euler_xyz: np.ndarray,
    gripper: float,
    steps: int,
    camera_names: list[str],
    frames_by_camera: dict[str, list[np.ndarray]],
    object_heights: list[float],
) -> None:
    position_root = _world_position_to_robot_root(env, position)
    rotation_root = _world_rotation_to_robot_root(env, Rotation.from_euler("xyz", euler_xyz).as_matrix())
    euler_root = Rotation.from_matrix(rotation_root).as_euler("xyz").astype(np.float32)
    action = np.zeros((7,), dtype=np.float32)
    action[:3] = position_root.astype(np.float32)
    action[3:6] = euler_root.astype(np.float32)
    action[6] = float(gripper)
    for _ in range(steps):
        obs, _, terminated, truncated, _ = env.step(action)
        for camera_name in camera_names:
            frame = extract_base_camera_rgbd(obs, camera_name)
            frames_by_camera[camera_name].append((frame.rgb * 255.0).astype(np.uint8))
        object_heights.append(_object_height(env))
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            break


def _object_height(env) -> float:
    return float(to_numpy(env.unwrapped.obj.pose.p)[0, 2])


def _is_grasping(env) -> bool:
    value = env.unwrapped.agent.is_grasping(env.unwrapped.obj)
    return bool(to_numpy(value)[0])


def _world_position_to_robot_root(env, position_world: np.ndarray) -> np.ndarray:
    root = to_numpy(env.unwrapped.agent.robot.pose.to_transformation_matrix())[0]
    return root[:3, :3].T @ (position_world - root[:3, 3])


def _world_rotation_to_robot_root(env, rotation_world: np.ndarray) -> np.ndarray:
    root = to_numpy(env.unwrapped.agent.robot.pose.to_transformation_matrix())[0]
    return root[:3, :3].T @ rotation_world


def _tcp_world_position(env) -> np.ndarray:
    tcp = to_numpy(env.unwrapped.agent.tcp.pose.to_transformation_matrix())[0]
    return tcp[:3, 3].astype(np.float32)
