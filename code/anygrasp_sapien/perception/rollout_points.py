from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from anygrasp_sapien.perception.generator_points import sample_point_indices
from anygrasp_sapien.perception.rgbd import to_numpy


POINT_SEMANTIC_OBJECT = 1
POINT_SEMANTIC_TABLE = 2
EXCLUDED_SCENE_ENTITY_NAMES = frozenset({"goal_site"})


@dataclass(frozen=True)
class WorldPointCloud:
    points: np.ndarray
    semantic: np.ndarray


def set_world_camera_pose(env, camera_name: str, pose) -> None:
    sensor = env.unwrapped._sensors[camera_name]
    if sensor.entity is not None:
        raise ValueError(f"{camera_name} is mounted and cannot use a world pose")
    sensor.camera.local_pose = pose.sp if hasattr(pose, "sp") else pose


def capture_initial_world_pointclouds(
    env,
    *,
    top_camera: str,
    side_camera: str,
    num_points: int,
    object_num_points: int,
    min_depth_m: float,
    max_depth_m: float,
    seed: int,
) -> tuple[
    dict[str, WorldPointCloud],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    unwrapped = env.unwrapped
    unwrapped.scene.update_render(
        update_sensors=True, update_human_render_cameras=False
    )
    unwrapped.capture_sensor_data()
    params = unwrapped.get_sensor_params()
    raw = {}
    for name in (top_camera, side_camera):
        sensor_obs = unwrapped._sensors[name].get_obs(
            rgb=False,
            depth=True,
            position=False,
            segmentation=True,
        )
        raw[name] = _world_points_from_sensor(
            env,
            sensor_obs=sensor_obs,
            sensor_params=params[name],
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
        )
    if unwrapped.backend.render_device.is_cuda():
        torch.cuda.synchronize()

    top = _sample_cloud(raw[top_camera], num_points, seed=seed)
    side = _sample_cloud(raw[side_camera], num_points, seed=seed + 1)
    top_half = _sample_cloud(raw[top_camera], num_points // 2, seed=seed + 2)
    side_half = _sample_cloud(
        raw[side_camera], num_points - num_points // 2, seed=seed + 3
    )
    fused_points = np.concatenate([top_half.points, side_half.points], axis=0)
    fused_semantic = np.concatenate(
        [top_half.semantic, side_half.semantic], axis=0
    )
    permutation = np.random.default_rng(seed + 4).permutation(num_points)
    fused = WorldPointCloud(
        points=fused_points[permutation].astype(np.float32),
        semantic=fused_semantic[permutation].astype(np.uint8),
    )
    object_clouds = {
        "top": _sample_object_points(
            raw[top_camera], object_num_points, seed=seed + 5
        ),
        "side": _sample_object_points(
            raw[side_camera], object_num_points, seed=seed + 6
        ),
    }
    top_object = _sample_object_points(
        raw[top_camera], object_num_points // 2, seed=seed + 7
    )
    side_object = _sample_object_points(
        raw[side_camera],
        object_num_points - object_num_points // 2,
        seed=seed + 8,
    )
    object_fused = np.concatenate([top_object, side_object], axis=0)
    object_fused = object_fused[
        np.random.default_rng(seed + 9).permutation(object_num_points)
    ].astype(np.float32)
    object_clouds["fused"] = object_fused
    world_t_camera = {
        name: _invert_extrinsic(to_numpy(params[name]["extrinsic_cv"])[0])
        for name in (top_camera, side_camera)
    }
    return (
        {"top": top, "side": side, "fused": fused},
        object_clouds,
        world_t_camera,
    )


def _world_points_from_sensor(
    env,
    *,
    sensor_obs: dict,
    sensor_params: dict,
    min_depth_m: float,
    max_depth_m: float,
) -> WorldPointCloud:
    depth = to_numpy(sensor_obs["depth"])[0, ..., 0].astype(np.float32) / 1000.0
    segmentation = to_numpy(sensor_obs["segmentation"])[0, ..., 0]
    intrinsic = to_numpy(sensor_params["intrinsic_cv"])[0].astype(np.float32)
    extrinsic = to_numpy(sensor_params["extrinsic_cv"])[0].astype(np.float32)
    height, width = depth.shape
    xmap, ymap = np.meshgrid(np.arange(width), np.arange(height))
    points = np.stack(
        [
            (xmap - intrinsic[0, 2]) / intrinsic[0, 0] * depth,
            (ymap - intrinsic[1, 2]) / intrinsic[1, 1] * depth,
            depth,
        ],
        axis=-1,
    )
    valid = np.isfinite(depth) & (depth > min_depth_m) & (depth < max_depth_m)
    segmentation = segmentation[valid]
    points = points[valid].astype(np.float32)

    mapping = env.unwrapped.segmentation_id_map
    robot_names = set(env.unwrapped.robot_link_names)
    robot_ids = {
        int(value)
        for value, entity in mapping.items()
        if getattr(entity, "name", None) in robot_names
    }
    excluded_scene_ids = {
        int(value)
        for value, entity in mapping.items()
        if getattr(entity, "name", None) in EXCLUDED_SCENE_ENTITY_NAMES
    }
    object_prefixes = tuple(
        f"{model_id}-" for model_id in env.unwrapped.available_model_ids
    )
    object_ids = {
        int(value)
        for value, entity in mapping.items()
        if getattr(entity, "name", "").startswith(object_prefixes)
    }
    if not object_ids:
        raise RuntimeError("no DexGraspNet object segmentation IDs were found")
    excluded_ids = robot_ids | excluded_scene_ids
    keep = ~np.isin(segmentation, list(excluded_ids))
    points = points[keep]
    segmentation = segmentation[keep]
    if not len(points):
        raise ValueError("no points remain after removing the robot")
    world_points = _transform_points(_invert_extrinsic(extrinsic), points)
    semantic = np.where(
        np.isin(segmentation, list(object_ids)),
        POINT_SEMANTIC_OBJECT,
        POINT_SEMANTIC_TABLE,
    ).astype(np.uint8)
    return WorldPointCloud(world_points, semantic)


def _sample_cloud(cloud: WorldPointCloud, count: int, *, seed: int) -> WorldPointCloud:
    indices = sample_point_indices(len(cloud.points), count, seed=seed)
    return WorldPointCloud(
        cloud.points[indices].astype(np.float32),
        cloud.semantic[indices].astype(np.uint8),
    )


def _sample_object_points(
    cloud: WorldPointCloud, count: int, *, seed: int
) -> np.ndarray:
    object_points = cloud.points[cloud.semantic == POINT_SEMANTIC_OBJECT]
    if not len(object_points):
        raise ValueError("camera has no visible DexGraspNet object points")
    indices = sample_point_indices(len(object_points), count, seed=seed)
    return object_points[indices].astype(np.float32)


def _invert_extrinsic(extrinsic_cv: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :4] = np.asarray(extrinsic_cv, dtype=np.float32).reshape(3, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (
        points @ transform[:3, :3].T + transform[:3, 3]
    ).astype(np.float32)
