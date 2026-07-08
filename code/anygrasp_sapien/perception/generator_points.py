from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer


@dataclass(frozen=True)
class GeneratorPointCloud:
    raw_points: np.ndarray
    source_points: np.ndarray
    world_points: np.ndarray
    normalized_points: np.ndarray
    colors: np.ndarray
    selected_indices: np.ndarray
    source_T_target: np.ndarray | None = None


def build_generator_pointcloud(
    frame: RgbdFrame,
    *,
    normalizer: GraspDataNormalizer,
    num_points: int = 2048,
    min_depth_m: float = 0.01,
    max_depth_m: float = 5.0,
    center: np.ndarray | None = None,
    radius_m: float | None = None,
    world_from_source: np.ndarray | None = None,
    object_center_world: np.ndarray | None = None,
    object_crop_half_extents_m: tuple[float, float, float] | None = None,
    table_height_world_m: float | None = None,
    table_clearance_m: float = 0.003,
    exclude_centers_world: np.ndarray | None = None,
    exclude_radius_m: float = 0.055,
    target_from_source: np.ndarray | None = None,
    seed: int = 0,
) -> GeneratorPointCloud:
    points, colors = build_camera_pointcloud(frame, min_depth_m, max_depth_m)
    if center is not None and radius_m is not None:
        center = np.asarray(center, dtype=np.float32).reshape(3)
        distances = np.linalg.norm(points - center[None, :], axis=1)
        keep = distances <= float(radius_m)
        points = points[keep]
        colors = colors[keep]
    if object_center_world is not None and object_crop_half_extents_m is not None:
        if world_from_source is None:
            raise ValueError("world_from_source is required for object-only crop")
        world_points = transform_points(world_from_source, points)
        center_world = np.asarray(object_center_world, dtype=np.float32).reshape(3)
        half_extents = np.asarray(object_crop_half_extents_m, dtype=np.float32).reshape(3)
        delta = np.abs(world_points - center_world[None, :])
        keep = np.all(delta <= half_extents[None, :], axis=1)
        if table_height_world_m is not None:
            keep &= world_points[:, 2] > float(table_height_world_m) + float(table_clearance_m)
        if exclude_centers_world is not None:
            centers = np.asarray(exclude_centers_world, dtype=np.float32).reshape(-1, 3)
            if centers.shape[0] > 0:
                distances = np.linalg.norm(
                    world_points[:, None, :] - centers[None, :, :],
                    axis=2,
                )
                keep &= np.min(distances, axis=1) > float(exclude_radius_m)
        points = points[keep]
        colors = colors[keep]
    if points.shape[0] == 0:
        raise ValueError("no valid points remain for grasp generator input")
    selected = sample_point_indices(points.shape[0], num_points, seed=seed)
    source = points[selected].astype(np.float32)
    world = (
        transform_points(world_from_source, source)
        if world_from_source is not None
        else source
    )
    target = (
        transform_points(target_from_source, source)
        if target_from_source is not None
        else source
    )
    return GeneratorPointCloud(
        raw_points=target.astype(np.float32),
        source_points=source,
        world_points=world.astype(np.float32),
        normalized_points=normalizer.normalize_points(target).astype(np.float32),
        colors=colors[selected].astype(np.float32),
        selected_indices=selected.astype(np.int64),
        source_T_target=None
        if target_from_source is None
        else np.asarray(target_from_source, dtype=np.float32).reshape(4, 4),
    )


def sample_point_indices(count: int, num_points: int, *, seed: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("count must be positive")
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    rng = np.random.default_rng(int(seed))
    replace = count < int(num_points)
    return rng.choice(count, size=int(num_points), replace=replace)


def build_camera_pointcloud(
    frame: RgbdFrame,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = frame.depth_m.shape
    fx = float(frame.intrinsic_cv[0, 0])
    fy = float(frame.intrinsic_cv[1, 1])
    cx = float(frame.intrinsic_cv[0, 2])
    cy = float(frame.intrinsic_cv[1, 2])

    xmap, ymap = np.meshgrid(np.arange(width), np.arange(height))
    z = frame.depth_m
    x = (xmap.astype(np.float32) - cx) / fx * z
    y = (ymap.astype(np.float32) - cy) / fy * z
    points = np.stack([x, y, z], axis=-1)

    valid = np.isfinite(z) & (z > float(min_depth_m)) & (z < float(max_depth_m))
    return points[valid].astype(np.float32), frame.rgb[valid].astype(np.float32)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
