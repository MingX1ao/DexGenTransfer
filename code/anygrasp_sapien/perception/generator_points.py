from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame


@dataclass(frozen=True)
class GeneratorPointCloud:
    raw_points: np.ndarray
    world_points: np.ndarray
    colors: np.ndarray
    selected_indices: np.ndarray


def build_generator_pointcloud(
    frame: RgbdFrame,
    *,
    num_points: int = 2048,
    min_depth_m: float = 0.08,
    max_depth_m: float = 5.0,
    world_from_source: np.ndarray | None = None,
    seed: int = 0,
) -> GeneratorPointCloud:
    """Build the scene cloud consumed by the learned segmentation model.

    The depth limits are the only geometric filter. In particular, this path does
    not use simulator object poses, table heights, or robot link locations.
    """
    points, colors = build_camera_pointcloud(frame, min_depth_m, max_depth_m)
    if points.shape[0] == 0:
        raise ValueError("no valid points remain for grasp generator input")
    selected = sample_point_indices(points.shape[0], num_points, seed=seed)
    scene = points[selected].astype(np.float32)
    world = (
        transform_points(world_from_source, scene)
        if world_from_source is not None
        else scene
    )
    return GeneratorPointCloud(
        raw_points=scene,
        world_points=world.astype(np.float32),
        colors=colors[selected].astype(np.float32),
        selected_indices=selected.astype(np.int64),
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
