from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame


@dataclass(frozen=True)
class GeneratorPointCloud:
    raw_points: np.ndarray
    world_points: np.ndarray
    colors: np.ndarray
    selected_indices: np.ndarray
    source_names: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=object)
    )
    filtered_points_by_source: dict[str, np.ndarray] = field(default_factory=dict)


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
        source_names=np.full(scene.shape[0], "source", dtype=object),
        filtered_points_by_source={"source": points.astype(np.float32)},
    )


def build_fused_generator_pointcloud(
    frames: dict[str, RgbdFrame],
    *,
    reference_camera: str,
    num_points: int = 2048,
    source_min_depth_m: float = 0.01,
    source_max_depth_m: float = 5.0,
    reference_exclusion_radius_m: float = 0.12,
    world_from_reference: np.ndarray | None = None,
    seed: int = 0,
) -> GeneratorPointCloud:
    """Fuse RGB-D clouds in a reference camera frame using observation data only."""
    if not frames:
        raise ValueError("at least one RGB-D frame is required")
    if reference_camera not in frames:
        raise KeyError(f"reference camera {reference_camera!r} is not present")
    if reference_exclusion_radius_m < 0.0:
        raise ValueError("reference_exclusion_radius_m must be non-negative")

    reference_extrinsic = _as_homogeneous_extrinsic(
        frames[reference_camera].extrinsic_cv
    )
    filtered_by_source: dict[str, np.ndarray] = {}
    colors_by_source: dict[str, np.ndarray] = {}
    for camera_name, frame in frames.items():
        source_points, source_colors = build_camera_pointcloud(
            frame,
            source_min_depth_m,
            source_max_depth_m,
        )
        reference_from_source = reference_extrinsic @ _invert_rigid_transform(
            _as_homogeneous_extrinsic(frame.extrinsic_cv)
        )
        reference_points = transform_points(reference_from_source, source_points)
        keep = (
            np.linalg.norm(reference_points, axis=1)
            > float(reference_exclusion_radius_m)
        )
        filtered_by_source[camera_name] = reference_points[keep].astype(np.float32)
        colors_by_source[camera_name] = source_colors[keep].astype(np.float32)

    empty_sources = [
        name for name, points in filtered_by_source.items() if not len(points)
    ]
    if empty_sources:
        raise ValueError(
            "no points remain after reference-frame filtering for: "
            + ", ".join(empty_sources)
        )

    camera_names = list(frames)
    quotas = _balanced_quotas(num_points, len(camera_names))
    sampled_points: list[np.ndarray] = []
    sampled_colors: list[np.ndarray] = []
    sampled_indices: list[np.ndarray] = []
    sampled_sources: list[np.ndarray] = []
    camera_quotas = zip(camera_names, quotas, strict=True)
    for source_index, (camera_name, quota) in enumerate(camera_quotas):
        points = filtered_by_source[camera_name]
        indices = sample_point_indices(
            len(points), quota, seed=int(seed) + source_index
        )
        sampled_points.append(points[indices])
        sampled_colors.append(colors_by_source[camera_name][indices])
        sampled_indices.append(indices)
        sampled_sources.append(np.full(quota, camera_name, dtype=object))

    scene = np.concatenate(sampled_points, axis=0).astype(np.float32)
    colors = np.concatenate(sampled_colors, axis=0).astype(np.float32)
    selected = np.concatenate(sampled_indices, axis=0).astype(np.int64)
    sources = np.concatenate(sampled_sources, axis=0)
    permutation = np.random.default_rng(int(seed) + len(camera_names)).permutation(
        len(scene)
    )
    scene = scene[permutation]
    colors = colors[permutation]
    selected = selected[permutation]
    sources = sources[permutation]
    world = (
        transform_points(world_from_reference, scene)
        if world_from_reference is not None
        else scene
    )
    return GeneratorPointCloud(
        raw_points=scene,
        world_points=world.astype(np.float32),
        colors=colors,
        selected_indices=selected,
        source_names=sources,
        filtered_points_by_source=filtered_by_source,
    )


def _balanced_quotas(total: int, source_count: int) -> list[int]:
    if total < source_count:
        raise ValueError("num_points must be at least the number of cameras")
    base, remainder = divmod(int(total), int(source_count))
    return [base + (index < remainder) for index in range(source_count)]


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


def _as_homogeneous_extrinsic(extrinsic_cv: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :4] = np.asarray(extrinsic_cv, dtype=np.float32).reshape(3, 4)
    return transform


def _invert_rigid_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse
