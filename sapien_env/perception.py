"""RGB-D extraction and generator point-cloud construction."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RgbdFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsic_cv: np.ndarray
    extrinsic_cv: np.ndarray
    cam2world_gl: np.ndarray


def to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def remove_single_batch(value: np.ndarray, name: str) -> np.ndarray:
    if value.shape[0] != 1:
        raise ValueError(f"{name} must have batch size 1, got shape {value.shape}")
    return value[0]


def extract_base_camera_rgbd(obs: dict, camera_name: str = "base_camera") -> RgbdFrame:
    sensor_data = obs["sensor_data"][camera_name]
    sensor_param = obs["sensor_param"][camera_name]

    rgb = remove_single_batch(to_numpy(sensor_data["rgb"]), "rgb")
    depth = remove_single_batch(to_numpy(sensor_data["depth"]), "depth")
    intrinsic_cv = remove_single_batch(to_numpy(sensor_param["intrinsic_cv"]), "intrinsic_cv")
    extrinsic_cv = remove_single_batch(to_numpy(sensor_param["extrinsic_cv"]), "extrinsic_cv")
    cam2world_gl = remove_single_batch(to_numpy(sensor_param["cam2world_gl"]), "cam2world_gl")

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected rgb uint8 HxWx3, got {rgb.shape} {rgb.dtype}")
    if depth.ndim != 3 or depth.shape[2] != 1 or not np.issubdtype(depth.dtype, np.integer):
        raise ValueError(f"Expected integer depth HxWx1 in millimeters, got {depth.shape} {depth.dtype}")
    if intrinsic_cv.shape != (3, 3):
        raise ValueError(f"Expected intrinsic_cv shape (3, 3), got {intrinsic_cv.shape}")
    if extrinsic_cv.shape != (3, 4):
        raise ValueError(f"Expected extrinsic_cv shape (3, 4), got {extrinsic_cv.shape}")
    if cam2world_gl.shape != (4, 4):
        raise ValueError(f"Expected cam2world_gl shape (4, 4), got {cam2world_gl.shape}")

    return RgbdFrame(
        rgb=rgb.astype(np.float32) / 255.0,
        depth_m=depth[..., 0].astype(np.float32) / 1000.0,
        intrinsic_cv=intrinsic_cv.astype(np.float32),
        extrinsic_cv=extrinsic_cv.astype(np.float32),
        cam2world_gl=cam2world_gl.astype(np.float32),
    )


def copy_rgbd_frame(frame: RgbdFrame) -> RgbdFrame:
    return RgbdFrame(
        rgb=np.array(frame.rgb, copy=True),
        depth_m=np.array(frame.depth_m, copy=True),
        intrinsic_cv=np.array(frame.intrinsic_cv, copy=True),
        extrinsic_cv=np.array(frame.extrinsic_cv, copy=True),
        cam2world_gl=np.array(frame.cam2world_gl, copy=True),
    )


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
    scene, sampled_colors, selected = sample_or_interpolate_points(
        points, colors, num_points, seed=seed
    )
    world = (
        transform_points(world_from_source, scene)
        if world_from_source is not None
        else scene
    )
    return GeneratorPointCloud(
        raw_points=scene,
        world_points=world.astype(np.float32),
        colors=sampled_colors,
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
        sampled, sampled_source_colors, indices = sample_or_interpolate_points(
            points,
            colors_by_source[camera_name],
            quota,
            seed=int(seed) + source_index,
        )
        sampled_points.append(sampled)
        sampled_colors.append(sampled_source_colors)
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


def build_world_fused_generator_pointcloud(
    frames: dict[str, RgbdFrame],
    *,
    num_points: int = 2048,
    source_min_depth_m: float = 0.01,
    source_max_depth_m: float = 5.0,
    seed: int = 0,
) -> GeneratorPointCloud:
    """Project every RGB-D source directly into world coordinates, then fuse."""
    if not frames:
        raise ValueError("at least one RGB-D frame is required")
    world_points_by_source: dict[str, np.ndarray] = {}
    colors_by_source: dict[str, np.ndarray] = {}
    for camera_name, frame in frames.items():
        camera_points, camera_colors = build_camera_pointcloud(
            frame, source_min_depth_m, source_max_depth_m
        )
        if not len(camera_points):
            raise ValueError(f"no valid points remain for camera {camera_name!r}")
        world_from_camera = _invert_rigid_transform(
            _as_homogeneous_extrinsic(frame.extrinsic_cv)
        )
        world_points_by_source[camera_name] = transform_points(
            world_from_camera, camera_points
        )
        colors_by_source[camera_name] = camera_colors

    camera_names = list(frames)
    quotas = _balanced_quotas(num_points, len(camera_names))
    points_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    for source_index, (camera_name, quota) in enumerate(
        zip(camera_names, quotas, strict=True)
    ):
        sampled, colors, indices = sample_or_interpolate_points(
            world_points_by_source[camera_name],
            colors_by_source[camera_name],
            quota,
            seed=int(seed) + source_index,
        )
        points_parts.append(sampled)
        color_parts.append(colors)
        index_parts.append(indices)
        source_parts.append(np.full(quota, camera_name, dtype=object))

    scene_world = np.concatenate(points_parts, axis=0).astype(np.float32)
    colors = np.concatenate(color_parts, axis=0).astype(np.float32)
    indices = np.concatenate(index_parts, axis=0).astype(np.int64)
    sources = np.concatenate(source_parts, axis=0)
    permutation = np.random.default_rng(int(seed) + len(camera_names)).permutation(
        len(scene_world)
    )
    scene_world = scene_world[permutation]
    return GeneratorPointCloud(
        raw_points=scene_world,
        world_points=scene_world,
        colors=colors[permutation],
        selected_indices=indices[permutation],
        source_names=sources[permutation],
        filtered_points_by_source=world_points_by_source,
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


def sample_or_interpolate_points(
    points: np.ndarray,
    colors: np.ndarray,
    num_points: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize a colored cloud, interpolating local edges instead of duplicating points."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("points and colors must both have shape (N, 3)")
    if not len(points) or num_points <= 0:
        raise ValueError("point counts must be positive")
    rng = np.random.default_rng(int(seed))
    if len(points) >= int(num_points):
        indices = rng.choice(len(points), size=int(num_points), replace=False)
        return points[indices], colors[indices], indices.astype(np.int64)
    if len(points) == 1:
        indices = np.zeros(int(num_points), dtype=np.int64)
        return points[indices], colors[indices], indices

    missing = int(num_points) - len(points)
    # Query a small local neighbourhood without constructing an NxN distance matrix.
    from scipy.spatial import cKDTree

    neighbor_count = min(9, len(points))
    neighbors = cKDTree(points).query(points, k=neighbor_count, workers=1)[1]
    neighbors = np.asarray(neighbors, dtype=np.int64)[:, 1:]
    anchors = rng.permutation(len(points))
    anchors = np.resize(anchors, missing)
    slots = rng.integers(0, neighbors.shape[1], size=missing)
    partners = neighbors[anchors, slots]
    weights = rng.random((missing, 1), dtype=np.float32)
    interpolated_points = points[anchors] + weights * (points[partners] - points[anchors])
    interpolated_colors = colors[anchors] + weights * (colors[partners] - colors[anchors])
    source_indices = np.where(weights[:, 0] <= 0.5, anchors, partners)
    return (
        np.concatenate([points, interpolated_points], axis=0).astype(np.float32),
        np.concatenate([colors, interpolated_colors], axis=0).astype(np.float32),
        np.concatenate([np.arange(len(points)), source_indices]).astype(np.int64),
    )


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
