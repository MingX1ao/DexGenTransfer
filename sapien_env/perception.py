"""RGB-D extraction and generator point-cloud construction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grasp_generator.geometry import invert_transform, transform_points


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
    world_points: np.ndarray
    source_names: np.ndarray
    filtered_points_by_source: dict[str, np.ndarray]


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
    camera_names = list(frames)
    quotas = _balanced_quotas(num_points, len(camera_names))
    points_parts = []
    source_parts = []
    for source_index, (camera_name, quota) in enumerate(zip(camera_names, quotas, strict=True)):
        frame = frames[camera_name]
        camera_points = build_camera_pointcloud(frame, source_min_depth_m, source_max_depth_m)
        world_from_camera = camera_to_world(frame.extrinsic_cv)
        world_points_by_source[camera_name] = transform_points(
            world_from_camera, camera_points
        )
        points_parts.append(sample_or_interpolate_points(
            world_points_by_source[camera_name], quota, seed=seed + source_index
        ))
        source_parts.append(np.full(quota, camera_name, dtype=object))

    scene_world = np.concatenate(points_parts, axis=0).astype(np.float32)
    sources = np.concatenate(source_parts, axis=0)
    permutation = np.random.default_rng(int(seed) + len(camera_names)).permutation(
        len(scene_world)
    )
    scene_world = scene_world[permutation]
    return GeneratorPointCloud(
        world_points=scene_world,
        source_names=sources[permutation],
        filtered_points_by_source=world_points_by_source,
    )


def _balanced_quotas(total: int, source_count: int) -> list[int]:
    if total < source_count:
        raise ValueError("num_points must be at least the number of cameras")
    base, remainder = divmod(int(total), int(source_count))
    return [base + (index < remainder) for index in range(source_count)]


def sample_or_interpolate_points(
    points: np.ndarray,
    num_points: int,
    *,
    seed: int,
) -> np.ndarray:
    """Resize a cloud by sampling points or interpolating along local edges."""
    points = np.asarray(points, dtype=np.float32)
    if not len(points) or num_points <= 0:
        raise ValueError("point counts must be positive")
    rng = np.random.default_rng(int(seed))
    if len(points) >= int(num_points):
        indices = rng.choice(len(points), size=int(num_points), replace=False)
        return points[indices]
    if len(points) == 1:
        indices = np.zeros(int(num_points), dtype=np.int64)
        return points[indices]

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
    return np.concatenate([points, interpolated_points], axis=0)


def build_camera_pointcloud(
    frame: RgbdFrame,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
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
    return points[valid].astype(np.float32)


def camera_to_world(extrinsic_cv: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :4] = np.asarray(extrinsic_cv, dtype=np.float32).reshape(3, 4)
    return invert_transform(transform)
