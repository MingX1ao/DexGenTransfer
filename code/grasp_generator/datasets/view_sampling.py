from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


WristAxis = Literal["x", "y", "z"]
_HIDDEN_SURFACE_IMAGE_RESOLUTION = 192
_HIDDEN_SURFACE_CANDIDATE_MULTIPLIER = 32


@dataclass(frozen=True)
class SyntheticView:
    object_T_gripper: np.ndarray
    gripper_T_wrist: np.ndarray
    object_T_wrist: np.ndarray
    approach_direction_object: np.ndarray
    object_center: np.ndarray


def make_wrist_aligned_view(
    *,
    wrist_translation: np.ndarray,
    wrist_rotation_matrix: np.ndarray,
    object_points: np.ndarray,
    wrist_axis: WristAxis = "x",
    gripper_origin_offset_m: float = 0.08,
) -> SyntheticView:
    wrist_translation = np.asarray(wrist_translation, dtype=np.float32).reshape(3)
    wrist_rotation = np.asarray(wrist_rotation_matrix, dtype=np.float32).reshape(3, 3)
    object_points = np.asarray(object_points, dtype=np.float32)
    if object_points.ndim != 2 or object_points.shape[1] != 3:
        raise ValueError(f"object_points must have shape (N, 3), got {object_points.shape}")
    if gripper_origin_offset_m < 0.0:
        raise ValueError("gripper_origin_offset_m must be non-negative")

    object_center = object_points.mean(axis=0).astype(np.float32)
    approach = _axis_from_rotation(wrist_rotation, wrist_axis)
    to_object = object_center - wrist_translation
    if float(np.linalg.norm(to_object)) <= 1e-8:
        raise ValueError("wrist translation must not equal object center")
    if float(np.dot(approach, to_object)) < 0.0:
        approach = -approach
    approach = _normalize(approach)

    y_hint = wrist_rotation[:, 1].astype(np.float32)
    if abs(float(np.dot(_normalize(y_hint), approach))) > 0.95:
        y_hint = wrist_rotation[:, 2].astype(np.float32)
    z_axis = _normalize(np.cross(approach, y_hint))
    y_axis = _normalize(np.cross(z_axis, approach))
    object_R_gripper = np.stack([approach, y_axis, z_axis], axis=1).astype(np.float32)
    gripper_origin = wrist_translation + approach * np.float32(gripper_origin_offset_m)

    object_T_wrist = np.eye(4, dtype=np.float32)
    object_T_wrist[:3, :3] = wrist_rotation
    object_T_wrist[:3, 3] = wrist_translation
    object_T_gripper = np.eye(4, dtype=np.float32)
    object_T_gripper[:3, :3] = object_R_gripper
    object_T_gripper[:3, 3] = gripper_origin
    gripper_T_wrist = invert_transform(object_T_gripper) @ object_T_wrist

    return SyntheticView(
        object_T_gripper=object_T_gripper.astype(np.float32),
        gripper_T_wrist=gripper_T_wrist.astype(np.float32),
        object_T_wrist=object_T_wrist.astype(np.float32),
        approach_direction_object=approach.astype(np.float32),
        object_center=object_center.astype(np.float32),
    )


def sample_visible_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float,
    view_origin_object: np.ndarray,
    num_points: int,
    seed: int,
) -> np.ndarray:
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    scaled_vertices = np.asarray(vertices, dtype=np.float32) * np.float32(scale)
    triangles = scaled_vertices[np.asarray(faces, dtype=np.int64)]
    triangles = _filter_degenerate_triangles(triangles)
    view_origin = np.asarray(view_origin_object, dtype=np.float32).reshape(3)
    normals = _triangle_normals(triangles)
    centroids = triangles.mean(axis=1)
    to_view = view_origin[None, :] - centroids
    visible = np.einsum("ij,ij->i", normals, to_view) > 0.0
    if not np.any(visible):
        raise ValueError("no mesh faces are visible from the synthetic view")
    visible_triangles = triangles[visible]
    areas = _triangle_areas(visible_triangles)
    if not np.all(np.isfinite(areas)) or float(areas.sum()) <= 0.0:
        raise ValueError("visible mesh surface area must be positive")
    rng = np.random.default_rng(seed)
    candidate_count = max(
        num_points * _HIDDEN_SURFACE_CANDIDATE_MULTIPLIER,
        _HIDDEN_SURFACE_IMAGE_RESOLUTION * _HIDDEN_SURFACE_IMAGE_RESOLUTION // 2,
    )
    candidate_points = _sample_triangles(visible_triangles, areas, candidate_count, rng)
    visible_points = _hidden_surface_remove(
        candidate_points,
        view_origin=view_origin,
        object_center=scaled_vertices.mean(axis=0),
        image_resolution=_HIDDEN_SURFACE_IMAGE_RESOLUTION,
    )
    if visible_points.shape[0] == 0:
        raise ValueError("hidden-surface removal removed all visible candidates")
    selected_indices = rng.choice(
        visible_points.shape[0],
        size=num_points,
        replace=visible_points.shape[0] < num_points,
    )
    return visible_points[selected_indices].astype(np.float32)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _axis_from_rotation(rotation: np.ndarray, axis: WristAxis) -> np.ndarray:
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    return rotation[:, axis_index].astype(np.float32)


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return (vector / np.float32(norm)).astype(np.float32)


def _sample_triangles(
    triangles: np.ndarray,
    areas: np.ndarray,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    face_indices = rng.choice(len(triangles), size=num_points, p=areas / areas.sum())
    selected = triangles[face_indices]
    u = rng.random(num_points, dtype=np.float32)
    v = rng.random(num_points, dtype=np.float32)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    points = selected[:, 0] + u[:, None] * (selected[:, 1] - selected[:, 0]) + v[:, None] * (
        selected[:, 2] - selected[:, 0]
    )
    return points.astype(np.float32)


def _hidden_surface_remove(
    points: np.ndarray,
    *,
    view_origin: np.ndarray,
    object_center: np.ndarray,
    image_resolution: int,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    view_origin = np.asarray(view_origin, dtype=np.float32).reshape(3)
    object_center = np.asarray(object_center, dtype=np.float32).reshape(3)
    forward = _normalize(object_center - view_origin)
    right = _orthogonal_axis(forward)
    up = _normalize(np.cross(right, forward))

    relative = points - view_origin[None, :]
    depth = relative @ forward
    in_front = depth > 0.0
    if not np.any(in_front):
        return np.empty((0, 3), dtype=np.float32)
    points = points[in_front]
    relative = relative[in_front]
    depth = depth[in_front]
    x = relative @ right
    y = relative @ up

    xy = np.stack([x, y], axis=1)
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = xy_max - xy_min
    valid_axes = span > 1e-8
    if not np.any(valid_axes):
        nearest = int(np.argmin(depth))
        return points[nearest : nearest + 1]
    span = np.where(valid_axes, span, 1.0).astype(np.float32)
    normalized = (xy - xy_min[None, :]) / span[None, :]
    pixel = np.floor(normalized * np.float32(image_resolution - 1)).astype(np.int64)
    pixel = np.clip(pixel, 0, image_resolution - 1)
    linear_pixel = pixel[:, 1] * image_resolution + pixel[:, 0]

    order = np.lexsort((depth, linear_pixel))
    sorted_pixels = linear_pixel[order]
    first_in_pixel = np.concatenate(
        [np.asarray([True]), sorted_pixels[1:] != sorted_pixels[:-1]],
        axis=0,
    )
    visible_indices = order[first_in_pixel]
    return points[visible_indices].astype(np.float32)


def _orthogonal_axis(axis: np.ndarray) -> np.ndarray:
    axis = _normalize(axis)
    candidates = np.eye(3, dtype=np.float32)
    dots = np.abs(candidates @ axis)
    hint = candidates[int(np.argmin(dots))]
    return _normalize(np.cross(hint, axis))


def _triangle_normals(triangles: np.ndarray) -> np.ndarray:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12)
    if not np.any(valid):
        raise ValueError("mesh contains degenerate triangle")
    return (normals[valid] / norms[valid, None]).astype(np.float32)


def _triangle_areas(triangles: np.ndarray) -> np.ndarray:
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return (0.5 * np.linalg.norm(cross, axis=1)).astype(np.float64)


def _filter_degenerate_triangles(triangles: np.ndarray, *, area_eps: float = 1e-12) -> np.ndarray:
    areas = _triangle_areas(triangles)
    valid = np.isfinite(areas) & (areas > area_eps)
    if not np.any(valid):
        raise ValueError("mesh contains degenerate triangle")
    return triangles[valid]
