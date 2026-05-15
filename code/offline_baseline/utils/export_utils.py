from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def heatmap_to_rgba(heatmap: np.ndarray) -> np.ndarray:
    clipped = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    red = np.round(255.0 * clipped).astype(np.uint8)
    green = np.round(180.0 * clipped).astype(np.uint8)
    blue = np.round(255.0 * (1.0 - clipped)).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    return np.stack([red, green, blue, alpha], axis=1)


def subtract_contact_points(
    collision_points: np.ndarray,
    contact_points: np.ndarray,
) -> np.ndarray:
    if collision_points.ndim != 2 or collision_points.shape[1] != 3:
        raise ValueError(
            f"collision_points must have shape (N, 3), got {collision_points.shape}"
        )
    if contact_points.ndim != 2 or contact_points.shape[1] != 3:
        raise ValueError(f"contact_points must have shape (K, 3), got {contact_points.shape}")

    collision_keys = np.round(collision_points, decimals=7)
    contact_keys = np.round(contact_points, decimals=7)
    collision_view = np.ascontiguousarray(collision_keys).view(
        np.dtype((np.void, collision_keys.dtype.itemsize * collision_keys.shape[1]))
    ).reshape(-1)
    contact_view = np.ascontiguousarray(contact_keys).view(
        np.dtype((np.void, contact_keys.dtype.itemsize * contact_keys.shape[1]))
    ).reshape(-1)
    keep_mask = ~np.isin(collision_view, contact_view)
    return collision_points[keep_mask]


def write_point_cloud(
    path: Path,
    *,
    vertices: np.ndarray,
    colors: np.ndarray,
) -> None:
    cloud = trimesh.points.PointCloud(vertices=vertices, colors=colors)
    cloud.export(path)
