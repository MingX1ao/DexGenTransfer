from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def sample_surface_queries(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    num_queries: int,
    jitter_scale: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if points.shape != normals.shape:
        raise ValueError("points and normals must have matching shape")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if num_queries <= 0:
        raise ValueError("num_queries must be positive")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, points.shape[0], size=num_queries)
    query_points = points[indices].astype(np.float32, copy=True)
    query_normals = normals[indices].astype(np.float32, copy=False)
    if jitter_scale > 0.0:
        jitter = rng.normal(scale=jitter_scale, size=query_points.shape).astype(np.float32)
        query_points = query_points + jitter
    return query_points, query_normals


def sample_local_patch(
    points: np.ndarray,
    normals: np.ndarray,
    query_index: int,
    *,
    k: int = 64,
) -> np.ndarray:
    if points.shape != normals.shape:
        raise ValueError("points and normals must have matching shape")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not (0 <= query_index < points.shape[0]):
        raise IndexError("query_index out of range")
    if k <= 0:
        raise ValueError("k must be positive")
    query = points[query_index]
    distances = np.linalg.norm(points - query[None, :], axis=1)
    patch_indices = np.argpartition(distances, kth=min(k, points.shape[0] - 1))[:k]
    patch_points = points[patch_indices] - query[None, :]
    patch_normals = normals[patch_indices]
    return np.concatenate([patch_points, patch_normals], axis=1).astype(np.float32, copy=False)


class LocalPatchIndex:
    def __init__(self, points: np.ndarray, normals: np.ndarray) -> None:
        if points.shape != normals.shape:
            raise ValueError("points and normals must have matching shape")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        self.points = points
        self.normals = normals
        self.tree = cKDTree(points)

    def sample(self, query_index: int, *, k: int) -> np.ndarray:
        if not (0 <= query_index < self.points.shape[0]):
            raise IndexError("query_index out of range")
        if k <= 0:
            raise ValueError("k must be positive")
        k = min(k, self.points.shape[0])
        _, patch_indices = self.tree.query(self.points[query_index], k=k)
        patch_indices = np.atleast_1d(patch_indices)
        patch_points = self.points[patch_indices] - self.points[query_index][None, :]
        patch_normals = self.normals[patch_indices]
        return np.concatenate([patch_points, patch_normals], axis=1).astype(np.float32, copy=False)
