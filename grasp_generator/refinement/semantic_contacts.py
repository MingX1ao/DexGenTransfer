"""Derive object contact labels from generated MANO finger geometry."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from grasp_generator.retargeting.mano_model import MANO_FINGER_NAMES


def geometric_semantic_contacts(
    *,
    object_points: np.ndarray,
    mano_vertices: np.ndarray,
    finger_indices: dict[str, np.ndarray],
    sigma_m: float,
    d_max_m: float,
    binary_threshold_m: float,
) -> dict[str, np.ndarray]:
    points = np.asarray(object_points, dtype=np.float32)
    vertices = np.asarray(mano_vertices, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("object_points must have shape (N, 3) with N > 0")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("mano_vertices must have shape (V, 3)")

    distance_channels = np.empty(
        (points.shape[0], len(MANO_FINGER_NAMES)), dtype=np.float32
    )
    for channel, finger in enumerate(MANO_FINGER_NAMES):
        indices = np.asarray(finger_indices[finger], dtype=np.int64).reshape(-1)
        if indices.size == 0:
            raise ValueError(f"MANO finger region is empty: {finger}")
        distance_channels[:, channel] = cKDTree(vertices[indices]).query(
            points, workers=1
        )[0]

    score_channels = np.where(
        distance_channels <= d_max_m,
        np.exp(-np.square(distance_channels / sigma_m)),
        0.0,
    ).astype(np.float32)
    nearest_channels = distance_channels.argmin(axis=1)
    rows = np.arange(points.shape[0])
    nearest_distances = distance_channels[rows, nearest_channels]
    binary = nearest_distances <= binary_threshold_m
    labels = np.where(binary, nearest_channels + 1, 0).astype(np.int64)
    scores = score_channels[rows, nearest_channels].astype(np.float32)
    return {
        "score_channels": score_channels,
        "scores": scores,
        "binary": binary.astype(np.float32),
        "labels": labels,
    }
