from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from ..common.validation import validate_finite_scalar, validate_numpy_array


@dataclass(frozen=True)
class ContactRegion:
    vertex_indices: np.ndarray
    heatmap_mass: float
    heatmap_mean: float
    heatmap_peak: float
    centroid: np.ndarray
    radius: float

    @property
    def vertex_count(self) -> int:
        return int(self.vertex_indices.shape[0])


@dataclass(frozen=True)
class RegionExtractionResult:
    selected_vertex_count: int
    region_count: int
    dropped_region_count: int
    dropped_vertex_count: int
    regions: tuple[ContactRegion, ...]


def extract_high_contact_regions(
    points: np.ndarray,
    faces: np.ndarray,
    contact_frequency: np.ndarray,
    *,
    topk_ratio: float = 0.05,
    threshold: float | None = None,
    min_region_vertices: int = 8,
) -> RegionExtractionResult:
    """Extract mesh-connected high-contact regions from one surface heatmap."""

    _validate_inputs(points, faces, contact_frequency)
    if min_region_vertices <= 0:
        raise ValueError("min_region_vertices must be positive")

    selected = select_high_contact_vertices(
        contact_frequency,
        topk_ratio=topk_ratio,
        threshold=threshold,
    )
    if selected.size == 0:
        return RegionExtractionResult(
            selected_vertex_count=0,
            region_count=0,
            dropped_region_count=0,
            dropped_vertex_count=0,
            regions=(),
        )

    components = _connected_components_from_faces(
        faces,
        selected,
        num_vertices=points.shape[0],
        min_region_vertices=1,
    )
    regions: list[ContactRegion] = []
    dropped_region_count = 0
    dropped_vertex_count = 0
    for component in components:
        component = np.asarray(component, dtype=np.int64)
        if component.shape[0] < min_region_vertices:
            dropped_region_count += 1
            dropped_vertex_count += int(component.shape[0])
            continue
        regions.append(_make_region(points, contact_frequency, component))

    regions.sort(key=lambda region: region.heatmap_mass, reverse=True)
    return RegionExtractionResult(
        selected_vertex_count=int(selected.size),
        region_count=len(regions),
        dropped_region_count=dropped_region_count,
        dropped_vertex_count=dropped_vertex_count,
        regions=tuple(regions),
    )


def select_high_contact_vertices(
    contact_frequency: np.ndarray,
    *,
    topk_ratio: float = 0.05,
    threshold: float | None = None,
) -> np.ndarray:
    validate_numpy_array("contact_frequency", contact_frequency, dtype=np.float32, ndim=1)
    if threshold is not None:
        validate_finite_scalar("threshold", float(threshold))
    validate_finite_scalar("topk_ratio", float(topk_ratio), positive=True)
    if topk_ratio > 1.0:
        raise ValueError(f"topk_ratio must be in (0, 1], got {topk_ratio}")

    positive = np.flatnonzero(contact_frequency > 0.0)
    if positive.size == 0:
        return np.empty((0,), dtype=np.int64)

    if threshold is not None:
        return np.flatnonzero(
            (contact_frequency > 0.0) & (contact_frequency >= threshold)
        ).astype(np.int64, copy=False)

    k = max(1, int(round(contact_frequency.shape[0] * topk_ratio)))
    k = min(k, positive.size)
    positive_values = contact_frequency[positive]
    chosen = np.argpartition(-positive_values, kth=k - 1)[:k]
    return np.sort(positive[chosen].astype(np.int64, copy=False))


def _validate_inputs(
    points: np.ndarray,
    faces: np.ndarray,
    contact_frequency: np.ndarray,
) -> None:
    validate_numpy_array("points", points, dtype=np.float32, ndim=2)
    validate_numpy_array("faces", faces, dtype=np.int64, ndim=2)
    validate_numpy_array("contact_frequency", contact_frequency, dtype=np.float32, ndim=1)
    if points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if faces.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {faces.shape}")
    if points.shape[0] != contact_frequency.shape[0]:
        raise ValueError(
            "points and contact_frequency must have matching vertex count, "
            f"got {points.shape[0]} and {contact_frequency.shape[0]}"
        )
    if faces.size == 0:
        raise ValueError("faces must not be empty for mesh-connected region extraction")
    if int(faces.min()) < 0 or int(faces.max()) >= points.shape[0]:
        raise ValueError("faces contain vertex indices outside the point array")


def _connected_components_from_faces(
    faces: np.ndarray,
    selected_vertices: np.ndarray,
    *,
    num_vertices: int,
    min_region_vertices: int,
) -> list[np.ndarray]:
    selected_mask = np.zeros(num_vertices, dtype=bool)
    selected_mask[selected_vertices] = True
    edges = trimesh.geometry.faces_to_edges(faces)
    edge_mask = selected_mask[edges[:, 0]] & selected_mask[edges[:, 1]]
    selected_edges = edges[edge_mask]
    components = trimesh.graph.connected_components(
        selected_edges,
        min_len=min_region_vertices,
        nodes=selected_vertices,
    )
    return [np.asarray(component, dtype=np.int64) for component in components]


def _make_region(
    points: np.ndarray,
    contact_frequency: np.ndarray,
    vertex_indices: np.ndarray,
) -> ContactRegion:
    vertex_indices = np.sort(vertex_indices.astype(np.int64, copy=False))
    values = contact_frequency[vertex_indices]
    region_points = points[vertex_indices]
    heatmap_mass = float(np.sum(values))
    weights = values / heatmap_mass if heatmap_mass > 0.0 else None
    centroid = (
        np.sum(region_points * weights[:, None], axis=0)
        if weights is not None
        else np.mean(region_points, axis=0)
    ).astype(np.float32, copy=False)
    radius = float(np.max(np.linalg.norm(region_points - centroid[None, :], axis=1)))
    return ContactRegion(
        vertex_indices=vertex_indices,
        heatmap_mass=heatmap_mass,
        heatmap_mean=float(np.mean(values)),
        heatmap_peak=float(np.max(values)),
        centroid=centroid,
        radius=radius,
    )
