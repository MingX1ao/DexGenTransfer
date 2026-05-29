from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .datasets import (
    CanonicalSurfaceContactSample,
    DexGraspNetContactDistanceDataset,
    GrabContactMapDataset,
    make_contact_dataset,
)
from ..analysis.region_extraction import ContactRegion, extract_high_contact_regions


@dataclass(frozen=True)
class GrabRegionSetEntry:
    sample_index: int
    regions: tuple[ContactRegion, ...]


class GrabContactRegionSetDataset(Dataset[dict[str, Any]]):
    """Returns one region-set conditioned dense-affordance sample per contact map."""

    def __init__(
        self,
        grab_root: str,
        *,
        sample_indices: list[int] | None = None,
        topk_ratio: float = 0.05,
        threshold: float | None = None,
        min_region_vertices: int = 8,
        max_regions_per_sample: int = 8,
        object_point_count: int = 2048,
        region_point_count: int = 256,
        query_point_count: int = 2048,
        positive_query_ratio: float = 0.5,
        region_cache_dir: str | Path | None = None,
        seed: int = 0,
    ) -> None:
        self.dataset = make_contact_dataset(grab_root)
        self.lazy_regions = isinstance(self.dataset, DexGraspNetContactDistanceDataset)
        self.sample_indices = (
            list(range(len(self.dataset))) if sample_indices is None else sample_indices
        )
        if not self.sample_indices:
            raise ValueError("sample_indices must not be empty")
        if max_regions_per_sample <= 0:
            raise ValueError("max_regions_per_sample must be positive")
        if object_point_count <= 0:
            raise ValueError("object_point_count must be positive")
        if region_point_count <= 0:
            raise ValueError("region_point_count must be positive")
        if query_point_count <= 0:
            raise ValueError("query_point_count must be positive")
        if not 0.0 <= positive_query_ratio <= 1.0:
            raise ValueError("positive_query_ratio must be in [0, 1]")

        self.max_regions_per_sample = max_regions_per_sample
        self.object_point_count = object_point_count
        self.region_point_count = region_point_count
        self.query_point_count = query_point_count
        self.positive_query_ratio = positive_query_ratio
        self.region_cache_dir = Path(region_cache_dir) if region_cache_dir is not None else None
        if self.region_cache_dir is not None:
            self.region_cache_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.topk_ratio = topk_ratio
        self.threshold = threshold
        self.min_region_vertices = min_region_vertices
        if self.lazy_regions:
            self.entries = [
                GrabRegionSetEntry(sample_index=sample_index, regions=())
                for sample_index in self.sample_indices
            ]
        else:
            self.entries = self._build_entries(
                topk_ratio=topk_ratio,
                threshold=threshold,
                min_region_vertices=min_region_vertices,
            )
            if not self.entries:
                raise RuntimeError("No high-contact region sets extracted from the requested samples")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        sample = self.dataset[entry.sample_index]
        regions = (
            self._load_or_extract_regions(
                entry.sample_index,
                topk_ratio=self.topk_ratio,
                threshold=self.threshold,
                min_region_vertices=self.min_region_vertices,
            )[: self.max_regions_per_sample]
            if self.lazy_regions
            else entry.regions
        )
        if not regions:
            raise RuntimeError(f"No high-contact regions for sample index {entry.sample_index}")
        rng = np.random.default_rng(self.seed + index * 1_000_003)
        center, scale = _normalization_params(sample.obj_points)
        normalized_points = _normalize_points(sample.obj_points, center, scale)

        object_indices = _sample_indices(sample.obj_points.shape[0], self.object_point_count, rng)
        region_points, region_normals, region_weights, region_mask = self._sample_regions(
            normalized_points,
            sample.obj_normals,
            sample.target_heatmap,
            regions,
            rng,
        )
        query_indices = self._sample_query_indices(sample.target_heatmap, rng)

        return {
            "sample_index": torch.tensor(entry.sample_index, dtype=torch.long),
            "region_count": torch.tensor(len(regions), dtype=torch.long),
            "object_id": sample.object_id,
            "sample_id": sample.sample_id,
            "normalization_center": torch.from_numpy(center),
            "normalization_scale": torch.tensor(scale, dtype=torch.float32),
            "object_points": torch.from_numpy(normalized_points[object_indices]),
            "object_normals": torch.from_numpy(sample.obj_normals[object_indices]),
            "region_points": torch.from_numpy(region_points),
            "region_normals": torch.from_numpy(region_normals),
            "region_weights": torch.from_numpy(region_weights),
            "region_mask": torch.from_numpy(region_mask),
            "query_points": torch.from_numpy(normalized_points[query_indices]),
            "query_normals": torch.from_numpy(sample.obj_normals[query_indices]),
            "query_indices": torch.from_numpy(query_indices.astype(np.int64, copy=False)),
            "query_targets": torch.from_numpy(
                sample.target_heatmap[query_indices].astype(np.float32, copy=False)
            ),
            "region_vertex_indices": torch.from_numpy(
                np.concatenate([region.vertex_indices for region in regions]).astype(
                    np.int64,
                    copy=False,
                )
            ),
            "region_metadata": [_region_metadata(region) for region in regions],
        }

    def _build_entries(
        self,
        *,
        topk_ratio: float,
        threshold: float | None,
        min_region_vertices: int,
    ) -> list[GrabRegionSetEntry]:
        entries: list[GrabRegionSetEntry] = []
        iterator = tqdm(
            self.sample_indices,
            desc="build region sets",
            leave=False,
            dynamic_ncols=True,
        )
        for sample_index in iterator:
            regions = self._load_or_extract_regions(
                sample_index,
                topk_ratio=topk_ratio,
                threshold=threshold,
                min_region_vertices=min_region_vertices,
            )
            if regions:
                entries.append(
                    GrabRegionSetEntry(
                        sample_index=sample_index,
                        regions=regions[: self.max_regions_per_sample],
                    )
                )
        return entries

    def _load_or_extract_regions(
        self,
        sample_index: int,
        *,
        topk_ratio: float,
        threshold: float | None,
        min_region_vertices: int,
    ) -> tuple[ContactRegion, ...]:
        cache_path = self._region_cache_path(
            sample_index,
            topk_ratio=topk_ratio,
            threshold=threshold,
            min_region_vertices=min_region_vertices,
        )
        if cache_path is not None and cache_path.is_file():
            return _load_cached_regions(cache_path)

        sample = self.dataset[sample_index]
        regions = _extract_regions(
            sample,
            topk_ratio=topk_ratio,
            threshold=threshold,
            min_region_vertices=min_region_vertices,
        )
        if cache_path is not None:
            _save_cached_regions(cache_path, regions)
        return regions

    def _region_cache_path(
        self,
        sample_index: int,
        *,
        topk_ratio: float,
        threshold: float | None,
        min_region_vertices: int,
    ) -> Path | None:
        if self.region_cache_dir is None or self.lazy_regions:
            return None
        payload = {
            "sample_key": _sample_key(self.dataset, sample_index),
            "topk_ratio": float(topk_ratio),
            "threshold": None if threshold is None else float(threshold),
            "min_region_vertices": int(min_region_vertices),
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.region_cache_dir / f"{digest}.npz"

    def _sample_regions(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        target_heatmap: np.ndarray,
        regions: tuple[ContactRegion, ...],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        region_points = np.zeros(
            (self.max_regions_per_sample, self.region_point_count, 3),
            dtype=np.float32,
        )
        region_normals = np.zeros_like(region_points)
        region_weights = np.zeros(
            (self.max_regions_per_sample, self.region_point_count),
            dtype=np.float32,
        )
        region_mask = np.zeros((self.max_regions_per_sample,), dtype=bool)
        for region_index, region in enumerate(regions):
            local_indices = _sample_indices(
                region.vertex_count,
                self.region_point_count,
                rng,
                weights=target_heatmap[region.vertex_indices],
            )
            vertex_indices = region.vertex_indices[local_indices]
            region_points[region_index] = points[vertex_indices]
            region_normals[region_index] = normals[vertex_indices]
            region_weights[region_index] = target_heatmap[vertex_indices].astype(
                np.float32,
                copy=False,
            )
            region_mask[region_index] = True
        return region_points, region_normals, region_weights, region_mask

    def _sample_query_indices(
        self,
        target_heatmap: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        positive_indices = np.flatnonzero(target_heatmap > 0.0)
        num_positive = int(round(self.query_point_count * self.positive_query_ratio))
        num_positive = min(num_positive, self.query_point_count)
        if positive_indices.size == 0:
            raise RuntimeError("Cannot sample positive queries from a sample with no contacts")
        num_uniform = self.query_point_count - num_positive
        positive_queries = rng.choice(positive_indices, size=num_positive, replace=True)
        uniform_queries = rng.integers(0, target_heatmap.shape[0], size=num_uniform)
        query_indices = np.concatenate([positive_queries, uniform_queries]).astype(np.int64)
        rng.shuffle(query_indices)
        return query_indices


def collate_grab_contact_region_set_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("batch must not be empty")
    collated: dict[str, Any] = {
        "sample_index": torch.stack([item["sample_index"] for item in batch], dim=0),
        "region_count": torch.stack([item["region_count"] for item in batch], dim=0),
        "object_id": [item["object_id"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "normalization_center": torch.stack(
            [item["normalization_center"] for item in batch],
            dim=0,
        ),
        "normalization_scale": torch.stack(
            [item["normalization_scale"] for item in batch],
            dim=0,
        ),
        "object_points": torch.stack([item["object_points"] for item in batch], dim=0),
        "object_normals": torch.stack([item["object_normals"] for item in batch], dim=0),
        "region_points": torch.stack([item["region_points"] for item in batch], dim=0),
        "region_normals": torch.stack([item["region_normals"] for item in batch], dim=0),
        "region_weights": torch.stack([item["region_weights"] for item in batch], dim=0),
        "region_mask": torch.stack([item["region_mask"] for item in batch], dim=0),
        "query_points": torch.stack([item["query_points"] for item in batch], dim=0),
        "query_normals": torch.stack([item["query_normals"] for item in batch], dim=0),
        "query_indices": torch.stack([item["query_indices"] for item in batch], dim=0),
        "query_targets": torch.stack([item["query_targets"] for item in batch], dim=0),
        "region_vertex_indices": [item["region_vertex_indices"] for item in batch],
        "region_metadata": [item["region_metadata"] for item in batch],
    }
    return collated


def _region_metadata(region: ContactRegion) -> dict[str, Any]:
    return {
        "vertex_count": region.vertex_count,
        "heatmap_mass": region.heatmap_mass,
        "heatmap_mean": region.heatmap_mean,
        "heatmap_peak": region.heatmap_peak,
        "centroid": region.centroid.tolist(),
        "radius": region.radius,
    }


def _extract_regions(
    sample: CanonicalSurfaceContactSample,
    *,
    topk_ratio: float,
    threshold: float | None,
    min_region_vertices: int,
) -> tuple[ContactRegion, ...]:
    if sample.obj_faces.size > 0:
        return extract_high_contact_regions(
            sample.obj_points,
            sample.obj_faces,
            sample.target_heatmap,
            topk_ratio=topk_ratio,
            threshold=threshold,
            min_region_vertices=min_region_vertices,
        ).regions
    return _extract_point_cloud_regions(
        sample.obj_points,
        sample.target_heatmap,
        topk_ratio=topk_ratio,
        threshold=threshold,
        min_region_vertices=min_region_vertices,
    )


def _extract_point_cloud_regions(
    points: np.ndarray,
    target_heatmap: np.ndarray,
    *,
    topk_ratio: float,
    threshold: float | None,
    min_region_vertices: int,
) -> tuple[ContactRegion, ...]:
    selected = _select_positive_vertices(
        target_heatmap,
        topk_ratio=topk_ratio,
        threshold=threshold,
        min_count=min_region_vertices,
    )
    if selected.size == 0:
        return ()
    components = _knn_components(points, selected, k=8)
    regions = [
        _make_point_region(points, target_heatmap, component)
        for component in components
        if component.shape[0] >= min_region_vertices
    ]
    regions.sort(key=lambda region: region.heatmap_mass, reverse=True)
    return tuple(regions)


def _select_positive_vertices(
    target_heatmap: np.ndarray,
    *,
    topk_ratio: float,
    threshold: float | None,
    min_count: int = 1,
) -> np.ndarray:
    positive = np.flatnonzero(target_heatmap > 0.0)
    if positive.size == 0:
        return np.empty((0,), dtype=np.int64)
    if threshold is not None:
        return np.flatnonzero((target_heatmap > 0.0) & (target_heatmap >= threshold)).astype(
            np.int64,
            copy=False,
        )
    if topk_ratio <= 0.0 or topk_ratio > 1.0:
        raise ValueError("topk_ratio must be in (0, 1]")
    k = max(min_count, int(round(target_heatmap.shape[0] * topk_ratio)))
    k = min(k, positive.size)
    chosen = np.argpartition(-target_heatmap[positive], kth=k - 1)[:k]
    return np.sort(positive[chosen].astype(np.int64, copy=False))


def _knn_components(points: np.ndarray, selected: np.ndarray, *, k: int) -> list[np.ndarray]:
    selected = np.asarray(selected, dtype=np.int64)
    if selected.size == 0:
        return []
    selected_set = set(selected.tolist())
    selected_points = points[selected]
    distances = np.linalg.norm(
        selected_points[:, None, :] - selected_points[None, :, :],
        axis=-1,
    )
    neighbor_count = min(k + 1, selected.size)
    neighbors = np.argpartition(distances, kth=neighbor_count - 1, axis=1)[:, :neighbor_count]
    adjacency: dict[int, list[int]] = {int(vertex): [] for vertex in selected}
    for row, local_neighbors in enumerate(neighbors):
        source = int(selected[row])
        for local_neighbor in local_neighbors:
            target = int(selected[int(local_neighbor)])
            if target != source and target in selected_set:
                adjacency[source].append(target)
                adjacency[target].append(source)

    components: list[np.ndarray] = []
    visited: set[int] = set()
    for vertex in selected:
        start = int(vertex)
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _make_point_region(
    points: np.ndarray,
    target_heatmap: np.ndarray,
    vertex_indices: np.ndarray,
) -> ContactRegion:
    vertex_indices = np.sort(vertex_indices.astype(np.int64, copy=False))
    values = target_heatmap[vertex_indices]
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


def _normalization_params(points: np.ndarray) -> tuple[np.ndarray, float]:
    bbox_min = np.min(points, axis=0)
    bbox_max = np.max(points, axis=0)
    center = ((bbox_min + bbox_max) * 0.5).astype(np.float32, copy=False)
    scale = float(np.max(bbox_max - bbox_min))
    if scale <= 0.0:
        raise ValueError("Cannot normalize a degenerate point cloud")
    return center, scale


def _normalize_points(points: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return ((points - center[None, :]) / scale).astype(np.float32, copy=False)


def _sample_key(
    dataset: GrabContactMapDataset | DexGraspNetContactDistanceDataset,
    sample_index: int,
) -> str:
    return str(dataset.sample_dir(sample_index).resolve())


def _save_cached_regions(path: Path, regions: tuple[ContactRegion, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"region_count": np.asarray(len(regions), dtype=np.int64)}
    for region_index, region in enumerate(regions):
        payload[f"vertex_indices_{region_index}"] = region.vertex_indices.astype(
            np.int64,
            copy=False,
        )
        payload[f"heatmap_mass_{region_index}"] = np.asarray(region.heatmap_mass, dtype=np.float32)
        payload[f"heatmap_mean_{region_index}"] = np.asarray(region.heatmap_mean, dtype=np.float32)
        payload[f"heatmap_peak_{region_index}"] = np.asarray(region.heatmap_peak, dtype=np.float32)
        payload[f"centroid_{region_index}"] = region.centroid.astype(np.float32, copy=False)
        payload[f"radius_{region_index}"] = np.asarray(region.radius, dtype=np.float32)
    np.savez_compressed(path, **payload)


def _load_cached_regions(path: Path) -> tuple[ContactRegion, ...]:
    with np.load(path, allow_pickle=False) as data:
        region_count = int(np.asarray(data["region_count"]).reshape(()))
        regions = []
        for region_index in range(region_count):
            regions.append(
                ContactRegion(
                    vertex_indices=np.asarray(
                        data[f"vertex_indices_{region_index}"],
                        dtype=np.int64,
                    ),
                    heatmap_mass=float(np.asarray(data[f"heatmap_mass_{region_index}"]).reshape(())),
                    heatmap_mean=float(np.asarray(data[f"heatmap_mean_{region_index}"]).reshape(())),
                    heatmap_peak=float(np.asarray(data[f"heatmap_peak_{region_index}"]).reshape(())),
                    centroid=np.asarray(data[f"centroid_{region_index}"], dtype=np.float32),
                    radius=float(np.asarray(data[f"radius_{region_index}"]).reshape(())),
                )
            )
    return tuple(regions)


def _sample_indices(
    population_size: int,
    sample_count: int,
    rng: np.random.Generator,
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    replace = sample_count > population_size
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weights.shape[0] != population_size:
            raise ValueError("weights length must match population_size")
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            raise ValueError("weights must contain at least one positive value")
        weights = weights / weight_sum
    return rng.choice(population_size, size=sample_count, replace=replace, p=weights).astype(
        np.int64,
        copy=False,
    )
