from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import GrabContactMapDataset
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
        seed: int = 0,
    ) -> None:
        self.dataset = GrabContactMapDataset(grab_root)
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
        self.seed = seed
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
        rng = np.random.default_rng(self.seed + index * 1_000_003)

        object_indices = _sample_indices(sample.obj_points.shape[0], self.object_point_count, rng)
        region_points, region_normals, region_weights, region_mask = self._sample_regions(
            sample.obj_points,
            sample.obj_normals,
            sample.target_heatmap,
            entry.regions,
            rng,
        )
        query_indices = self._sample_query_indices(sample.target_heatmap, rng)

        return {
            "sample_index": torch.tensor(entry.sample_index, dtype=torch.long),
            "region_count": torch.tensor(len(entry.regions), dtype=torch.long),
            "object_id": sample.object_id,
            "sample_id": sample.sample_id,
            "object_points": torch.from_numpy(sample.obj_points[object_indices]),
            "object_normals": torch.from_numpy(sample.obj_normals[object_indices]),
            "region_points": torch.from_numpy(region_points),
            "region_normals": torch.from_numpy(region_normals),
            "region_weights": torch.from_numpy(region_weights),
            "region_mask": torch.from_numpy(region_mask),
            "query_points": torch.from_numpy(sample.obj_points[query_indices]),
            "query_normals": torch.from_numpy(sample.obj_normals[query_indices]),
            "query_indices": torch.from_numpy(query_indices.astype(np.int64, copy=False)),
            "query_targets": torch.from_numpy(
                sample.target_heatmap[query_indices].astype(np.float32, copy=False)
            ),
            "region_vertex_indices": torch.from_numpy(
                np.concatenate([region.vertex_indices for region in entry.regions]).astype(
                    np.int64,
                    copy=False,
                )
            ),
            "region_metadata": [_region_metadata(region) for region in entry.regions],
        }

    def _build_entries(
        self,
        *,
        topk_ratio: float,
        threshold: float | None,
        min_region_vertices: int,
    ) -> list[GrabRegionSetEntry]:
        entries: list[GrabRegionSetEntry] = []
        for sample_index in self.sample_indices:
            sample = self.dataset[sample_index]
            result = extract_high_contact_regions(
                sample.obj_points,
                sample.obj_faces,
                sample.target_heatmap,
                topk_ratio=topk_ratio,
                threshold=threshold,
                min_region_vertices=min_region_vertices,
            )
            if result.regions:
                entries.append(
                    GrabRegionSetEntry(
                        sample_index=sample_index,
                        regions=result.regions[: self.max_regions_per_sample],
                    )
                )
        return entries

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
