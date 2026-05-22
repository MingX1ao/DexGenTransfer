from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import GrabContactMapDataset
from ..analysis.region_extraction import ContactRegion, extract_high_contact_regions


@dataclass(frozen=True)
class GrabRegionIndex:
    sample_index: int
    region_index: int
    region: ContactRegion


class GrabContactRegionDataset(Dataset[dict[str, Any]]):
    """Returns region-supervised dense-affordance samples from GRAB heatmaps."""

    def __init__(
        self,
        grab_root: str,
        *,
        sample_indices: list[int] | None = None,
        topk_ratio: float = 0.05,
        threshold: float | None = None,
        min_region_vertices: int = 8,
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
        if object_point_count <= 0:
            raise ValueError("object_point_count must be positive")
        if region_point_count <= 0:
            raise ValueError("region_point_count must be positive")
        if query_point_count <= 0:
            raise ValueError("query_point_count must be positive")
        if not 0.0 <= positive_query_ratio <= 1.0:
            raise ValueError("positive_query_ratio must be in [0, 1]")

        self.object_point_count = object_point_count
        self.region_point_count = region_point_count
        self.query_point_count = query_point_count
        self.positive_query_ratio = positive_query_ratio
        self.seed = seed
        self.region_index = self._build_region_index(
            topk_ratio=topk_ratio,
            threshold=threshold,
            min_region_vertices=min_region_vertices,
        )
        if not self.region_index:
            raise RuntimeError("No high-contact regions extracted from the requested samples")

    def __len__(self) -> int:
        return len(self.region_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.region_index[index]
        sample = self.dataset[entry.sample_index]
        rng = np.random.default_rng(self.seed + index * 1_000_003)

        object_indices = _sample_indices(sample.obj_points.shape[0], self.object_point_count, rng)
        region_local_indices = _sample_indices(
            entry.region.vertex_count,
            self.region_point_count,
            rng,
            weights=sample.target_heatmap[entry.region.vertex_indices],
        )
        region_indices = entry.region.vertex_indices[region_local_indices]
        query_indices = self._sample_query_indices(sample.target_heatmap, rng)

        return {
            "sample_index": torch.tensor(entry.sample_index, dtype=torch.long),
            "region_index": torch.tensor(entry.region_index, dtype=torch.long),
            "object_id": sample.object_id,
            "sample_id": sample.sample_id,
            "object_points": torch.from_numpy(sample.obj_points[object_indices]),
            "object_normals": torch.from_numpy(sample.obj_normals[object_indices]),
            "region_points": torch.from_numpy(sample.obj_points[region_indices]),
            "region_normals": torch.from_numpy(sample.obj_normals[region_indices]),
            "region_weights": torch.from_numpy(
                sample.target_heatmap[region_indices].astype(np.float32, copy=False)
            ),
            "query_points": torch.from_numpy(sample.obj_points[query_indices]),
            "query_normals": torch.from_numpy(sample.obj_normals[query_indices]),
            "query_indices": torch.from_numpy(query_indices.astype(np.int64, copy=False)),
            "query_targets": torch.from_numpy(
                sample.target_heatmap[query_indices].astype(np.float32, copy=False)
            ),
            "region_vertex_indices": torch.from_numpy(
                entry.region.vertex_indices.astype(np.int64, copy=False)
            ),
            "region_metadata": {
                "vertex_count": entry.region.vertex_count,
                "heatmap_mass": entry.region.heatmap_mass,
                "heatmap_mean": entry.region.heatmap_mean,
                "heatmap_peak": entry.region.heatmap_peak,
                "centroid": entry.region.centroid.tolist(),
                "radius": entry.region.radius,
            },
        }

    def _build_region_index(
        self,
        *,
        topk_ratio: float,
        threshold: float | None,
        min_region_vertices: int,
    ) -> list[GrabRegionIndex]:
        region_index: list[GrabRegionIndex] = []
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
            for region_index_in_sample, region in enumerate(result.regions):
                region_index.append(
                    GrabRegionIndex(
                        sample_index=sample_index,
                        region_index=region_index_in_sample,
                        region=region,
                    )
                )
        return region_index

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


def collate_grab_contact_region_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("batch must not be empty")
    collated: dict[str, Any] = {
        "sample_index": torch.stack([item["sample_index"] for item in batch], dim=0),
        "region_index": torch.stack([item["region_index"] for item in batch], dim=0),
        "object_id": [item["object_id"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "object_points": torch.stack([item["object_points"] for item in batch], dim=0),
        "object_normals": torch.stack([item["object_normals"] for item in batch], dim=0),
        "region_points": torch.stack([item["region_points"] for item in batch], dim=0),
        "region_normals": torch.stack([item["region_normals"] for item in batch], dim=0),
        "region_weights": torch.stack([item["region_weights"] for item in batch], dim=0),
        "query_points": torch.stack([item["query_points"] for item in batch], dim=0),
        "query_normals": torch.stack([item["query_normals"] for item in batch], dim=0),
        "query_indices": torch.stack([item["query_indices"] for item in batch], dim=0),
        "query_targets": torch.stack([item["query_targets"] for item in batch], dim=0),
        "region_vertex_indices": [item["region_vertex_indices"] for item in batch],
        "region_metadata": [item["region_metadata"] for item in batch],
    }
    return collated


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
