from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import make_contact_dataset


CONTACT_CVAE_TARGET_MODES = ("soft-frequency", "binary-positive", "binary-topk")


class ContactCVAEDataset(Dataset[dict[str, Any]]):
    """Samples fixed-size object point clouds with aligned contact-map values."""

    def __init__(
        self,
        contact_root: str,
        *,
        sample_indices: list[int] | None = None,
        point_count: int = 2048,
        positive_point_ratio: float = 0.0,
        target_mode: str = "soft-frequency",
        target_topk_ratio: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.dataset = make_contact_dataset(contact_root)
        self.sample_indices = (
            list(range(len(self.dataset))) if sample_indices is None else sample_indices
        )
        if not self.sample_indices:
            raise ValueError("sample_indices must not be empty")
        if point_count <= 0:
            raise ValueError("point_count must be positive")
        if not 0.0 <= positive_point_ratio <= 1.0:
            raise ValueError("positive_point_ratio must be in [0, 1]")
        if target_mode not in CONTACT_CVAE_TARGET_MODES:
            raise ValueError(f"target_mode must be one of {CONTACT_CVAE_TARGET_MODES}")
        if target_topk_ratio <= 0.0 or target_topk_ratio > 1.0:
            raise ValueError("target_topk_ratio must be in (0, 1]")
        self.point_count = point_count
        self.positive_point_ratio = positive_point_ratio
        self.target_mode = target_mode
        self.target_topk_ratio = target_topk_ratio
        self.seed = seed

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_index = self.sample_indices[index]
        sample = self.dataset[sample_index]
        rng = np.random.default_rng(self.seed + sample_index * 1_000_003)
        center, scale = _normalization_params(sample.obj_points)
        normalized_points = _normalize_points(sample.obj_points, center, scale)
        contact_target = _make_contact_target(
            sample.target_heatmap,
            mode=self.target_mode,
            topk_ratio=self.target_topk_ratio,
        )
        point_indices = _sample_contact_point_indices(
            contact_target,
            sample_count=self.point_count,
            positive_ratio=self.positive_point_ratio,
            rng=rng,
        )
        return {
            "sample_index": torch.tensor(sample_index, dtype=torch.long),
            "object_id": sample.object_id,
            "sample_id": sample.sample_id,
            "normalization_center": torch.from_numpy(center),
            "normalization_scale": torch.tensor(scale, dtype=torch.float32),
            "object_points": torch.from_numpy(normalized_points[point_indices]),
            "contact_map": torch.from_numpy(
                contact_target[point_indices].astype(np.float32, copy=False)
            ),
            "raw_contact_map": torch.from_numpy(
                sample.target_heatmap[point_indices].astype(np.float32, copy=False)
            ),
            "point_indices": torch.from_numpy(point_indices.astype(np.int64, copy=False)),
        }


def collate_contact_cvae_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("batch must not be empty")
    return {
        "sample_index": torch.stack([item["sample_index"] for item in batch], dim=0),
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
        "contact_map": torch.stack([item["contact_map"] for item in batch], dim=0),
        "raw_contact_map": torch.stack([item["raw_contact_map"] for item in batch], dim=0),
        "point_indices": torch.stack([item["point_indices"] for item in batch], dim=0),
    }


def _sample_contact_point_indices(
    target_heatmap: np.ndarray,
    *,
    sample_count: int,
    positive_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    positive_indices = np.flatnonzero(target_heatmap > 0.0)
    num_positive = int(round(sample_count * positive_ratio))
    num_positive = min(num_positive, sample_count)
    if positive_indices.size == 0:
        num_positive = 0
    num_uniform = sample_count - num_positive
    positive_queries = (
        rng.choice(positive_indices, size=num_positive, replace=True)
        if num_positive > 0
        else np.empty((0,), dtype=np.int64)
    )
    uniform_queries = rng.integers(0, target_heatmap.shape[0], size=num_uniform)
    indices = np.concatenate([positive_queries, uniform_queries]).astype(np.int64)
    rng.shuffle(indices)
    return indices


def _make_contact_target(
    target_heatmap: np.ndarray,
    *,
    mode: str,
    topk_ratio: float,
) -> np.ndarray:
    target_heatmap = target_heatmap.astype(np.float32, copy=False)
    if mode == "soft-frequency":
        return target_heatmap
    if mode == "binary-positive":
        return (target_heatmap > 0.0).astype(np.float32)
    if mode == "binary-topk":
        return _binary_topk_target(target_heatmap, topk_ratio=topk_ratio)
    raise ValueError(f"Unsupported target mode: {mode}")


def _binary_topk_target(target_heatmap: np.ndarray, *, topk_ratio: float) -> np.ndarray:
    positive_indices = np.flatnonzero(target_heatmap > 0.0)
    binary = np.zeros_like(target_heatmap, dtype=np.float32)
    if positive_indices.size == 0:
        return binary
    k = max(1, int(round(target_heatmap.shape[0] * topk_ratio)))
    k = min(k, positive_indices.size)
    chosen = np.argpartition(-target_heatmap[positive_indices], kth=k - 1)[:k]
    binary[positive_indices[chosen]] = 1.0
    return binary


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
