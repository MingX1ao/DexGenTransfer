from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import GrabContactMapDataset


class GrabQueryDataset(Dataset[dict[str, Any]]):
    """Samples query vertices and targets without constructing CPU patches."""

    def __init__(
        self,
        grab_root: str,
        *,
        sample_indices: list[int],
        queries_per_sample: int,
        positive_ratio: float,
        seed: int,
    ) -> None:
        self.dataset = GrabContactMapDataset(grab_root)
        self.sample_indices = sample_indices
        if not self.sample_indices:
            raise ValueError("sample_indices must not be empty")
        if queries_per_sample <= 0:
            raise ValueError("queries_per_sample must be positive")
        if not 0.0 <= positive_ratio <= 1.0:
            raise ValueError("positive_ratio must be in [0, 1]")
        self.queries_per_sample = queries_per_sample
        self.positive_ratio = positive_ratio
        self.seed = seed

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_index = self.sample_indices[index]
        target_heatmap = self._load_target_heatmap(sample_index)
        rng = np.random.default_rng(self.seed + sample_index * 1_000_003)
        query_indices = self._sample_query_indices(target_heatmap, rng)
        targets = target_heatmap[query_indices]
        return {
            "sample_index": torch.tensor(sample_index, dtype=torch.long),
            "query_index": torch.from_numpy(query_indices.astype(np.int64, copy=False)),
            "target": torch.from_numpy(targets.astype(np.float32, copy=False)),
        }

    @lru_cache(maxsize=64)
    def _load_target_heatmap(self, sample_index: int) -> np.ndarray:
        stats_path = self.dataset.sample_dir(sample_index) / "contact_stats.npz"
        with np.load(stats_path, allow_pickle=True) as stats:
            return np.asarray(stats["contact_frequency"], dtype=np.float32)

    def _sample_query_indices(
        self,
        target_heatmap: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        positive_indices = np.flatnonzero(target_heatmap > 0.0)
        num_positive = int(round(self.queries_per_sample * self.positive_ratio))
        num_positive = min(num_positive, self.queries_per_sample)
        if positive_indices.size == 0:
            num_positive = 0
        num_uniform = self.queries_per_sample - num_positive
        positive_queries = (
            rng.choice(positive_indices, size=num_positive, replace=True)
            if num_positive > 0
            else np.empty((0,), dtype=np.int64)
        )
        uniform_queries = rng.integers(0, target_heatmap.shape[0], size=num_uniform)
        query_indices = np.concatenate([positive_queries, uniform_queries]).astype(np.int64)
        rng.shuffle(query_indices)
        return query_indices
