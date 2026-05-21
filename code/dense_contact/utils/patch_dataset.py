from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import CanonicalSurfaceContactSample, GrabContactMapDataset
from .patch_sampling import sample_local_patch


class GrabPatchDataset(Dataset[dict[str, Any]]):
    """Samples local surface patches from GRAB contact maps."""

    def __init__(
        self,
        grab_root: str,
        *,
        sample_indices: list[int] | None = None,
        queries_per_sample: int = 128,
        patch_size: int = 64,
        positive_ratio: float = 0.5,
        jitter_scale: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.dataset = GrabContactMapDataset(grab_root)
        self.sample_indices = sample_indices or list(range(len(self.dataset)))
        if not self.sample_indices:
            raise ValueError("sample_indices must not be empty")
        if queries_per_sample <= 0:
            raise ValueError("queries_per_sample must be positive")
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if not 0.0 <= positive_ratio <= 1.0:
            raise ValueError("positive_ratio must be in [0, 1]")
        if jitter_scale < 0.0:
            raise ValueError("jitter_scale must be non-negative")

        self.queries_per_sample = queries_per_sample
        self.patch_size = patch_size
        self.positive_ratio = positive_ratio
        self.jitter_scale = jitter_scale
        self.seed = seed

    def __len__(self) -> int:
        return len(self.sample_indices) * self.queries_per_sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_slot = index // self.queries_per_sample
        query_slot = index % self.queries_per_sample
        sample_index = self.sample_indices[sample_slot]
        sample = self._load_sample(sample_index)

        rng = np.random.default_rng(self.seed + sample_index * 1_000_003 + query_slot)
        query_index = self._sample_query_index(sample, rng)
        patch = sample_local_patch(
            sample.obj_points,
            sample.obj_normals,
            query_index,
            k=self.patch_size,
        )
        if self.jitter_scale > 0.0:
            noise = rng.normal(scale=self.jitter_scale, size=patch[:, :3].shape).astype(np.float32)
            patch = patch.copy()
            patch[:, :3] = patch[:, :3] + noise

        target = float(sample.target_heatmap[query_index])
        label = float(target > 0.0)
        return {
            "patch": torch.from_numpy(patch.astype(np.float32, copy=False)),
            "target": torch.tensor(target, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.float32),
            "object_id": sample.object_id,
            "sample_id": sample.sample_id,
            "sample_index": sample_index,
            "query_index": query_index,
        }

    def samples(self) -> list[CanonicalSurfaceContactSample]:
        return [self._load_sample(index) for index in self.sample_indices]

    @lru_cache(maxsize=16)
    def _load_sample(self, sample_index: int) -> CanonicalSurfaceContactSample:
        return self.dataset[sample_index]

    def _sample_query_index(
        self,
        sample: CanonicalSurfaceContactSample,
        rng: np.random.Generator,
    ) -> int:
        positive_indices = np.flatnonzero(sample.target_heatmap > 0.0)
        use_positive = positive_indices.size > 0 and rng.random() < self.positive_ratio
        if use_positive:
            return int(rng.choice(positive_indices))
        return int(rng.integers(0, sample.obj_points.shape[0]))

