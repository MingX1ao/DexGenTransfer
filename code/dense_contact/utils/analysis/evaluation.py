from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..datasets.datasets import CanonicalSurfaceContactSample
from ..common.metrics import binary_auprc, pearson_correlation, topk_recall
from ..common.patch_sampling import sample_local_patch


@torch.no_grad()
def predict_surface_scores(
    model: torch.nn.Module,
    sample: CanonicalSurfaceContactSample,
    *,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    point_limit: int | None = None,
) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    num_points = sample.obj_points.shape[0] if point_limit is None else min(
        sample.obj_points.shape[0],
        point_limit,
    )
    for start in range(0, num_points, batch_size):
        stop = min(num_points, start + batch_size)
        patches = [
            sample_local_patch(sample.obj_points, sample.obj_normals, index, k=patch_size)
            for index in range(start, stop)
        ]
        patch_tensor = torch.from_numpy(np.stack(patches)).to(device=device)
        logits = model(patch_tensor).detach().cpu().numpy().astype(np.float32, copy=False)
        scores.append(logits)
    logits = np.concatenate(scores, axis=0)
    return 1.0 / (1.0 + np.exp(-logits))


def evaluate_surface_sample(
    model: torch.nn.Module,
    sample: CanonicalSurfaceContactSample,
    *,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    topk_ratio: float,
    topk_min_count: int,
    point_limit: int | None = None,
) -> dict[str, Any]:
    scores = predict_surface_scores(
        model,
        sample,
        patch_size=patch_size,
        batch_size=batch_size,
        device=device,
        point_limit=point_limit,
    )
    target = np.asarray(sample.target_heatmap, dtype=np.float32)
    if point_limit is not None:
        target = target[:point_limit]
    labels = target > 0.0
    k = max(topk_min_count, int(round(topk_ratio * target.shape[0])))
    return {
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "num_points": int(target.shape[0]),
        "positive_count": int(np.count_nonzero(labels)),
        "target_mean": float(np.mean(target)),
        "prediction_mean": float(np.mean(scores)),
        "mse": float(np.mean((scores - target) ** 2)),
        "mae": float(np.mean(np.abs(scores - target))),
        "auprc": binary_auprc(labels.astype(np.float32), scores),
        "topk_recall": topk_recall(labels.astype(np.float32), scores, k=k),
        "target_topk_recall": topk_recall(target, scores, k=k),
        "heatmap_correlation": pearson_correlation(target, scores),
    }
