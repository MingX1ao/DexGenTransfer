from __future__ import annotations

import math

import torch

from utils.validation import validate_finite_scalar, validate_heatmap, validate_same_shape


def compute_topk_count(
    num_vertices: int,
    *,
    topk_ratio: float,
    topk_min_count: int,
) -> int:
    validate_finite_scalar("topk_ratio", topk_ratio, positive=True)
    if topk_ratio > 1.0:
        raise ValueError(f"topk_ratio must be <= 1.0, got {topk_ratio}")
    if topk_min_count <= 0:
        raise ValueError(f"topk_min_count must be positive, got {topk_min_count}")
    if num_vertices <= 0:
        raise ValueError(f"num_vertices must be positive, got {num_vertices}")

    scaled = int(math.ceil(topk_ratio * num_vertices))
    return min(num_vertices, max(topk_min_count, scaled))


def build_topk_mask(
    heatmap: torch.Tensor,
    *,
    topk_ratio: float,
    topk_min_count: int,
) -> torch.Tensor:
    validate_heatmap("heatmap", heatmap)
    if heatmap.ndim != 2:
        raise ValueError(f"heatmap must have shape (B, N), got {tuple(heatmap.shape)}")

    topk_count = compute_topk_count(
        heatmap.shape[1],
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
    )
    topk_indices = torch.topk(heatmap, k=topk_count, dim=1, largest=True, sorted=False).indices
    mask = torch.zeros_like(heatmap, dtype=torch.bool)
    return mask.scatter(dim=1, index=topk_indices, value=True)


def build_contact_loss_weights(
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    touched_weight: float,
    high_contact_threshold: float,
    high_contact_weight: float,
    topk_ratio: float,
    topk_min_count: int,
    topk_weight: float,
) -> torch.Tensor:
    validate_same_shape(pred_heatmap, target_heatmap, "pred_heatmap", "target_heatmap")
    validate_heatmap("pred_heatmap", pred_heatmap)
    validate_heatmap("target_heatmap", target_heatmap)
    validate_finite_scalar("touched_weight", touched_weight)
    validate_finite_scalar("high_contact_threshold", high_contact_threshold)
    validate_finite_scalar("high_contact_weight", high_contact_weight)
    validate_finite_scalar("topk_weight", topk_weight)
    if touched_weight < 1.0:
        raise ValueError(f"touched_weight must be >= 1.0, got {touched_weight}")
    if not 0.0 <= high_contact_threshold <= 1.0:
        raise ValueError(
            "high_contact_threshold must be within [0, 1], got "
            f"{high_contact_threshold}"
        )
    if high_contact_weight < 1.0:
        raise ValueError(
            f"high_contact_weight must be >= 1.0, got {high_contact_weight}"
        )
    if topk_weight < 1.0:
        raise ValueError(f"topk_weight must be >= 1.0, got {topk_weight}")

    weights = torch.ones_like(target_heatmap)
    touched_mask = target_heatmap > 0.0
    high_contact_mask = target_heatmap >= high_contact_threshold
    topk_mask = build_topk_mask(
        target_heatmap,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
    )
    weights = weights + (touched_weight - 1.0) * touched_mask.to(dtype=weights.dtype)
    weights = weights + (high_contact_weight - 1.0) * high_contact_mask.to(dtype=weights.dtype)
    weights = weights + (topk_weight - 1.0) * topk_mask.to(dtype=weights.dtype)
    return weights
