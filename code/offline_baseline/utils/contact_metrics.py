from __future__ import annotations

from dataclasses import dataclass

import torch

from utils.contact_objective import build_topk_mask
from utils.validation import validate_finite_scalar, validate_heatmap, validate_same_shape


@dataclass(frozen=True)
class ContactMetricBreakdown:
    contact_mse: torch.Tensor
    contact_mse_touched: torch.Tensor
    topk_overlap: torch.Tensor
    high_contact_recall: torch.Tensor
    heatmap_correlation: torch.Tensor


def compute_contact_metrics_per_sample(
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    topk_ratio: float,
    topk_min_count: int,
    high_contact_threshold: float,
) -> ContactMetricBreakdown:
    validate_same_shape(pred_heatmap, target_heatmap, "pred_heatmap", "target_heatmap")
    validate_heatmap("pred_heatmap", pred_heatmap)
    validate_heatmap("target_heatmap", target_heatmap)
    validate_finite_scalar("high_contact_threshold", high_contact_threshold)
    if not 0.0 <= high_contact_threshold <= 1.0:
        raise ValueError(
            "high_contact_threshold must be within [0, 1], got "
            f"{high_contact_threshold}"
        )

    squared_error = (pred_heatmap - target_heatmap).square()
    touched_mask = target_heatmap > 0.0
    high_contact_mask = target_heatmap >= high_contact_threshold
    pred_topk_mask = build_topk_mask(
        pred_heatmap,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
    )
    target_topk_mask = build_topk_mask(
        target_heatmap,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
    )

    touched_count = touched_mask.sum(dim=1).clamp_min(1)
    high_contact_count = high_contact_mask.sum(dim=1).clamp_min(1)
    topk_count = target_topk_mask.sum(dim=1).clamp_min(1)

    centered_pred = pred_heatmap - pred_heatmap.mean(dim=1, keepdim=True)
    centered_target = target_heatmap - target_heatmap.mean(dim=1, keepdim=True)
    covariance = (centered_pred * centered_target).sum(dim=1)
    pred_norm = torch.linalg.norm(centered_pred, dim=1)
    target_norm = torch.linalg.norm(centered_target, dim=1)
    correlation = covariance / (pred_norm * target_norm).clamp_min(1e-8)
    zero_variance_mask = (pred_norm <= 1e-8) | (target_norm <= 1e-8)
    correlation = torch.where(
        zero_variance_mask,
        torch.zeros_like(correlation),
        correlation,
    )

    return ContactMetricBreakdown(
        contact_mse=squared_error.mean(dim=1),
        contact_mse_touched=(
            squared_error * touched_mask.to(dtype=squared_error.dtype)
        ).sum(dim=1)
        / touched_count.to(dtype=squared_error.dtype),
        topk_overlap=(
            (pred_topk_mask & target_topk_mask).sum(dim=1).to(dtype=squared_error.dtype)
            / topk_count.to(dtype=squared_error.dtype)
        ),
        high_contact_recall=(
            (pred_topk_mask & high_contact_mask).sum(dim=1).to(dtype=squared_error.dtype)
            / high_contact_count.to(dtype=squared_error.dtype)
        ),
        heatmap_correlation=correlation,
    )
