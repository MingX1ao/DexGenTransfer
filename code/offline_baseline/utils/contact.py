from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.validation import (
    validate_batched_points,
    validate_finite_scalar,
    validate_heatmap,
    validate_same_device,
    validate_same_shape,
)


@dataclass(frozen=True)
class ContactMetricBreakdown:
    contact_mse: torch.Tensor
    contact_mse_touched: torch.Tensor
    topk_overlap: torch.Tensor
    high_contact_recall: torch.Tensor
    heatmap_correlation: torch.Tensor


@dataclass(frozen=True)
class CandidateSelectionConfig:
    contact_mse_touched_weight: float = 1.0
    high_contact_recall_weight: float = 1.0
    topk_overlap_weight: float = 1.0
    penetration_weight: float = 0.25
    self_collision_weight: float = 0.25
    joint_limit_weight: float = 1.0
    total_loss_weight: float = 0.25


@dataclass(frozen=True)
class CandidateMetrics:
    contact_mse: torch.Tensor
    contact_mse_touched: torch.Tensor
    topk_overlap: torch.Tensor
    high_contact_recall: torch.Tensor
    heatmap_correlation: torch.Tensor
    penetration_mean: torch.Tensor
    penetration_ratio: torch.Tensor
    self_collision_loss: torch.Tensor
    joint_limit_violation: torch.Tensor
    total_loss: torch.Tensor
    selection_score: torch.Tensor


def compute_aligned_distance(
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    hand_points: torch.Tensor,
    *,
    gamma: float,
    eps: float = 1e-8,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Compute normal-aware distance from object points to hand points."""

    validate_batched_points("obj_points", obj_points)
    validate_batched_points("obj_normals", obj_normals)
    validate_batched_points("hand_points", hand_points)
    validate_same_device(
        ("obj_points", obj_points),
        ("obj_normals", obj_normals),
        ("hand_points", hand_points),
    )
    validate_finite_scalar("gamma", gamma)
    validate_finite_scalar("eps", eps, positive=True)

    batch_size, num_obj_points, _ = obj_points.shape
    if chunk_size is None:
        chunk_size = num_obj_points
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    normals = F.normalize(obj_normals, dim=-1, eps=eps)
    aligned_chunks: list[torch.Tensor] = []

    for start in range(0, num_obj_points, chunk_size):
        stop = min(start + chunk_size, num_obj_points)
        obj_chunk = obj_points[:, start:stop, :]
        normal_chunk = normals[:, start:stop, :]

        offsets = hand_points[:, None, :, :] - obj_chunk[:, :, None, :]
        distances = torch.sqrt(torch.clamp(offsets.square().sum(dim=-1), min=eps))
        directions = offsets / distances.unsqueeze(-1)

        alignment = torch.exp(
            gamma * (1.0 - (directions * normal_chunk[:, :, None, :]).sum(dim=-1))
        )
        aligned_chunks.append((alignment * distances).min(dim=-1).values)

    aligned_distance = torch.cat(aligned_chunks, dim=1)
    if aligned_distance.shape != (batch_size, num_obj_points):
        raise RuntimeError(
            "Aligned distance has unexpected shape: "
            f"{aligned_distance.shape}, expected {(batch_size, num_obj_points)}"
        )
    return aligned_distance


def compute_contact_heatmap(
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    hand_points: torch.Tensor,
    *,
    gamma: float,
    tau: float,
    eps: float = 1e-8,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Convert aligned distance into an object-side contact heatmap."""

    validate_finite_scalar("tau", tau, positive=True)
    aligned_distance = compute_aligned_distance(
        obj_points,
        obj_normals,
        hand_points,
        gamma=gamma,
        eps=eps,
        chunk_size=chunk_size,
    )
    heatmap = torch.exp(-aligned_distance / tau)
    if heatmap.shape != aligned_distance.shape:
        raise RuntimeError(
            f"Heatmap shape {heatmap.shape} does not match distance shape {aligned_distance.shape}"
        )
    return heatmap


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


def build_candidate_metrics(
    *,
    contact_metrics: ContactMetricBreakdown,
    sampled_sdf: torch.Tensor,
    self_collision: torch.Tensor,
    joint_limit: torch.Tensor,
    total_loss: torch.Tensor,
    selection: CandidateSelectionConfig,
) -> CandidateMetrics:
    penetration_depth = torch.relu(sampled_sdf)
    penetration_mean = penetration_depth.mean(dim=1)
    penetration_ratio = (sampled_sdf > 0.0).to(dtype=sampled_sdf.dtype).mean(dim=1)
    selection_score = (
        selection.contact_mse_touched_weight * contact_metrics.contact_mse_touched
        - selection.high_contact_recall_weight * contact_metrics.high_contact_recall
        - selection.topk_overlap_weight * contact_metrics.topk_overlap
        + selection.penetration_weight * penetration_mean
        + selection.self_collision_weight * self_collision
        + selection.joint_limit_weight * joint_limit
        + selection.total_loss_weight * total_loss
    )
    return CandidateMetrics(
        contact_mse=contact_metrics.contact_mse,
        contact_mse_touched=contact_metrics.contact_mse_touched,
        topk_overlap=contact_metrics.topk_overlap,
        high_contact_recall=contact_metrics.high_contact_recall,
        heatmap_correlation=contact_metrics.heatmap_correlation,
        penetration_mean=penetration_mean,
        penetration_ratio=penetration_ratio,
        self_collision_loss=self_collision,
        joint_limit_violation=joint_limit,
        total_loss=total_loss,
        selection_score=selection_score,
    )


def candidate_metrics_to_lists(metrics: CandidateMetrics) -> dict[str, list[float]]:
    return {
        "contact_mse": metrics.contact_mse.detach().cpu().tolist(),
        "contact_mse_touched": metrics.contact_mse_touched.detach().cpu().tolist(),
        "topk_overlap": metrics.topk_overlap.detach().cpu().tolist(),
        "high_contact_recall": metrics.high_contact_recall.detach().cpu().tolist(),
        "heatmap_correlation": metrics.heatmap_correlation.detach().cpu().tolist(),
        "penetration_mean": metrics.penetration_mean.detach().cpu().tolist(),
        "penetration_ratio": metrics.penetration_ratio.detach().cpu().tolist(),
        "self_collision_loss": metrics.self_collision_loss.detach().cpu().tolist(),
        "joint_limit_violation": metrics.joint_limit_violation.detach().cpu().tolist(),
        "total_loss": metrics.total_loss.detach().cpu().tolist(),
        "selection_score": metrics.selection_score.detach().cpu().tolist(),
    }
