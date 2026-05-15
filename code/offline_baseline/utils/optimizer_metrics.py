from __future__ import annotations

from dataclasses import dataclass

import torch

from utils.contact_metrics import ContactMetricBreakdown


@dataclass(frozen=True)
class CandidateSelectionConfig:
    contact_mse_touched_weight: float = 1.0
    high_contact_recall_weight: float = 1.0
    topk_overlap_weight: float = 1.0
    penetration_weight: float = 0.25
    self_collision_weight: float = 0.25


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


def build_candidate_metrics(
    *,
    contact_metrics: ContactMetricBreakdown,
    sampled_sdf: torch.Tensor,
    self_collision: torch.Tensor,
    joint_limit: torch.Tensor,
    total_loss: torch.Tensor,
    selection: CandidateSelectionConfig,
) -> CandidateMetrics:
    penetration_depth = torch.relu(-sampled_sdf)
    penetration_mean = penetration_depth.mean(dim=1)
    penetration_ratio = (sampled_sdf < 0.0).to(dtype=sampled_sdf.dtype).mean(dim=1)
    selection_score = (
        selection.contact_mse_touched_weight * contact_metrics.contact_mse_touched
        - selection.high_contact_recall_weight * contact_metrics.high_contact_recall
        - selection.topk_overlap_weight * contact_metrics.topk_overlap
        + selection.penetration_weight * penetration_mean
        + selection.self_collision_weight * self_collision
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
