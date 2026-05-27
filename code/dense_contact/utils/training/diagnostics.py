from __future__ import annotations

import numpy as np
import torch


class ScoreDiagnostics:
    def __init__(self) -> None:
        self.count = 0.0
        self.score_sum = 0.0
        self.score_sq_sum = 0.0
        self.positive_score_sum = 0.0
        self.positive_count = 0.0
        self.unlabeled_score_sum = 0.0
        self.unlabeled_count = 0.0

    def update(self, logits: torch.Tensor, query_roles: torch.Tensor) -> None:
        scores = torch.sigmoid(logits.detach()).reshape(-1)
        labels = query_roles.detach().reshape(-1) == 1
        self.count += float(scores.numel())
        self.score_sum += float(scores.sum().cpu())
        self.score_sq_sum += float(scores.square().sum().cpu())
        if torch.any(labels):
            positive_scores = scores[labels]
            self.positive_score_sum += float(positive_scores.sum().cpu())
            self.positive_count += float(positive_scores.numel())
        if torch.any(~labels):
            unlabeled_scores = scores[~labels]
            self.unlabeled_score_sum += float(unlabeled_scores.sum().cpu())
            self.unlabeled_count += float(unlabeled_scores.numel())

    def metrics(self, *, prefix: str) -> dict[str, float]:
        if self.count <= 0.0:
            return empty_score_diagnostics(prefix=prefix)
        score_mean = self.score_sum / self.count
        score_var = max(self.score_sq_sum / self.count - score_mean * score_mean, 0.0)
        positive_mean = _safe_divide(self.positive_score_sum, self.positive_count)
        unlabeled_mean = _safe_divide(self.unlabeled_score_sum, self.unlabeled_count)
        return {
            f"{prefix}_score_mean": float(score_mean),
            f"{prefix}_score_std": float(np.sqrt(score_var)),
            f"{prefix}_positive_score_mean": float(positive_mean),
            f"{prefix}_unlabeled_score_mean": float(unlabeled_mean),
            f"{prefix}_positive_unlabeled_score_gap": float(positive_mean - unlabeled_mean),
        }


def empty_score_diagnostics(*, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_score_mean": 0.0,
        f"{prefix}_score_std": 0.0,
        f"{prefix}_positive_score_mean": 0.0,
        f"{prefix}_unlabeled_score_mean": 0.0,
        f"{prefix}_positive_unlabeled_score_gap": 0.0,
    }


def posterior_prior_score_abs_diff(
    posterior_logits: torch.Tensor,
    prior_logits: torch.Tensor,
) -> float:
    posterior_scores = torch.sigmoid(posterior_logits.detach())
    prior_scores = torch.sigmoid(prior_logits.detach())
    return float(torch.mean(torch.abs(posterior_scores - prior_scores)).cpu())


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else 0.0
