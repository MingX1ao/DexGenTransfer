from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..models import RegionConditionedAffordanceCVAEOutput


@dataclass(frozen=True)
class RegionCVAELoss:
    total: torch.Tensor
    affordance: torch.Tensor
    kl: torch.Tensor
    ranking: torch.Tensor


def compute_region_cvae_loss(
    output: RegionConditionedAffordanceCVAEOutput,
    query_targets: torch.Tensor,
    *,
    query_roles: torch.Tensor,
    kl_weight: float = 1e-3,
    positive_weight: float = 2.0,
    far_unlabeled_weight: float = 0.25,
    unlabeled_weight: float = 0.05,
    ranking_weight: float = 0.0,
    ranking_margin: float = 0.1,
) -> RegionCVAELoss:
    if output.query_logits.shape != query_targets.shape:
        raise ValueError(
            "query_logits and query_targets must have matching shape, "
            f"got {tuple(output.query_logits.shape)} and {tuple(query_targets.shape)}"
        )
    if kl_weight < 0.0:
        raise ValueError("kl_weight must be non-negative")
    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    if far_unlabeled_weight < 0.0:
        raise ValueError("far_unlabeled_weight must be non-negative")
    if unlabeled_weight < 0.0:
        raise ValueError("unlabeled_weight must be non-negative")
    if ranking_weight < 0.0:
        raise ValueError("ranking_weight must be non-negative")
    if ranking_margin < 0.0:
        raise ValueError("ranking_margin must be non-negative")

    if query_roles.shape != query_targets.shape:
        raise ValueError(
            "query_roles and query_targets must have matching shape, "
            f"got {tuple(query_roles.shape)} and {tuple(query_targets.shape)}"
        )
    query_targets = query_targets.to(dtype=output.query_logits.dtype)
    positive_mask = query_roles == 1
    far_mask = query_roles == 2
    unlabeled_mask = query_roles == 3
    known_mask = positive_mask | far_mask | unlabeled_mask
    if not torch.all(known_mask).item():
        raise ValueError("query_roles must contain only 1, 2, or 3")
    targets = torch.zeros_like(query_targets)
    targets = torch.where(positive_mask, query_targets.clamp(0.0, 1.0), targets)
    weights = torch.zeros_like(query_targets)
    weights = torch.where(positive_mask, weights + positive_weight, weights)
    weights = torch.where(far_mask, weights + far_unlabeled_weight, weights)
    weights = torch.where(unlabeled_mask, weights + unlabeled_weight, weights)
    affordance = F.binary_cross_entropy_with_logits(
        output.query_logits,
        targets,
        weight=weights,
    )
    kl = gaussian_kl_divergence(
        output.posterior_mu,
        output.posterior_logvar,
        output.prior_mu,
        output.prior_logvar,
    )
    ranking = _positive_unlabeled_ranking_loss(
        output.query_logits,
        positive_mask,
        margin=ranking_margin,
    )
    total = affordance + kl_weight * kl + ranking_weight * ranking
    return RegionCVAELoss(total=total, affordance=affordance, kl=kl, ranking=ranking)


def gaussian_kl_divergence(
    posterior_mu: torch.Tensor,
    posterior_logvar: torch.Tensor,
    prior_mu: torch.Tensor,
    prior_logvar: torch.Tensor,
) -> torch.Tensor:
    if posterior_mu.shape != posterior_logvar.shape:
        raise ValueError("posterior_mu and posterior_logvar must have matching shape")
    if prior_mu.shape != prior_logvar.shape:
        raise ValueError("prior_mu and prior_logvar must have matching shape")
    if posterior_mu.shape != prior_mu.shape:
        raise ValueError("posterior and prior parameters must have matching shape")

    posterior_var = torch.exp(posterior_logvar)
    prior_var = torch.exp(prior_logvar)
    kl_per_dim = (
        prior_logvar
        - posterior_logvar
        + (posterior_var + (posterior_mu - prior_mu).pow(2)) / prior_var
        - 1.0
    )
    return 0.5 * kl_per_dim.sum(dim=-1).mean()


def _positive_unlabeled_ranking_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    positive_counts = positive_mask.sum(dim=1)
    negative_mask = ~positive_mask
    negative_counts = negative_mask.sum(dim=1)
    valid = (positive_counts > 0) & (negative_counts > 0)
    if not torch.any(valid):
        return logits.sum() * 0.0

    positive_scores = torch.where(
        positive_mask,
        logits,
        torch.zeros_like(logits),
    ).sum(dim=1) / positive_counts.clamp_min(1)
    negative_scores = torch.where(
        negative_mask,
        logits,
        torch.zeros_like(logits),
    ).sum(dim=1) / negative_counts.clamp_min(1)
    return F.relu(margin - positive_scores[valid] + negative_scores[valid]).mean()
