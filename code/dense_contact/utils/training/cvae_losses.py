from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..models import ContactCVAEOutput, RegionConditionedAffordanceCVAEOutput


@dataclass(frozen=True)
class RegionCVAELoss:
    total: torch.Tensor
    affordance: torch.Tensor
    dice: torch.Tensor
    kl: torch.Tensor
    ranking: torch.Tensor


@dataclass(frozen=True)
class ContactCVAELoss:
    total: torch.Tensor
    bce: torch.Tensor
    dice: torch.Tensor
    kl: torch.Tensor


def compute_contact_cvae_loss(
    output: ContactCVAEOutput,
    contact_targets: torch.Tensor,
    *,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    kl_weight: float = 1e-3,
    positive_weight: float = 1.0,
) -> ContactCVAELoss:
    if output.contact_logits.shape != contact_targets.shape:
        raise ValueError(
            "contact_logits and contact_targets must have matching shape, "
            f"got {tuple(output.contact_logits.shape)} and {tuple(contact_targets.shape)}"
        )
    if bce_weight < 0.0:
        raise ValueError("bce_weight must be non-negative")
    if dice_weight < 0.0:
        raise ValueError("dice_weight must be non-negative")
    if kl_weight < 0.0:
        raise ValueError("kl_weight must be non-negative")
    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")

    contact_targets = contact_targets.to(dtype=output.contact_logits.dtype).clamp(0.0, 1.0)
    positive_mask = contact_targets > 0.0
    weights = torch.ones_like(contact_targets)
    weights = torch.where(positive_mask, weights * positive_weight, weights)
    bce = F.binary_cross_entropy_with_logits(
        output.contact_logits,
        contact_targets,
        weight=weights,
    )
    dice = soft_dice_loss(output.contact_logits, contact_targets)
    kl = standard_gaussian_kl_divergence(output.posterior_mu, output.posterior_logvar)
    total = bce_weight * bce + dice_weight * dice + kl_weight * kl
    return ContactCVAELoss(total=total, bce=bce, dice=dice, kl=kl)


def compute_region_cvae_loss(
    output: RegionConditionedAffordanceCVAEOutput,
    query_targets: torch.Tensor,
    *,
    kl_weight: float = 1e-3,
    dice_weight: float = 1.0,
    positive_weight: float = 2.0,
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
    if dice_weight < 0.0:
        raise ValueError("dice_weight must be non-negative")
    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    if ranking_weight < 0.0:
        raise ValueError("ranking_weight must be non-negative")
    if ranking_margin < 0.0:
        raise ValueError("ranking_margin must be non-negative")

    query_targets = query_targets.to(dtype=output.query_logits.dtype)
    positive_mask = query_targets > 0.0
    weights = torch.ones_like(query_targets)
    weights = torch.where(positive_mask, weights * positive_weight, weights)
    affordance = F.binary_cross_entropy_with_logits(
        output.query_logits,
        query_targets.clamp(0.0, 1.0),
        weight=weights,
    )
    dice = soft_dice_loss(output.query_logits, query_targets.clamp(0.0, 1.0))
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
    total = affordance + dice_weight * dice + kl_weight * kl + ranking_weight * ranking
    return RegionCVAELoss(
        total=total,
        affordance=affordance,
        dice=dice,
        kl=kl,
        ranking=ranking,
    )


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if logits.shape != targets.shape:
        raise ValueError(
            f"logits and targets must have matching shape, got {tuple(logits.shape)} "
            f"and {tuple(targets.shape)}"
        )
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    probs = torch.sigmoid(logits)
    targets = targets.to(dtype=probs.dtype).clamp(0.0, 1.0)
    reduce_dims = tuple(range(1, probs.ndim))
    intersection = torch.sum(probs * targets, dim=reduce_dims)
    denominator = torch.sum(probs, dim=reduce_dims) + torch.sum(targets, dim=reduce_dims)
    dice = (2.0 * intersection + eps) / denominator.clamp_min(eps)
    return (1.0 - dice).mean()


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


def standard_gaussian_kl_divergence(
    posterior_mu: torch.Tensor,
    posterior_logvar: torch.Tensor,
) -> torch.Tensor:
    if posterior_mu.shape != posterior_logvar.shape:
        raise ValueError("posterior_mu and posterior_logvar must have matching shape")
    kl_per_dim = (
        torch.exp(posterior_logvar)
        + posterior_mu.square()
        - 1.0
        - posterior_logvar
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
