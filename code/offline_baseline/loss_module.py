from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.validation import (
    validate_finite_scalar,
    validate_heatmap,
    validate_same_device,
    validate_same_shape,
    validate_torch_tensor,
    validate_vector_batch_pair,
)


@dataclass(frozen=True)
class LossWeights:
    contact: float = 1.0
    penetration: float = 1.0
    joint_limit: float = 1.0
    joint_prior: float = 1.0
    pose_prior: float = 1.0


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    contact: torch.Tensor
    penetration: torch.Tensor
    joint_limit: torch.Tensor
    joint_prior: torch.Tensor
    pose_prior: torch.Tensor


def compute_contact_loss(
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    touched_weight: float = 1.0,
) -> torch.Tensor:
    validate_same_shape(pred_heatmap, target_heatmap, "pred_heatmap", "target_heatmap")
    validate_heatmap("pred_heatmap", pred_heatmap)
    validate_heatmap("target_heatmap", target_heatmap)
    validate_finite_scalar("touched_weight", touched_weight)
    if touched_weight < 1.0:
        raise ValueError(f"touched_weight must be >= 1.0, got {touched_weight}")

    squared_error = (pred_heatmap - target_heatmap).square()
    weights = torch.ones_like(target_heatmap)
    weights = torch.where(target_heatmap > 0.0, weights * touched_weight, weights)
    return (weights * squared_error).mean()


def compute_penetration_loss(sampled_sdf: torch.Tensor) -> torch.Tensor:
    validate_torch_tensor("sampled_sdf", sampled_sdf, ndim=2)

    return F.relu(-sampled_sdf).square().mean()


def compute_joint_limit_loss(
    joints: torch.Tensor,
    joint_lower: torch.Tensor,
    joint_upper: torch.Tensor,
) -> torch.Tensor:
    validate_vector_batch_pair(joints, joint_lower, "joints", "joint_lower")
    validate_vector_batch_pair(joints, joint_upper, "joints", "joint_upper")
    if not torch.all(joint_lower <= joint_upper):
        raise ValueError("joint_lower must be <= joint_upper elementwise")

    lower_violation = F.relu(joint_lower.unsqueeze(0) - joints)
    upper_violation = F.relu(joints - joint_upper.unsqueeze(0))
    return (lower_violation.square() + upper_violation.square()).mean()


def compute_joint_prior_loss(
    joints: torch.Tensor,
    joint_prior: torch.Tensor,
) -> torch.Tensor:
    validate_vector_batch_pair(joints, joint_prior, "joints", "joint_prior")
    return (joints - joint_prior.unsqueeze(0)).square().mean()


def compute_pose_prior_loss(
    trans: torch.Tensor,
    rot6d: torch.Tensor,
    trans_prior: torch.Tensor | None = None,
    rot6d_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    validate_torch_tensor("trans", trans, ndim=2)
    validate_torch_tensor("rot6d", rot6d, ndim=2)
    if trans.shape[1] != 3:
        raise ValueError(f"trans must have shape (B, 3), got {tuple(trans.shape)}")
    if rot6d.shape[1] != 6:
        raise ValueError(f"rot6d must have shape (B, 6), got {tuple(rot6d.shape)}")
    if trans.shape[0] != rot6d.shape[0]:
        raise ValueError(
            f"trans and rot6d must share batch size, got {trans.shape[0]} and {rot6d.shape[0]}"
        )
    validate_same_device(("trans", trans), ("rot6d", rot6d))

    if trans_prior is None:
        trans_prior = torch.zeros(3, dtype=trans.dtype, device=trans.device)
    if rot6d_prior is None:
        rot6d_prior = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=rot6d.dtype,
            device=rot6d.device,
        )

    if trans_prior.shape != (3,):
        raise ValueError(f"trans_prior must have shape (3,), got {tuple(trans_prior.shape)}")
    if rot6d_prior.shape != (6,):
        raise ValueError(f"rot6d_prior must have shape (6,), got {tuple(rot6d_prior.shape)}")
    validate_same_device(("trans", trans), ("trans_prior", trans_prior))
    validate_same_device(("rot6d", rot6d), ("rot6d_prior", rot6d_prior))

    trans_loss = (trans - trans_prior.unsqueeze(0)).square().mean()
    rot_loss = (rot6d - rot6d_prior.unsqueeze(0)).square().mean()
    return trans_loss + rot_loss


def compute_total_loss(
    *,
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    sampled_sdf: torch.Tensor,
    joints: torch.Tensor,
    joint_lower: torch.Tensor,
    joint_upper: torch.Tensor,
    joint_prior: torch.Tensor,
    trans: torch.Tensor,
    rot6d: torch.Tensor,
    weights: LossWeights,
    touched_weight: float = 1.0,
    trans_prior: torch.Tensor | None = None,
    rot6d_prior: torch.Tensor | None = None,
) -> LossBreakdown:
    contact = compute_contact_loss(
        pred_heatmap,
        target_heatmap,
        touched_weight=touched_weight,
    )
    penetration = compute_penetration_loss(sampled_sdf)
    joint_limit = compute_joint_limit_loss(joints, joint_lower, joint_upper)
    joint_prior_loss = compute_joint_prior_loss(joints, joint_prior)
    pose_prior = compute_pose_prior_loss(
        trans,
        rot6d,
        trans_prior=trans_prior,
        rot6d_prior=rot6d_prior,
    )

    total = (
        weights.contact * contact
        + weights.penetration * penetration
        + weights.joint_limit * joint_limit
        + weights.joint_prior * joint_prior_loss
        + weights.pose_prior * pose_prior
    )
    return LossBreakdown(
        total=total,
        contact=contact,
        penetration=penetration,
        joint_limit=joint_limit,
        joint_prior=joint_prior_loss,
        pose_prior=pose_prior,
    )
