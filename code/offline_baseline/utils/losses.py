from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.contact import build_contact_loss_weights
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
    self_collision: float = 1.0
    joint_limit: float = 0.1
    joint_prior: float = 0.1
    pose_prior: float = 0.01


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    contact: torch.Tensor
    penetration: torch.Tensor
    self_collision: torch.Tensor
    joint_limit: torch.Tensor
    joint_prior: torch.Tensor
    pose_prior: torch.Tensor


@dataclass(frozen=True)
class BatchedLossBreakdown:
    total: torch.Tensor
    contact: torch.Tensor
    penetration: torch.Tensor
    self_collision: torch.Tensor
    joint_limit: torch.Tensor
    joint_prior: torch.Tensor
    pose_prior: torch.Tensor


def compute_contact_loss_per_sample(
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    touched_weight: float = 1.0,
    high_contact_threshold: float = 0.5,
    high_contact_weight: float = 1.0,
    topk_ratio: float = 0.05,
    topk_min_count: int = 32,
    topk_weight: float = 1.0,
) -> torch.Tensor:
    validate_same_shape(pred_heatmap, target_heatmap, "pred_heatmap", "target_heatmap")
    validate_heatmap("pred_heatmap", pred_heatmap)
    validate_heatmap("target_heatmap", target_heatmap)

    squared_error = (pred_heatmap - target_heatmap).square()
    weights = build_contact_loss_weights(
        pred_heatmap,
        target_heatmap,
        touched_weight=touched_weight,
        high_contact_threshold=high_contact_threshold,
        high_contact_weight=high_contact_weight,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
        topk_weight=topk_weight,
    )
    return (weights * squared_error).mean(dim=1)


def compute_contact_loss(
    pred_heatmap: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    touched_weight: float = 1.0,
    high_contact_threshold: float = 0.5,
    high_contact_weight: float = 1.0,
    topk_ratio: float = 0.05,
    topk_min_count: int = 32,
    topk_weight: float = 1.0,
) -> torch.Tensor:
    return compute_contact_loss_per_sample(
        pred_heatmap,
        target_heatmap,
        touched_weight=touched_weight,
        high_contact_threshold=high_contact_threshold,
        high_contact_weight=high_contact_weight,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
        topk_weight=topk_weight,
    ).mean()


def compute_penetration_loss_per_sample(sampled_sdf: torch.Tensor) -> torch.Tensor:
    validate_torch_tensor("sampled_sdf", sampled_sdf, ndim=2)
    return F.relu(sampled_sdf).square().mean(dim=1)


def compute_penetration_loss(sampled_sdf: torch.Tensor) -> torch.Tensor:
    return compute_penetration_loss_per_sample(sampled_sdf).mean()


def compute_self_collision_loss_per_sample(
    collision_points: torch.Tensor,
    collision_point_link_ids: torch.Tensor,
    self_collision_exempt_mask: torch.Tensor,
    *,
    margin: float,
    max_points: int | None = None,
) -> torch.Tensor:
    validate_torch_tensor("collision_points", collision_points, ndim=3)
    validate_torch_tensor("collision_point_link_ids", collision_point_link_ids, ndim=1, floating=False)
    validate_torch_tensor("self_collision_exempt_mask", self_collision_exempt_mask, ndim=2, floating=False)
    validate_finite_scalar("margin", margin, positive=True)
    if collision_points.shape[2] != 3:
        raise ValueError(
            f"collision_points must have shape (B, M, 3), got {tuple(collision_points.shape)}"
        )
    if collision_points.shape[1] != collision_point_link_ids.shape[0]:
        raise ValueError(
            "collision_points point count must match collision_point_link_ids length, got "
            f"{collision_points.shape[1]} and {collision_point_link_ids.shape[0]}"
        )
    num_links = self_collision_exempt_mask.shape[0]
    if self_collision_exempt_mask.shape != (num_links, num_links):
        raise ValueError(
            "self_collision_exempt_mask must be square, got "
            f"{tuple(self_collision_exempt_mask.shape)}"
        )
    if torch.any(collision_point_link_ids < 0) or torch.any(collision_point_link_ids >= num_links):
        raise ValueError("collision_point_link_ids contains out-of-range link indices")
    if collision_point_link_ids.device != collision_points.device:
        raise ValueError(
            "collision_points and collision_point_link_ids must be on the same device, got "
            f"{collision_points.device} and {collision_point_link_ids.device}"
        )
    if self_collision_exempt_mask.device != collision_points.device:
        raise ValueError(
            "collision_points and self_collision_exempt_mask must be on the same device, got "
            f"{collision_points.device} and {self_collision_exempt_mask.device}"
        )
    if max_points is not None and max_points <= 1:
        raise ValueError(f"max_points must be > 1 when provided, got {max_points}")

    if max_points is not None and collision_points.shape[1] > max_points:
        sample_indices = torch.linspace(
            0,
            collision_points.shape[1] - 1,
            steps=max_points,
            device=collision_points.device,
        ).round().to(dtype=torch.int64)
        collision_points = collision_points.index_select(dim=1, index=sample_indices)
        collision_point_link_ids = collision_point_link_ids.index_select(dim=0, index=sample_indices)

    pairwise_distances = torch.cdist(collision_points, collision_points, p=2)
    point_link_i = collision_point_link_ids.unsqueeze(0)
    point_link_j = collision_point_link_ids.unsqueeze(1)
    exempt_pairs = self_collision_exempt_mask[point_link_i, point_link_j]
    upper_triangle = torch.triu(
        torch.ones(
            (collision_points.shape[1], collision_points.shape[1]),
            dtype=torch.bool,
            device=collision_points.device,
        ),
        diagonal=1,
    )
    valid_pairs = upper_triangle.unsqueeze(0) & (~exempt_pairs.unsqueeze(0))
    penalties = F.relu(margin - pairwise_distances).square()
    penalties = penalties * valid_pairs.to(dtype=collision_points.dtype)
    num_valid_pairs = valid_pairs.sum(dim=(1, 2)).clamp_min(1)
    return penalties.sum(dim=(1, 2)) / num_valid_pairs.to(dtype=collision_points.dtype)


def compute_self_collision_loss(
    collision_points: torch.Tensor,
    collision_point_link_ids: torch.Tensor,
    self_collision_exempt_mask: torch.Tensor,
    *,
    margin: float,
    max_points: int | None = None,
) -> torch.Tensor:
    return compute_self_collision_loss_per_sample(
        collision_points,
        collision_point_link_ids,
        self_collision_exempt_mask,
        margin=margin,
        max_points=max_points,
    ).mean()


def compute_joint_limit_loss_per_sample(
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
    return (lower_violation.square() + upper_violation.square()).mean(dim=1)


def compute_joint_limit_loss(
    joints: torch.Tensor,
    joint_lower: torch.Tensor,
    joint_upper: torch.Tensor,
) -> torch.Tensor:
    return compute_joint_limit_loss_per_sample(joints, joint_lower, joint_upper).mean()


def compute_joint_prior_loss_per_sample(
    joints: torch.Tensor,
    joint_prior: torch.Tensor,
) -> torch.Tensor:
    validate_vector_batch_pair(joints, joint_prior, "joints", "joint_prior")
    return (joints - joint_prior.unsqueeze(0)).square().mean(dim=1)


def compute_joint_prior_loss(
    joints: torch.Tensor,
    joint_prior: torch.Tensor,
) -> torch.Tensor:
    return compute_joint_prior_loss_per_sample(joints, joint_prior).mean()


def compute_pose_prior_loss_per_sample(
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

    if trans_prior.shape not in {(3,), trans.shape}:
        raise ValueError(
            "trans_prior must have shape (3,) or match trans shape "
            f"{tuple(trans.shape)}, got {tuple(trans_prior.shape)}"
        )
    if rot6d_prior.shape not in {(6,), rot6d.shape}:
        raise ValueError(
            "rot6d_prior must have shape (6,) or match rot6d shape "
            f"{tuple(rot6d.shape)}, got {tuple(rot6d_prior.shape)}"
        )
    validate_same_device(("trans", trans), ("trans_prior", trans_prior))
    validate_same_device(("rot6d", rot6d), ("rot6d_prior", rot6d_prior))

    if trans_prior.ndim == 1:
        trans_prior = trans_prior.unsqueeze(0)
    if rot6d_prior.ndim == 1:
        rot6d_prior = rot6d_prior.unsqueeze(0)

    trans_loss = (trans - trans_prior).square().mean(dim=1)
    rot_loss = (rot6d - rot6d_prior).square().mean(dim=1)
    return trans_loss + rot_loss


def compute_pose_prior_loss(
    trans: torch.Tensor,
    rot6d: torch.Tensor,
    trans_prior: torch.Tensor | None = None,
    rot6d_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    return compute_pose_prior_loss_per_sample(
        trans,
        rot6d,
        trans_prior=trans_prior,
        rot6d_prior=rot6d_prior,
    ).mean()


def compute_total_loss_per_sample(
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
    collision_points: torch.Tensor | None = None,
    collision_point_link_ids: torch.Tensor | None = None,
    self_collision_exempt_mask: torch.Tensor | None = None,
    weights: LossWeights,
    touched_weight: float = 1.0,
    high_contact_threshold: float = 0.5,
    high_contact_weight: float = 1.0,
    topk_ratio: float = 0.05,
    topk_min_count: int = 32,
    topk_weight: float = 1.0,
    trans_prior: torch.Tensor | None = None,
    rot6d_prior: torch.Tensor | None = None,
    self_collision_margin: float = 0.01,
    self_collision_max_points: int | None = 512,
) -> BatchedLossBreakdown:
    contact = compute_contact_loss_per_sample(
        pred_heatmap,
        target_heatmap,
        touched_weight=touched_weight,
        high_contact_threshold=high_contact_threshold,
        high_contact_weight=high_contact_weight,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
        topk_weight=topk_weight,
    )
    penetration = compute_penetration_loss_per_sample(sampled_sdf)
    if collision_points is None or collision_point_link_ids is None or self_collision_exempt_mask is None:
        raise ValueError(
            "collision_points, collision_point_link_ids, and self_collision_exempt_mask "
            "must be provided for self-collision loss computation"
        )
    self_collision = compute_self_collision_loss_per_sample(
        collision_points,
        collision_point_link_ids,
        self_collision_exempt_mask,
        margin=self_collision_margin,
        max_points=self_collision_max_points,
    )
    joint_limit = compute_joint_limit_loss_per_sample(joints, joint_lower, joint_upper)
    joint_prior_loss = compute_joint_prior_loss_per_sample(joints, joint_prior)
    pose_prior = compute_pose_prior_loss_per_sample(
        trans,
        rot6d,
        trans_prior=trans_prior,
        rot6d_prior=rot6d_prior,
    )

    total = (
        weights.contact * contact
        + weights.penetration * penetration
        + weights.self_collision * self_collision
        + weights.joint_limit * joint_limit
        + weights.joint_prior * joint_prior_loss
        + weights.pose_prior * pose_prior
    )
    return BatchedLossBreakdown(
        total=total,
        contact=contact,
        penetration=penetration,
        self_collision=self_collision,
        joint_limit=joint_limit,
        joint_prior=joint_prior_loss,
        pose_prior=pose_prior,
    )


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
    collision_points: torch.Tensor | None = None,
    collision_point_link_ids: torch.Tensor | None = None,
    self_collision_exempt_mask: torch.Tensor | None = None,
    weights: LossWeights,
    touched_weight: float = 1.0,
    high_contact_threshold: float = 0.5,
    high_contact_weight: float = 1.0,
    topk_ratio: float = 0.05,
    topk_min_count: int = 32,
    topk_weight: float = 1.0,
    trans_prior: torch.Tensor | None = None,
    rot6d_prior: torch.Tensor | None = None,
    self_collision_margin: float = 0.01,
    self_collision_max_points: int | None = 512,
) -> LossBreakdown:
    batched = compute_total_loss_per_sample(
        pred_heatmap=pred_heatmap,
        target_heatmap=target_heatmap,
        sampled_sdf=sampled_sdf,
        joints=joints,
        joint_lower=joint_lower,
        joint_upper=joint_upper,
        joint_prior=joint_prior,
        trans=trans,
        rot6d=rot6d,
        collision_points=collision_points,
        collision_point_link_ids=collision_point_link_ids,
        self_collision_exempt_mask=self_collision_exempt_mask,
        weights=weights,
        touched_weight=touched_weight,
        high_contact_threshold=high_contact_threshold,
        high_contact_weight=high_contact_weight,
        topk_ratio=topk_ratio,
        topk_min_count=topk_min_count,
        topk_weight=topk_weight,
        trans_prior=trans_prior,
        rot6d_prior=rot6d_prior,
        self_collision_margin=self_collision_margin,
        self_collision_max_points=self_collision_max_points,
    )

    return LossBreakdown(
        total=batched.total.mean(),
        contact=batched.contact.mean(),
        penetration=batched.penetration.mean(),
        self_collision=batched.self_collision.mean(),
        joint_limit=batched.joint_limit.mean(),
        joint_prior=batched.joint_prior.mean(),
        pose_prior=batched.pose_prior.mean(),
    )
