from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from utils.contact_math import compute_contact_heatmap
from utils.contactmap_dataset import CanonicalContactSample, GrabContactMapDataset
from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses
from utils.kinematics_module import HandKinematics
from utils.loss_module import (
    BatchedLossBreakdown,
    LossBreakdown,
    LossWeights,
    compute_total_loss,
    compute_total_loss_per_sample,
)
from utils.object_sdf import build_sdf_volume, query_sdf, resolve_grab_mesh_path
from utils.validation import validate_finite_scalar


@dataclass(frozen=True)
class OptimizerConfig:
    urdf_path: Path
    device: str = "cpu"
    steps: int = 10
    learning_rate: float = 3e-2
    gamma: float = 1.0
    tau: float = 3e-2
    sdf_resolution: int = 24
    sdf_padding: float = 5e-3
    object_point_budget: int = 1024
    touched_weight: float = 3.0
    num_candidates: int = 32
    init_clearance: float = 0.02
    init_radial_jitter: float = 0.01
    init_apply_orientation_flip: bool = True
    init_random_seed: int = 0
    self_collision_margin: float = 0.01
    self_collision_max_points: int | None = 512
    loss_weights: LossWeights = LossWeights(
        contact=1.0,
        penetration=1.0,
        self_collision=1.0,
        joint_limit=0.1,
        joint_prior=0.1,
        pose_prior=0.01,
    )
    contact_chunk_size: int = 256


@dataclass(frozen=True)
class OptimizerState:
    trans: torch.Tensor
    rot6d: torch.Tensor
    joints: torch.Tensor


@dataclass(frozen=True)
class OptimizationResult:
    final_state: OptimizerState
    final_loss: LossBreakdown
    best_candidate_index: int
    final_loss_per_candidate: dict[str, list[float]]
    predicted_heatmap: torch.Tensor
    contact_points: torch.Tensor
    collision_points: torch.Tensor
    object_points: torch.Tensor
    target_heatmap: torch.Tensor
    history: list[dict[str, float]]


def optimize_grab_sample(
    sample: CanonicalContactSample,
    config: OptimizerConfig,
) -> OptimizationResult:
    _validate_config(config)

    device = torch.device(config.device)
    dtype = torch.float32
    hand_model = HandKinematics(config.urdf_path).to(device=device, dtype=dtype)

    obj_points_np, obj_normals_np, target_heatmap_np = _subsample_object_points(
        sample,
        budget=config.object_point_budget,
    )

    obj_points_single = torch.from_numpy(obj_points_np).to(dtype=dtype, device=device)
    obj_normals_single = torch.from_numpy(obj_normals_np).to(dtype=dtype, device=device)
    target_heatmap_single = torch.from_numpy(target_heatmap_np).to(dtype=dtype, device=device)

    joint_limits = hand_model.get_joint_limits(device=device, dtype=dtype)
    joints_prior = 0.5 * (joint_limits.lower + joint_limits.upper)
    init_result = sample_initial_hand_poses(
        sample,
        InitSamplingConfig(
            urdf_path=config.urdf_path,
            num_candidates=config.num_candidates,
            clearance=config.init_clearance,
            radial_jitter=config.init_radial_jitter,
            apply_orientation_flip=config.init_apply_orientation_flip,
            random_seed=config.init_random_seed,
            device=config.device,
        ),
    )

    trans = init_result.trans.clone().detach().requires_grad_(True)
    rot6d = init_result.rot6d.clone().detach().requires_grad_(True)
    joints = init_result.joints.clone().detach().requires_grad_(True)

    obj_points = obj_points_single.unsqueeze(0).expand(config.num_candidates, -1, -1)
    obj_normals = obj_normals_single.unsqueeze(0).expand(config.num_candidates, -1, -1)
    target_heatmap = target_heatmap_single.unsqueeze(0).expand(config.num_candidates, -1)

    mesh_path = resolve_grab_mesh_path(sample.metadata["mesh_source"])
    sdf_volume = build_sdf_volume(
        mesh_path,
        resolution=config.sdf_resolution,
        padding=config.sdf_padding,
    )

    optimizer = torch.optim.Adam([trans, rot6d, joints], lr=config.learning_rate)
    history: list[dict[str, float]] = []

    for step in range(config.steps):
        optimizer.zero_grad()

        hand_output = hand_model.forward(trans, rot6d, joints)
        pred_heatmap = compute_contact_heatmap(
            obj_points,
            obj_normals,
            hand_output.contact_points,
            gamma=config.gamma,
            tau=config.tau,
            chunk_size=config.contact_chunk_size,
        )
        sampled_sdf = query_sdf(sdf_volume, hand_output.collision_points)
        batched_loss = compute_total_loss_per_sample(
            pred_heatmap=pred_heatmap,
            target_heatmap=target_heatmap,
            sampled_sdf=sampled_sdf,
            joints=joints,
            joint_lower=joint_limits.lower,
            joint_upper=joint_limits.upper,
            joint_prior=joints_prior,
            trans=trans,
            rot6d=rot6d,
            collision_points=hand_output.collision_points,
            collision_point_link_ids=hand_output.collision_point_link_ids,
            self_collision_exempt_mask=hand_output.self_collision_exempt_mask,
            weights=config.loss_weights,
            touched_weight=config.touched_weight,
            self_collision_margin=config.self_collision_margin,
            self_collision_max_points=config.self_collision_max_points,
        )
        batched_loss.total.mean().backward()
        optimizer.step()

        best_index = int(torch.argmin(batched_loss.total).item())
        history.append(
            {
                "step": float(step),
                "best_candidate_index": float(best_index),
                "total_mean": float(batched_loss.total.mean().item()),
                "contact_mean": float(batched_loss.contact.mean().item()),
                "penetration_mean": float(batched_loss.penetration.mean().item()),
                "self_collision_mean": float(batched_loss.self_collision.mean().item()),
                "joint_limit_mean": float(batched_loss.joint_limit.mean().item()),
                "joint_prior_mean": float(batched_loss.joint_prior.mean().item()),
                "pose_prior_mean": float(batched_loss.pose_prior.mean().item()),
                "best_total": float(batched_loss.total[best_index].item()),
                "best_contact": float(batched_loss.contact[best_index].item()),
                "best_penetration": float(batched_loss.penetration[best_index].item()),
                "best_self_collision": float(batched_loss.self_collision[best_index].item()),
                "best_joint_limit": float(batched_loss.joint_limit[best_index].item()),
                "best_joint_prior": float(batched_loss.joint_prior[best_index].item()),
                "best_pose_prior": float(batched_loss.pose_prior[best_index].item()),
            }
        )

    with torch.no_grad():
        final_hand = hand_model.forward(trans, rot6d, joints)
        final_heatmap = compute_contact_heatmap(
            obj_points,
            obj_normals,
            final_hand.contact_points,
            gamma=config.gamma,
            tau=config.tau,
            chunk_size=config.contact_chunk_size,
        )
        final_sdf = query_sdf(sdf_volume, final_hand.collision_points)
        final_loss_batched = compute_total_loss_per_sample(
            pred_heatmap=final_heatmap,
            target_heatmap=target_heatmap,
            sampled_sdf=final_sdf,
            joints=joints,
            joint_lower=joint_limits.lower,
            joint_upper=joint_limits.upper,
            joint_prior=joints_prior,
            trans=trans,
            rot6d=rot6d,
            collision_points=final_hand.collision_points,
            collision_point_link_ids=final_hand.collision_point_link_ids,
            self_collision_exempt_mask=final_hand.self_collision_exempt_mask,
            weights=config.loss_weights,
            touched_weight=config.touched_weight,
            self_collision_margin=config.self_collision_margin,
            self_collision_max_points=config.self_collision_max_points,
        )
        best_candidate_index = int(torch.argmin(final_loss_batched.total).item())
        final_loss = _select_single_loss(final_loss_batched, best_candidate_index)

    final_state = OptimizerState(
        trans=trans[best_candidate_index : best_candidate_index + 1].detach().clone(),
        rot6d=rot6d[best_candidate_index : best_candidate_index + 1].detach().clone(),
        joints=joints[best_candidate_index : best_candidate_index + 1].detach().clone(),
    )
    return OptimizationResult(
        final_state=final_state,
        final_loss=final_loss,
        best_candidate_index=best_candidate_index,
        final_loss_per_candidate=_loss_breakdown_to_lists(final_loss_batched),
        predicted_heatmap=final_heatmap[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        contact_points=final_hand.contact_points[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        collision_points=final_hand.collision_points[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        object_points=obj_points_single.unsqueeze(0).detach().clone(),
        target_heatmap=target_heatmap_single.unsqueeze(0).detach().clone(),
        history=history,
    )


def load_grab_sample(dataset_root: str | Path, index: int) -> CanonicalContactSample:
    dataset = GrabContactMapDataset(dataset_root)
    return dataset[index]


def _subsample_object_points(
    sample: CanonicalContactSample,
    *,
    budget: int,
) -> tuple[torch.Tensor | object, torch.Tensor | object, torch.Tensor | object]:
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")

    target = sample.target_heatmap
    touched_indices = torch.from_numpy((target > 0.0).nonzero()[0])
    untouched_indices = torch.from_numpy((target <= 0.0).nonzero()[0])

    if touched_indices.numel() >= budget:
        selected = touched_indices[:budget]
    else:
        remaining = budget - touched_indices.numel()
        selected = touched_indices
        if remaining > 0 and untouched_indices.numel() > 0:
            selected = torch.cat([selected, untouched_indices[:remaining]], dim=0)

    selected_np = selected.cpu().numpy()
    return (
        sample.obj_points[selected_np],
        sample.obj_normals[selected_np],
        sample.target_heatmap[selected_np],
    )


def _validate_config(config: OptimizerConfig) -> None:
    if config.steps <= 0:
        raise ValueError(f"steps must be positive, got {config.steps}")
    if config.device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {config.device}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("OptimizerConfig requested device='cuda' but CUDA is not available")
    validate_finite_scalar("learning_rate", config.learning_rate, positive=True)
    validate_finite_scalar("gamma", config.gamma)
    validate_finite_scalar("tau", config.tau, positive=True)
    if config.object_point_budget <= 0:
        raise ValueError(
            f"object_point_budget must be positive, got {config.object_point_budget}"
        )
    if config.contact_chunk_size <= 0:
        raise ValueError(
            f"contact_chunk_size must be positive, got {config.contact_chunk_size}"
        )
    if config.num_candidates <= 0:
        raise ValueError(f"num_candidates must be positive, got {config.num_candidates}")
    validate_finite_scalar("init_clearance", config.init_clearance)
    validate_finite_scalar("init_radial_jitter", config.init_radial_jitter)
    validate_finite_scalar("self_collision_margin", config.self_collision_margin, positive=True)
    if config.init_clearance < 0.0:
        raise ValueError(f"init_clearance must be >= 0, got {config.init_clearance}")
    if config.init_radial_jitter < 0.0:
        raise ValueError(
            f"init_radial_jitter must be >= 0, got {config.init_radial_jitter}"
        )
    if config.self_collision_max_points is not None and config.self_collision_max_points <= 1:
        raise ValueError(
            "self_collision_max_points must be > 1 when provided, got "
            f"{config.self_collision_max_points}"
        )


def _select_single_loss(
    batched_loss: BatchedLossBreakdown,
    index: int,
) -> LossBreakdown:
    return LossBreakdown(
        total=batched_loss.total[index],
        contact=batched_loss.contact[index],
        penetration=batched_loss.penetration[index],
        self_collision=batched_loss.self_collision[index],
        joint_limit=batched_loss.joint_limit[index],
        joint_prior=batched_loss.joint_prior[index],
        pose_prior=batched_loss.pose_prior[index],
    )


def _loss_breakdown_to_lists(
    batched_loss: BatchedLossBreakdown,
) -> dict[str, list[float]]:
    return {
        "total": batched_loss.total.detach().cpu().tolist(),
        "contact": batched_loss.contact.detach().cpu().tolist(),
        "penetration": batched_loss.penetration.detach().cpu().tolist(),
        "self_collision": batched_loss.self_collision.detach().cpu().tolist(),
        "joint_limit": batched_loss.joint_limit.detach().cpu().tolist(),
        "joint_prior": batched_loss.joint_prior.detach().cpu().tolist(),
        "pose_prior": batched_loss.pose_prior.detach().cpu().tolist(),
    }
