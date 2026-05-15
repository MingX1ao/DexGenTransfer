from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from utils.contact import (
    CandidateMetrics,
    CandidateSelectionConfig,
    build_candidate_metrics,
    candidate_metrics_to_lists,
    compute_contact_heatmap,
    compute_contact_metrics_per_sample,
)
from utils.contactmap_dataset import CanonicalContactSample
from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses
from utils.kinematics import HandKinematics, HandKinematicsOutput, JointLimits
from utils.losses import (
    BatchedLossBreakdown,
    LossWeights,
    compute_total_loss_per_sample,
)
from utils.object_sdf import SDFVolume, build_sdf_volume, query_sdf, resolve_grab_mesh_path
from utils.validation import validate_finite_scalar


@dataclass(frozen=True)
class ContactObjectiveConfig:
    touched_weight: float = 3.0
    high_contact_threshold: float = 0.5
    high_contact_weight: float = 4.0
    topk_ratio: float = 0.05
    topk_min_count: int = 32
    topk_weight: float = 4.0


@dataclass(frozen=True)
class OptimizerConfig:
    urdf_path: Path
    grab_mesh_root: Path = Path("data/contactmap/GRAB")
    device: str = "cpu"
    steps: int = 10
    learning_rate: float = 3e-2
    gamma: float = 1.0
    tau: float = 3e-2
    sdf_resolution: int = 24
    sdf_padding: float = 5e-3
    object_point_budget: int = 1024
    num_candidates: int = 32
    init_joint_seed_labels: tuple[str, ...] = (
        "relaxed-open",
        "half-closed",
        "pinch-like",
    )
    init_clearance: float = 0.02
    init_num_surface_anchors: int = 6
    init_min_anchor_separation: float = 0.03
    init_radial_jitter: float = 0.01
    init_apply_orientation_flip: bool = False
    init_min_object_clearance: float = 2e-3
    init_max_object_clearance_refinement_steps: int = 64
    init_random_seed: int = 0
    self_collision_margin: float = 0.01
    self_collision_max_points: int | None = 512
    loss_weights: LossWeights = LossWeights()
    contact_objective: ContactObjectiveConfig = ContactObjectiveConfig()
    candidate_selection: CandidateSelectionConfig = CandidateSelectionConfig()
    contact_chunk_size: int = 256


@dataclass(frozen=True)
class OptimizerState:
    trans: torch.Tensor
    rot6d: torch.Tensor
    joints: torch.Tensor


@dataclass(frozen=True)
class OptimizationResult:
    final_state: OptimizerState
    best_candidate_index: int
    final_loss_per_candidate: dict[str, list[float]]
    final_metrics_per_candidate: dict[str, list[float]]
    predicted_heatmap: torch.Tensor
    contact_points: torch.Tensor
    collision_points: torch.Tensor
    object_points: torch.Tensor
    target_heatmap: torch.Tensor
    joint_seed_labels: tuple[str, ...]
    best_joint_seed_label: str
    history: list[dict[str, float]]


@dataclass(frozen=True)
class _ObjectBatch:
    obj_points: torch.Tensor
    obj_normals: torch.Tensor
    target_heatmap: torch.Tensor


@dataclass(frozen=True)
class _OptimizationContext:
    config: OptimizerConfig
    hand_model: HandKinematics
    sdf_volume: SDFVolume
    joint_limits: JointLimits
    joints_prior: torch.Tensor
    trans_prior: torch.Tensor
    rot6d_prior: torch.Tensor
    object_batch: _ObjectBatch


@dataclass(frozen=True)
class _CandidateEvaluation:
    hand_output: HandKinematicsOutput
    pred_heatmap: torch.Tensor
    sampled_sdf: torch.Tensor
    loss: BatchedLossBreakdown
    metrics: CandidateMetrics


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
    mesh_path = resolve_grab_mesh_path(
        sample.metadata["mesh_source"],
        grab_root=config.grab_mesh_root,
    )
    sdf_volume = build_sdf_volume(
        mesh_path,
        resolution=config.sdf_resolution,
        padding=config.sdf_padding,
    )
    init_result = sample_initial_hand_poses(
        sample,
        InitSamplingConfig(
            urdf_path=config.urdf_path,
            num_candidates=config.num_candidates,
            joint_seed_labels=config.init_joint_seed_labels,
            clearance=config.init_clearance,
            num_surface_anchors=config.init_num_surface_anchors,
            min_anchor_separation=config.init_min_anchor_separation,
            radial_jitter=config.init_radial_jitter,
            apply_orientation_flip=config.init_apply_orientation_flip,
            grab_mesh_root=config.grab_mesh_root,
            sdf_resolution=config.sdf_resolution,
            sdf_padding=config.sdf_padding,
            min_object_clearance=config.init_min_object_clearance,
            max_object_clearance_refinement_steps=(
                config.init_max_object_clearance_refinement_steps
            ),
            random_seed=config.init_random_seed,
            device=config.device,
        ),
        sdf_volume=sdf_volume,
    )

    trans = init_result.trans.clone().detach().requires_grad_(True)
    rot6d = init_result.rot6d.clone().detach().requires_grad_(True)
    joints = init_result.joints.clone().detach().requires_grad_(True)

    object_batch = _ObjectBatch(
        obj_points=obj_points_single.unsqueeze(0).expand(config.num_candidates, -1, -1),
        obj_normals=obj_normals_single.unsqueeze(0).expand(config.num_candidates, -1, -1),
        target_heatmap=target_heatmap_single.unsqueeze(0).expand(config.num_candidates, -1),
    )
    context = _OptimizationContext(
        config=config,
        hand_model=hand_model,
        sdf_volume=sdf_volume,
        joint_limits=joint_limits,
        joints_prior=joints_prior,
        trans_prior=init_result.trans.detach().clone(),
        rot6d_prior=init_result.rot6d.detach().clone(),
        object_batch=object_batch,
    )

    optimizer = torch.optim.Adam([trans, rot6d, joints], lr=config.learning_rate)
    history: list[dict[str, float]] = []

    for step in range(config.steps):
        optimizer.zero_grad()

        step_eval = _evaluate_candidates(context, trans=trans, rot6d=rot6d, joints=joints)
        step_eval.loss.total.mean().backward()
        optimizer.step()
        history.append(_build_history_row(step, step_eval))

    with torch.no_grad():
        final_eval = _evaluate_candidates(context, trans=trans, rot6d=rot6d, joints=joints)
        best_candidate_index = int(torch.argmin(final_eval.metrics.selection_score).item())

    final_state = OptimizerState(
        trans=trans[best_candidate_index : best_candidate_index + 1].detach().clone(),
        rot6d=rot6d[best_candidate_index : best_candidate_index + 1].detach().clone(),
        joints=joints[best_candidate_index : best_candidate_index + 1].detach().clone(),
    )
    return OptimizationResult(
        final_state=final_state,
        best_candidate_index=best_candidate_index,
        final_loss_per_candidate=_loss_breakdown_to_lists(final_eval.loss),
        final_metrics_per_candidate=candidate_metrics_to_lists(final_eval.metrics),
        predicted_heatmap=final_eval.pred_heatmap[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        contact_points=final_eval.hand_output.contact_points[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        collision_points=final_eval.hand_output.collision_points[
            best_candidate_index : best_candidate_index + 1
        ].detach().clone(),
        object_points=obj_points_single.unsqueeze(0).detach().clone(),
        target_heatmap=target_heatmap_single.unsqueeze(0).detach().clone(),
        joint_seed_labels=init_result.joint_seed_labels,
        best_joint_seed_label=init_result.joint_seed_labels[
            int(init_result.joint_seed_index_per_candidate[best_candidate_index].item())
        ],
        history=history,
    )


def _evaluate_candidates(
    context: _OptimizationContext,
    *,
    trans: torch.Tensor,
    rot6d: torch.Tensor,
    joints: torch.Tensor,
) -> _CandidateEvaluation:
    config = context.config
    hand_output = context.hand_model.forward(trans, rot6d, joints)
    pred_heatmap = compute_contact_heatmap(
        context.object_batch.obj_points,
        context.object_batch.obj_normals,
        hand_output.contact_points,
        gamma=config.gamma,
        tau=config.tau,
        chunk_size=config.contact_chunk_size,
    )
    sampled_sdf = query_sdf(context.sdf_volume, hand_output.collision_points)
    loss = compute_total_loss_per_sample(
        pred_heatmap=pred_heatmap,
        target_heatmap=context.object_batch.target_heatmap,
        sampled_sdf=sampled_sdf,
        joints=joints,
        joint_lower=context.joint_limits.lower,
        joint_upper=context.joint_limits.upper,
        joint_prior=context.joints_prior,
        trans=trans,
        rot6d=rot6d,
        trans_prior=context.trans_prior,
        rot6d_prior=context.rot6d_prior,
        collision_points=hand_output.collision_points,
        collision_point_link_ids=hand_output.collision_point_link_ids,
        self_collision_exempt_mask=hand_output.self_collision_exempt_mask,
        weights=config.loss_weights,
        touched_weight=config.contact_objective.touched_weight,
        high_contact_threshold=config.contact_objective.high_contact_threshold,
        high_contact_weight=config.contact_objective.high_contact_weight,
        topk_ratio=config.contact_objective.topk_ratio,
        topk_min_count=config.contact_objective.topk_min_count,
        topk_weight=config.contact_objective.topk_weight,
        self_collision_margin=config.self_collision_margin,
        self_collision_max_points=config.self_collision_max_points,
    )
    contact_metrics = compute_contact_metrics_per_sample(
        pred_heatmap,
        context.object_batch.target_heatmap,
        topk_ratio=config.contact_objective.topk_ratio,
        topk_min_count=config.contact_objective.topk_min_count,
        high_contact_threshold=config.contact_objective.high_contact_threshold,
    )
    candidate_metrics = build_candidate_metrics(
        contact_metrics=contact_metrics,
        sampled_sdf=sampled_sdf,
        self_collision=loss.self_collision,
        joint_limit=loss.joint_limit,
        total_loss=loss.total,
        selection=config.candidate_selection,
    )
    return _CandidateEvaluation(
        hand_output=hand_output,
        pred_heatmap=pred_heatmap,
        sampled_sdf=sampled_sdf,
        loss=loss,
        metrics=candidate_metrics,
    )


def _build_history_row(step: int, evaluation: _CandidateEvaluation) -> dict[str, float]:
    loss = evaluation.loss
    metrics = evaluation.metrics
    best_index = int(torch.argmin(metrics.selection_score).item())
    return {
        "step": float(step),
        "best_candidate_index": float(best_index),
        "total_mean": float(loss.total.mean().item()),
        "contact_mean": float(loss.contact.mean().item()),
        "penetration_mean": float(loss.penetration.mean().item()),
        "self_collision_mean": float(loss.self_collision.mean().item()),
        "joint_limit_mean": float(loss.joint_limit.mean().item()),
        "joint_prior_mean": float(loss.joint_prior.mean().item()),
        "pose_prior_mean": float(loss.pose_prior.mean().item()),
        "best_total": float(loss.total[best_index].item()),
        "best_contact": float(loss.contact[best_index].item()),
        "best_penetration": float(loss.penetration[best_index].item()),
        "best_self_collision": float(loss.self_collision[best_index].item()),
        "best_joint_limit": float(loss.joint_limit[best_index].item()),
        "best_joint_prior": float(loss.joint_prior[best_index].item()),
        "best_pose_prior": float(loss.pose_prior[best_index].item()),
        "best_contact_mse_touched": float(metrics.contact_mse_touched[best_index].item()),
        "best_topk_overlap": float(metrics.topk_overlap[best_index].item()),
        "best_high_contact_recall": float(metrics.high_contact_recall[best_index].item()),
        "best_selection_score": float(metrics.selection_score[best_index].item()),
    }


def _subsample_object_points(
    sample: CanonicalContactSample,
    *,
    budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")

    target = sample.target_heatmap
    touched_indices = np.flatnonzero(target > 0.0)
    untouched_indices = np.flatnonzero(target <= 0.0)

    if touched_indices.size >= budget:
        ranked = touched_indices[np.argsort(target[touched_indices])[::-1]]
        selected = ranked[:budget]
    else:
        selected = touched_indices
        remaining = budget - touched_indices.size
        if remaining > 0 and untouched_indices.size > 0:
            selected = np.concatenate([selected, _linspace_take(untouched_indices, remaining)])
    return (
        sample.obj_points[selected],
        sample.obj_normals[selected],
        sample.target_heatmap[selected],
    )


def _linspace_take(indices: np.ndarray, count: int) -> np.ndarray:
    if count >= indices.size:
        return indices
    positions = np.linspace(0, indices.size - 1, num=count, dtype=np.int64)
    return indices[positions]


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
    if config.init_num_surface_anchors <= 0:
        raise ValueError(
            "init_num_surface_anchors must be positive, got "
            f"{config.init_num_surface_anchors}"
        )
    if not config.init_joint_seed_labels:
        raise ValueError("init_joint_seed_labels must contain at least one label")
    validate_finite_scalar("init_clearance", config.init_clearance)
    validate_finite_scalar("init_radial_jitter", config.init_radial_jitter)
    validate_finite_scalar("init_min_anchor_separation", config.init_min_anchor_separation)
    validate_finite_scalar("init_min_object_clearance", config.init_min_object_clearance)
    validate_finite_scalar("self_collision_margin", config.self_collision_margin, positive=True)
    validate_finite_scalar(
        "contact_objective.touched_weight",
        config.contact_objective.touched_weight,
    )
    validate_finite_scalar(
        "contact_objective.high_contact_threshold",
        config.contact_objective.high_contact_threshold,
    )
    validate_finite_scalar(
        "contact_objective.high_contact_weight",
        config.contact_objective.high_contact_weight,
    )
    validate_finite_scalar(
        "contact_objective.topk_ratio",
        config.contact_objective.topk_ratio,
    )
    validate_finite_scalar(
        "contact_objective.topk_weight",
        config.contact_objective.topk_weight,
    )
    validate_finite_scalar(
        "candidate_selection.contact_mse_touched_weight",
        config.candidate_selection.contact_mse_touched_weight,
    )
    validate_finite_scalar(
        "candidate_selection.high_contact_recall_weight",
        config.candidate_selection.high_contact_recall_weight,
    )
    validate_finite_scalar(
        "candidate_selection.topk_overlap_weight",
        config.candidate_selection.topk_overlap_weight,
    )
    validate_finite_scalar(
        "candidate_selection.penetration_weight",
        config.candidate_selection.penetration_weight,
    )
    validate_finite_scalar(
        "candidate_selection.self_collision_weight",
        config.candidate_selection.self_collision_weight,
    )
    validate_finite_scalar(
        "candidate_selection.joint_limit_weight",
        config.candidate_selection.joint_limit_weight,
    )
    validate_finite_scalar(
        "candidate_selection.total_loss_weight",
        config.candidate_selection.total_loss_weight,
    )
    if config.init_clearance < 0.0:
        raise ValueError(f"init_clearance must be >= 0, got {config.init_clearance}")
    if config.init_radial_jitter < 0.0:
        raise ValueError(
            f"init_radial_jitter must be >= 0, got {config.init_radial_jitter}"
        )
    if config.init_min_anchor_separation < 0.0:
        raise ValueError(
            "init_min_anchor_separation must be >= 0, got "
            f"{config.init_min_anchor_separation}"
        )
    if config.init_min_object_clearance < 0.0:
        raise ValueError(
            "init_min_object_clearance must be >= 0, got "
            f"{config.init_min_object_clearance}"
        )
    if config.init_max_object_clearance_refinement_steps <= 0:
        raise ValueError(
            "init_max_object_clearance_refinement_steps must be positive, got "
            f"{config.init_max_object_clearance_refinement_steps}"
        )
    if config.contact_objective.touched_weight < 1.0:
        raise ValueError(
            "contact_objective.touched_weight must be >= 1.0, got "
            f"{config.contact_objective.touched_weight}"
        )
    if not 0.0 <= config.contact_objective.high_contact_threshold <= 1.0:
        raise ValueError(
            "contact_objective.high_contact_threshold must be within [0, 1], got "
            f"{config.contact_objective.high_contact_threshold}"
        )
    if config.contact_objective.high_contact_weight < 1.0:
        raise ValueError(
            "contact_objective.high_contact_weight must be >= 1.0, got "
            f"{config.contact_objective.high_contact_weight}"
        )
    if not 0.0 < config.contact_objective.topk_ratio <= 1.0:
        raise ValueError(
            "contact_objective.topk_ratio must be within (0, 1], got "
            f"{config.contact_objective.topk_ratio}"
        )
    if config.contact_objective.topk_min_count <= 0:
        raise ValueError(
            "contact_objective.topk_min_count must be positive, got "
            f"{config.contact_objective.topk_min_count}"
        )
    if config.contact_objective.topk_weight < 1.0:
        raise ValueError(
            "contact_objective.topk_weight must be >= 1.0, got "
            f"{config.contact_objective.topk_weight}"
        )
    if config.self_collision_max_points is not None and config.self_collision_max_points <= 1:
        raise ValueError(
            "self_collision_max_points must be > 1 when provided, got "
            f"{config.self_collision_max_points}"
        )
    selection_weights = {
        "contact_mse_touched_weight": config.candidate_selection.contact_mse_touched_weight,
        "high_contact_recall_weight": config.candidate_selection.high_contact_recall_weight,
        "topk_overlap_weight": config.candidate_selection.topk_overlap_weight,
        "penetration_weight": config.candidate_selection.penetration_weight,
        "self_collision_weight": config.candidate_selection.self_collision_weight,
        "joint_limit_weight": config.candidate_selection.joint_limit_weight,
        "total_loss_weight": config.candidate_selection.total_loss_weight,
    }
    for name, value in selection_weights.items():
        if value < 0.0:
            raise ValueError(f"candidate_selection.{name} must be >= 0, got {value}")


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
