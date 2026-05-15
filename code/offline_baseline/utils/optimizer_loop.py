from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from utils.contact_math import compute_contact_heatmap
from utils.contact_metrics import compute_contact_metrics_per_sample
from utils.contactmap_dataset import CanonicalContactSample, GrabContactMapDataset
from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses
from utils.kinematics_module import HandKinematics
from utils.loss_module import (
    BatchedLossBreakdown,
    LossWeights,
    compute_total_loss_per_sample,
)
from utils.optimizer_metrics import (
    CandidateMetrics,
    CandidateSelectionConfig,
    build_candidate_metrics,
    candidate_metrics_to_lists,
)
from utils.object_sdf import build_sdf_volume, query_sdf, resolve_grab_mesh_path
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
            joint_seed_labels=config.init_joint_seed_labels,
            clearance=config.init_clearance,
            num_surface_anchors=config.init_num_surface_anchors,
            min_anchor_separation=config.init_min_anchor_separation,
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
            touched_weight=config.contact_objective.touched_weight,
            high_contact_threshold=config.contact_objective.high_contact_threshold,
            high_contact_weight=config.contact_objective.high_contact_weight,
            topk_ratio=config.contact_objective.topk_ratio,
            topk_min_count=config.contact_objective.topk_min_count,
            topk_weight=config.contact_objective.topk_weight,
            self_collision_margin=config.self_collision_margin,
            self_collision_max_points=config.self_collision_max_points,
        )
        batched_loss.total.mean().backward()
        optimizer.step()

        step_contact_metrics = compute_contact_metrics_per_sample(
            pred_heatmap,
            target_heatmap,
            topk_ratio=config.contact_objective.topk_ratio,
            topk_min_count=config.contact_objective.topk_min_count,
            high_contact_threshold=config.contact_objective.high_contact_threshold,
        )
        step_candidate_metrics = build_candidate_metrics(
            contact_metrics=step_contact_metrics,
            sampled_sdf=sampled_sdf,
            self_collision=batched_loss.self_collision,
            joint_limit=batched_loss.joint_limit,
            total_loss=batched_loss.total,
            selection=config.candidate_selection,
        )
        best_index = int(torch.argmin(step_candidate_metrics.selection_score).item())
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
                "best_contact_mse_touched": float(
                    step_candidate_metrics.contact_mse_touched[best_index].item()
                ),
                "best_topk_overlap": float(
                    step_candidate_metrics.topk_overlap[best_index].item()
                ),
                "best_high_contact_recall": float(
                    step_candidate_metrics.high_contact_recall[best_index].item()
                ),
                "best_selection_score": float(
                    step_candidate_metrics.selection_score[best_index].item()
                ),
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
            touched_weight=config.contact_objective.touched_weight,
            high_contact_threshold=config.contact_objective.high_contact_threshold,
            high_contact_weight=config.contact_objective.high_contact_weight,
            topk_ratio=config.contact_objective.topk_ratio,
            topk_min_count=config.contact_objective.topk_min_count,
            topk_weight=config.contact_objective.topk_weight,
            self_collision_margin=config.self_collision_margin,
            self_collision_max_points=config.self_collision_max_points,
        )
        final_contact_metrics = compute_contact_metrics_per_sample(
            final_heatmap,
            target_heatmap,
            topk_ratio=config.contact_objective.topk_ratio,
            topk_min_count=config.contact_objective.topk_min_count,
            high_contact_threshold=config.contact_objective.high_contact_threshold,
        )
        final_candidate_metrics = build_candidate_metrics(
            contact_metrics=final_contact_metrics,
            sampled_sdf=final_sdf,
            self_collision=final_loss_batched.self_collision,
            joint_limit=final_loss_batched.joint_limit,
            total_loss=final_loss_batched.total,
            selection=config.candidate_selection,
        )
        best_candidate_index = int(torch.argmin(final_candidate_metrics.selection_score).item())

    final_state = OptimizerState(
        trans=trans[best_candidate_index : best_candidate_index + 1].detach().clone(),
        rot6d=rot6d[best_candidate_index : best_candidate_index + 1].detach().clone(),
        joints=joints[best_candidate_index : best_candidate_index + 1].detach().clone(),
    )
    return OptimizationResult(
        final_state=final_state,
        best_candidate_index=best_candidate_index,
        final_loss_per_candidate=_loss_breakdown_to_lists(final_loss_batched),
        final_metrics_per_candidate=candidate_metrics_to_lists(final_candidate_metrics),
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
        joint_seed_labels=init_result.joint_seed_labels,
        best_joint_seed_label=init_result.joint_seed_labels[
            int(init_result.joint_seed_index_per_candidate[best_candidate_index].item())
        ],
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
