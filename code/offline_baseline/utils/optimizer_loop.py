from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from utils.contact_math import compute_contact_heatmap
from utils.contactmap_dataset import CanonicalContactSample, GrabContactMapDataset
from utils.kinematics_module import HandKinematics
from utils.loss_module import LossBreakdown, LossWeights, compute_total_loss
from utils.object_sdf import build_sdf_volume, query_sdf, resolve_grab_mesh_path
from utils.validation import validate_finite_scalar


@dataclass(frozen=True)
class OptimizerConfig:
    urdf_path: Path
    device: str = "cpu"
    steps: int = 10
    learning_rate: float = 1e-2
    gamma: float = 5.0
    tau: float = 1e-2
    sdf_resolution: int = 24
    sdf_padding: float = 5e-3
    object_point_budget: int = 1024
    touched_weight: float = 3.0
    loss_weights: LossWeights = LossWeights(
        contact=1.0,
        penetration=1.0,
        joint_limit=0.1,
        joint_prior=0.01,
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

    obj_points = torch.from_numpy(obj_points_np).unsqueeze(0).to(dtype=dtype, device=device)
    obj_normals = torch.from_numpy(obj_normals_np).unsqueeze(0).to(dtype=dtype, device=device)
    target_heatmap = (
        torch.from_numpy(target_heatmap_np).unsqueeze(0).to(dtype=dtype, device=device)
    )

    joint_limits = hand_model.get_joint_limits(device=device, dtype=dtype)
    joints_prior = 0.5 * (joint_limits.lower + joint_limits.upper)

    trans = torch.tensor([[0.0, 0.0, 0.25]], dtype=dtype, device=device, requires_grad=True)
    rot6d = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    joints = joints_prior.unsqueeze(0).clone().detach().requires_grad_(True)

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
        loss = compute_total_loss(
            pred_heatmap=pred_heatmap,
            target_heatmap=target_heatmap,
            sampled_sdf=sampled_sdf,
            joints=joints,
            joint_lower=joint_limits.lower,
            joint_upper=joint_limits.upper,
            joint_prior=joints_prior,
            trans=trans,
            rot6d=rot6d,
            weights=config.loss_weights,
            touched_weight=config.touched_weight,
        )
        loss.total.backward()
        optimizer.step()

        history.append(
            {
                "step": float(step),
                "total": float(loss.total.item()),
                "contact": float(loss.contact.item()),
                "penetration": float(loss.penetration.item()),
                "joint_limit": float(loss.joint_limit.item()),
                "joint_prior": float(loss.joint_prior.item()),
                "pose_prior": float(loss.pose_prior.item()),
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
        final_loss = compute_total_loss(
            pred_heatmap=final_heatmap,
            target_heatmap=target_heatmap,
            sampled_sdf=final_sdf,
            joints=joints,
            joint_lower=joint_limits.lower,
            joint_upper=joint_limits.upper,
            joint_prior=joints_prior,
            trans=trans,
            rot6d=rot6d,
            weights=config.loss_weights,
            touched_weight=config.touched_weight,
        )

    final_state = OptimizerState(
        trans=trans.detach().clone(),
        rot6d=rot6d.detach().clone(),
        joints=joints.detach().clone(),
    )
    return OptimizationResult(
        final_state=final_state,
        final_loss=final_loss,
        predicted_heatmap=final_heatmap.detach().clone(),
        contact_points=final_hand.contact_points.detach().clone(),
        collision_points=final_hand.collision_points.detach().clone(),
        object_points=obj_points.detach().clone(),
        target_heatmap=target_heatmap.detach().clone(),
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
