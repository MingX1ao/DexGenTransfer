from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from utils.kinematics import HandKinematics


def write_init_candidates_npz(path: Path, result) -> None:
    np.savez(
        path,
        trans=result.trans.cpu().numpy(),
        rot6d=result.rot6d.cpu().numpy(),
        joints=result.joints.cpu().numpy(),
        joint_seed_index_per_candidate=result.joint_seed_index_per_candidate.cpu().numpy(),
        candidate_object_clearance=result.candidate_object_clearance.cpu().numpy(),
        candidate_clearance_adjustment=result.candidate_clearance_adjustment.cpu().numpy(),
        object_center=result.object_center.cpu().numpy(),
        object_radius=np.array(result.object_radius, dtype=np.float32),
        palm_length=np.array(result.palm_length, dtype=np.float32),
        sampling_radius=np.array(result.sampling_radius, dtype=np.float32),
    )


def write_init_preview_scene(
    path: Path,
    *,
    sample,
    urdf_path: Path,
    result,
    device: str,
) -> None:
    hand_model = HandKinematics(urdf_path).to(
        device=torch.device(device),
        dtype=torch.float32,
    )
    hand_output = hand_model.forward(result.trans, result.rot6d, result.joints)

    object_points = sample.obj_points.astype(np.float32)
    object_colors = np.tile(
        np.array([[160, 160, 160, 255]], dtype=np.uint8),
        (object_points.shape[0], 1),
    )
    collision_points = hand_output.collision_points.cpu().numpy().reshape(-1, 3).astype(np.float32)
    contact_points = hand_output.contact_points.cpu().numpy().reshape(-1, 3).astype(np.float32)
    collision_only_points = _subtract_contact_points(collision_points, contact_points)
    collision_colors = np.tile(
        np.array([[30, 144, 255, 255]], dtype=np.uint8),
        (collision_only_points.shape[0], 1),
    )
    contact_colors = np.tile(
        np.array([[0, 200, 0, 255]], dtype=np.uint8),
        (contact_points.shape[0], 1),
    )
    scene_points = np.concatenate([object_points, collision_only_points, contact_points], axis=0)
    scene_colors = np.concatenate([object_colors, collision_colors, contact_colors], axis=0)
    _write_point_cloud(path, vertices=scene_points, colors=scene_colors)


def write_init_metadata(
    path: Path,
    *,
    sample,
    args,
    config,
    result,
) -> None:
    payload = {
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "sequence_path": sample.metadata["sequence_path"],
        "mesh_source": sample.metadata["mesh_source"],
        "grab_root": str(args.grab_root),
        "urdf_path": str(args.urdf_path),
        "num_candidates": config.num_candidates,
        "joint_seed_labels": list(config.joint_seed_labels),
        "num_surface_anchors": config.num_surface_anchors,
        "min_anchor_separation": config.min_anchor_separation,
        "tangential_rotation_deg": list(config.tangential_rotation_deg),
        "clearance": config.clearance,
        "radial_jitter": config.radial_jitter,
        "apply_orientation_flip": config.apply_orientation_flip,
        "grab_mesh_root": str(config.grab_mesh_root),
        "sdf_resolution": config.sdf_resolution,
        "sdf_padding": config.sdf_padding,
        "min_object_clearance": config.min_object_clearance,
        "max_object_clearance_refinement_steps": config.max_object_clearance_refinement_steps,
        "random_seed": config.random_seed,
        "device": config.device,
        "object_radius": result.object_radius,
        "palm_length": result.palm_length,
        "sampling_radius": result.sampling_radius,
        "candidate_anchor_scores": result.candidate_anchor_scores.cpu().tolist(),
        "candidate_anchor_indices": result.candidate_anchor_indices.cpu().tolist(),
        "candidate_object_clearance": result.candidate_object_clearance.cpu().tolist(),
        "candidate_clearance_adjustment": result.candidate_clearance_adjustment.cpu().tolist(),
        "visualization_notes": {
            "object_points": "Gray points show object geometry only. No target heatmap is used in this sampler.",
            "hand_collision_points": "Blue points show collision-only hand surface points from sampled initial poses.",
            "hand_contact_points": "Green points show contact-capable hand surface points from sampled initial poses.",
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_optimization_raw_data(path: Path, sample, result) -> None:
    np.savez(
        path,
        trans=result.final_state.trans.cpu().numpy(),
        rot6d=result.final_state.rot6d.cpu().numpy(),
        joints=result.final_state.joints.cpu().numpy(),
        object_points_sampled=result.object_points.cpu().numpy(),
        target_heatmap_sampled=result.target_heatmap.cpu().numpy(),
        predicted_heatmap_sampled=result.predicted_heatmap.cpu().numpy(),
        prediction_error_sampled=(
            result.predicted_heatmap.cpu().numpy() - result.target_heatmap.cpu().numpy()
        ),
        object_points_full=sample.obj_points,
        target_heatmap_full=sample.target_heatmap,
        hand_contact_points=result.contact_points.cpu().numpy(),
        hand_collision_points=result.collision_points.cpu().numpy(),
    )


def write_optimization_scene_point_cloud(path: Path, sample, result) -> None:
    object_points = sample.obj_points.astype(np.float32)
    contact_points = result.contact_points[0].cpu().numpy().astype(np.float32)
    collision_points = result.collision_points[0].cpu().numpy().astype(np.float32)
    collision_only_points = _subtract_contact_points(collision_points, contact_points)

    object_colors = _heatmap_to_rgba(sample.target_heatmap)
    contact_colors = np.tile(
        np.array([[0, 200, 0, 255]], dtype=np.uint8),
        (contact_points.shape[0], 1),
    )
    collision_colors = np.tile(
        np.array([[30, 144, 255, 255]], dtype=np.uint8),
        (collision_only_points.shape[0], 1),
    )

    scene_points = np.concatenate([object_points, collision_only_points, contact_points], axis=0)
    scene_colors = np.concatenate([object_colors, collision_colors, contact_colors], axis=0)
    _write_point_cloud(path, vertices=scene_points, colors=scene_colors)


def write_optimization_metadata(
    path: Path,
    *,
    sample,
    args,
    config,
    result,
) -> None:
    final_metrics = {
        key: values[result.best_candidate_index]
        for key, values in result.final_metrics_per_candidate.items()
    }
    payload = {
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "sequence_path": sample.metadata["sequence_path"],
        "mesh_source": sample.metadata["mesh_source"],
        "grab_root": str(args.grab_root),
        "grab_mesh_root": str(config.grab_mesh_root),
        "urdf_path": str(args.urdf_path),
        "steps": config.steps,
        "device": config.device,
        "learning_rate": config.learning_rate,
        "gamma": config.gamma,
        "tau": config.tau,
        "num_candidates": config.num_candidates,
        "init_joint_seed_labels": list(config.init_joint_seed_labels),
        "best_joint_seed_label": result.best_joint_seed_label,
        "init_clearance": config.init_clearance,
        "init_num_surface_anchors": config.init_num_surface_anchors,
        "init_min_anchor_separation": config.init_min_anchor_separation,
        "init_radial_jitter": config.init_radial_jitter,
        "init_apply_orientation_flip": config.init_apply_orientation_flip,
        "init_min_object_clearance": config.init_min_object_clearance,
        "init_max_object_clearance_refinement_steps": (
            config.init_max_object_clearance_refinement_steps
        ),
        "init_random_seed": config.init_random_seed,
        "self_collision_margin": config.self_collision_margin,
        "self_collision_max_points": config.self_collision_max_points,
        "loss_weights": {
            "contact": config.loss_weights.contact,
            "penetration": config.loss_weights.penetration,
            "self_collision": config.loss_weights.self_collision,
            "joint_limit": config.loss_weights.joint_limit,
            "joint_prior": config.loss_weights.joint_prior,
            "pose_prior": config.loss_weights.pose_prior,
        },
        "contact_objective": {
            "touched_weight": config.contact_objective.touched_weight,
            "high_contact_threshold": config.contact_objective.high_contact_threshold,
            "high_contact_weight": config.contact_objective.high_contact_weight,
            "topk_ratio": config.contact_objective.topk_ratio,
            "topk_min_count": config.contact_objective.topk_min_count,
            "topk_weight": config.contact_objective.topk_weight,
        },
        "candidate_selection": {
            "contact_mse_touched_weight": config.candidate_selection.contact_mse_touched_weight,
            "high_contact_recall_weight": config.candidate_selection.high_contact_recall_weight,
            "topk_overlap_weight": config.candidate_selection.topk_overlap_weight,
            "penetration_weight": config.candidate_selection.penetration_weight,
            "self_collision_weight": config.candidate_selection.self_collision_weight,
            "joint_limit_weight": config.candidate_selection.joint_limit_weight,
            "total_loss_weight": config.candidate_selection.total_loss_weight,
        },
        "object_point_budget": config.object_point_budget,
        "contact_chunk_size": config.contact_chunk_size,
        "sdf_resolution": config.sdf_resolution,
        "visualization_exports": {
            "scene_points": "scene_points.ply",
        },
        "visualization_notes": {
            "object_points": "Scene object points are colored by GRAB ground-truth contact_frequency for reference.",
            "hand_collision_points": "Blue points show the broad hand surface used for SDF penetration queries.",
            "hand_contact_points": "Green points show the filtered contact-capable hand surface used for contact matching.",
        },
        "final_metrics": final_metrics,
        "multi_start": {
            "num_candidates": config.num_candidates,
            "best_candidate_index": result.best_candidate_index,
            "best_joint_seed_label": result.best_joint_seed_label,
            "final_loss_per_candidate": result.final_loss_per_candidate,
            "final_metrics_per_candidate": result.final_metrics_per_candidate,
        },
        "history": result.history,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _heatmap_to_rgba(heatmap: np.ndarray) -> np.ndarray:
    clipped = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    red = np.round(255.0 * clipped).astype(np.uint8)
    green = np.round(180.0 * clipped).astype(np.uint8)
    blue = np.round(255.0 * (1.0 - clipped)).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    return np.stack([red, green, blue, alpha], axis=1)


def _subtract_contact_points(
    collision_points: np.ndarray,
    contact_points: np.ndarray,
) -> np.ndarray:
    if collision_points.ndim != 2 or collision_points.shape[1] != 3:
        raise ValueError(
            f"collision_points must have shape (N, 3), got {collision_points.shape}"
        )
    if contact_points.ndim != 2 or contact_points.shape[1] != 3:
        raise ValueError(f"contact_points must have shape (K, 3), got {contact_points.shape}")

    collision_keys = np.round(collision_points, decimals=7)
    contact_keys = np.round(contact_points, decimals=7)
    collision_view = np.ascontiguousarray(collision_keys).view(
        np.dtype((np.void, collision_keys.dtype.itemsize * collision_keys.shape[1]))
    ).reshape(-1)
    contact_view = np.ascontiguousarray(contact_keys).view(
        np.dtype((np.void, contact_keys.dtype.itemsize * contact_keys.shape[1]))
    ).reshape(-1)
    keep_mask = ~np.isin(collision_view, contact_view)
    return collision_points[keep_mask]


def _write_point_cloud(
    path: Path,
    *,
    vertices: np.ndarray,
    colors: np.ndarray,
) -> None:
    cloud = trimesh.points.PointCloud(vertices=vertices, colors=colors)
    cloud.export(path)
