from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from utils.export_utils import heatmap_to_rgba, subtract_contact_points, write_point_cloud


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
    collision_only_points = subtract_contact_points(collision_points, contact_points)

    object_colors = heatmap_to_rgba(sample.target_heatmap)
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
    write_point_cloud(path, vertices=scene_points, colors=scene_colors)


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
