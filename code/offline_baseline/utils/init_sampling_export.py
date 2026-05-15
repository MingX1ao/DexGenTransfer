from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from utils.export_utils import subtract_contact_points, write_point_cloud
from utils.kinematics_module import HandKinematics


def write_init_candidates_npz(path: Path, result) -> None:
    np.savez(
        path,
        trans=result.trans.cpu().numpy(),
        rot6d=result.rot6d.cpu().numpy(),
        joints=result.joints.cpu().numpy(),
        joint_seed_index_per_candidate=result.joint_seed_index_per_candidate.cpu().numpy(),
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
    collision_only_points = subtract_contact_points(collision_points, contact_points)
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
    write_point_cloud(path, vertices=scene_points, colors=scene_colors)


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
        "random_seed": config.random_seed,
        "device": config.device,
        "object_radius": result.object_radius,
        "palm_length": result.palm_length,
        "sampling_radius": result.sampling_radius,
        "candidate_anchor_scores": result.candidate_anchor_scores.cpu().tolist(),
        "candidate_anchor_indices": result.candidate_anchor_indices.cpu().tolist(),
        "visualization_notes": {
            "object_points": "Gray points show object geometry only. No target heatmap is used in this sampler.",
            "hand_collision_points": "Blue points show collision-only hand surface points from sampled initial poses.",
            "hand_contact_points": "Green points show contact-capable hand surface points from sampled initial poses.",
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
