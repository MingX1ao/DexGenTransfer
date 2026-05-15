from __future__ import annotations

import argparse
import json
from datetime import datetime
import math
from pathlib import Path

import numpy as np
import torch
import trimesh

from utils.loss_module import LossWeights
from utils.optimizer_loop import OptimizerConfig, load_grab_sample, optimize_grab_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-sample GRAB optimization and export headless inspection artifacts."
    )
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
        help="Path to GRAB contact-map exports.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Dataset sample index to optimize.",
    )
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=Path("data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf"),
        help="Hand URDF path.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Number of optimization steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-2,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=32,
        help="Number of geometry-only initial candidates for multi-start optimization.",
    )
    parser.add_argument(
        "--init-clearance",
        type=float,
        default=0.02,
        help="Extra radial clearance used by the geometry-only initializer.",
    )
    parser.add_argument(
        "--init-radial-jitter",
        type=float,
        default=0.01,
        help="Uniform radial jitter used by the geometry-only initializer.",
    )
    parser.add_argument(
        "--disable-init-orientation-flip",
        action="store_true",
        help="Disable the default 180-degree local-hand flip used by the geometry-only initializer.",
    )
    parser.add_argument(
        "--init-random-seed",
        type=int,
        default=0,
        help="Random seed for geometry-only multi-start initialization.",
    )
    parser.add_argument(
        "--self-collision-margin",
        type=float,
        default=0.01,
        help="Minimum allowed distance between non-exempt hand links.",
    )
    parser.add_argument(
        "--self-collision-max-points",
        type=int,
        default=512,
        help="Maximum number of collision points used in self-collision loss. Use a positive integer.",
    )
    parser.add_argument(
        "--loss-weights",
        type=str,
        default=None,
        help=(
            "Loss weights as a JSON-style array: "
            "[contact, penetration, self_collision, joint_limit, joint_prior, pose_prior]."
        ),
    )
    parser.add_argument(
        "--object-point-budget",
        type=int,
        default=1024,
        help="Number of object points used inside the optimization loop.",
    )
    parser.add_argument(
        "--contact-chunk-size",
        type=int,
        default=256,
        help="Chunk size for aligned-distance contact computation.",
    )
    parser.add_argument(
        "--sdf-resolution",
        type=int,
        default=24,
        help="SDF grid resolution.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/offlineBaseline"),
        help="Root directory for exported optimization results.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. 'auto' prefers CUDA when available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    sample = load_grab_sample(args.grab_root, args.sample_index)
    device = _resolve_device(args.device)
    loss_weights = _parse_loss_weights(args.loss_weights)
    config = OptimizerConfig(
        urdf_path=args.urdf_path,
        device=device,
        steps=args.steps,
        learning_rate=args.learning_rate,
        num_candidates=args.num_candidates,
        init_clearance=args.init_clearance,
        init_radial_jitter=args.init_radial_jitter,
        init_apply_orientation_flip=not args.disable_init_orientation_flip,
        init_random_seed=args.init_random_seed,
        self_collision_margin=args.self_collision_margin,
        self_collision_max_points=args.self_collision_max_points,
        loss_weights=loss_weights,
        object_point_budget=args.object_point_budget,
        contact_chunk_size=args.contact_chunk_size,
        sdf_resolution=args.sdf_resolution,
    )
    result = optimize_grab_sample(sample, config)

    run_dir = _make_run_dir(args.output_root, sample.sample_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    _write_raw_data(run_dir / "raw_data.npz", sample, result)
    _write_scene_point_cloud(run_dir / "scene_points.ply", sample, result)
    _write_metadata(run_dir / "metadata.json", sample, args, config, result)

    payload = {
        "run_dir": str(run_dir),
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "steps": args.steps,
        "num_candidates": args.num_candidates,
        "best_candidate_index": result.best_candidate_index,
        "device": device,
        "final_total": float(result.final_loss.total.item()),
        "final_contact": float(result.final_loss.contact.item()),
        "final_penetration": float(result.final_loss.penetration.item()),
        "final_self_collision": float(result.final_loss.self_collision.item()),
        "raw_data_path": str(run_dir / "raw_data.npz"),
        "scene_points_path": str(run_dir / "scene_points.ply"),
        "metadata_path": str(run_dir / "metadata.json"),
    }
    print(json.dumps(payload, indent=2))


def _make_run_dir(output_root: Path, sample_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"{timestamp}_{sample_id}"


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _parse_loss_weights(loss_weights_arg: str | None) -> LossWeights:
    if loss_weights_arg is None:
        return LossWeights(
            contact=1.0,
            penetration=1.0,
            self_collision=1.0,
            joint_limit=0.1,
            joint_prior=0.01,
            pose_prior=0.01,
        )

    try:
        raw_values = json.loads(loss_weights_arg)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "--loss-weights must be a JSON-style array like "
            "[1.0, 1.0, 1.0, 0.1, 0.01, 0.01]"
        ) from exc

    if not isinstance(raw_values, list):
        raise ValueError("--loss-weights must decode to a list")
    if len(raw_values) != 6:
        raise ValueError(
            "--loss-weights must contain exactly 6 values in this order: "
            "[contact, penetration, self_collision, joint_limit, joint_prior, pose_prior]"
        )

    values: list[float] = []
    for index, value in enumerate(raw_values):
        if not isinstance(value, (int, float)):
            raise TypeError(
                f"--loss-weights[{index}] must be numeric, got {type(value).__name__}"
            )
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"--loss-weights[{index}] must be finite, got {value}")
        values.append(value)

    return LossWeights(
        contact=values[0],
        penetration=values[1],
        self_collision=values[2],
        joint_limit=values[3],
        joint_prior=values[4],
        pose_prior=values[5],
    )


def _write_raw_data(path: Path, sample, result) -> None:
    np.savez(
        path,
        trans=result.final_state.trans.cpu().numpy(),
        rot6d=result.final_state.rot6d.cpu().numpy(),
        joints=result.final_state.joints.cpu().numpy(),
        object_points_sampled=result.object_points.cpu().numpy(),
        target_heatmap_sampled=result.target_heatmap.cpu().numpy(),
        predicted_heatmap_sampled=result.predicted_heatmap.cpu().numpy(),
        object_points_full=sample.obj_points,
        target_heatmap_full=sample.target_heatmap,
        hand_contact_points=result.contact_points.cpu().numpy(),
        hand_collision_points=result.collision_points.cpu().numpy(),
    )


def _write_scene_point_cloud(path: Path, sample, result) -> None:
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
    cloud = trimesh.points.PointCloud(vertices=scene_points, colors=scene_colors)
    cloud.export(path)


def _write_metadata(
    path: Path,
    sample,
    args: argparse.Namespace,
    config: OptimizerConfig,
    result,
) -> None:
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
        "num_candidates": config.num_candidates,
        "init_clearance": config.init_clearance,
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
        "object_point_budget": config.object_point_budget,
        "contact_chunk_size": config.contact_chunk_size,
        "sdf_resolution": config.sdf_resolution,
        "visualization_exports": {
            "scene_points": "scene_points.ply",
        },
        "visualization_notes": {
            "object_points": "Colored by GRAB ground-truth contact_frequency for reference.",
            "hand_collision_points": "Blue points show the broad hand surface used for SDF penetration queries.",
            "hand_contact_points": "Green points show the filtered contact-capable hand surface used for contact matching.",
        },
        "final_metrics": {
            "total": float(result.final_loss.total.item()),
            "contact": float(result.final_loss.contact.item()),
            "penetration": float(result.final_loss.penetration.item()),
            "self_collision": float(result.final_loss.self_collision.item()),
            "joint_limit": float(result.final_loss.joint_limit.item()),
            "joint_prior": float(result.final_loss.joint_prior.item()),
            "pose_prior": float(result.final_loss.pose_prior.item()),
        },
        "multi_start": {
            "num_candidates": config.num_candidates,
            "best_candidate_index": result.best_candidate_index,
            "final_loss_per_candidate": result.final_loss_per_candidate,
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


if __name__ == "__main__":
    main()
