from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import trimesh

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
    config = OptimizerConfig(
        urdf_path=args.urdf_path,
        device=device,
        steps=args.steps,
        learning_rate=args.learning_rate,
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
        "device": device,
        "final_total": float(result.final_loss.total.item()),
        "final_contact": float(result.final_loss.contact.item()),
        "final_penetration": float(result.final_loss.penetration.item()),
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
        hand_points=result.hand_points.cpu().numpy(),
    )


def _write_scene_point_cloud(path: Path, sample, result) -> None:
    object_points = sample.obj_points.astype(np.float32)
    hand_points = result.hand_points[0].cpu().numpy().astype(np.float32)

    object_colors = _heatmap_to_rgba(sample.target_heatmap)
    hand_colors = np.tile(
        np.array([[30, 144, 255, 255]], dtype=np.uint8),
        (hand_points.shape[0], 1),
    )

    scene_points = np.concatenate([object_points, hand_points], axis=0)
    scene_colors = np.concatenate([object_colors, hand_colors], axis=0)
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
        "object_point_budget": config.object_point_budget,
        "contact_chunk_size": config.contact_chunk_size,
        "sdf_resolution": config.sdf_resolution,
        "visualization_exports": {
            "scene_points": "scene_points.ply",
        },
        "visualization_notes": {
            "object_points": "Colored by GRAB ground-truth contact_frequency for reference.",
            "hand_points": "Colored uniformly for the optimized hand point cloud.",
        },
        "final_metrics": {
            "total": float(result.final_loss.total.item()),
            "contact": float(result.final_loss.contact.item()),
            "penetration": float(result.final_loss.penetration.item()),
            "joint_limit": float(result.final_loss.joint_limit.item()),
            "joint_prior": float(result.final_loss.joint_prior.item()),
            "pose_prior": float(result.final_loss.pose_prior.item()),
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


if __name__ == "__main__":
    main()
