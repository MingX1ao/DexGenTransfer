from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import trimesh

from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses
from utils.kinematics_module import HandKinematics
from utils.optimizer_loop import load_grab_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample geometry-only initial hand poses for a GRAB object."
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
        help="Dataset sample index.",
    )
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=Path("data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf"),
        help="Hand URDF path.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=32,
        help="Number of initial poses to sample.",
    )
    parser.add_argument(
        "--clearance",
        type=float,
        default=0.02,
        help="Extra radial clearance added beyond object radius and palm length.",
    )
    parser.add_argument(
        "--radial-jitter",
        type=float,
        default=0.01,
        help="Uniform radial jitter around the nominal sampling radius.",
    )
    parser.add_argument(
        "--disable-orientation-flip",
        action="store_true",
        help="Disable the default 180-degree hand-orientation flip used before aligning the hand toward the object.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed for reproducible candidate sampling.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/offlineBaselineInitSampling"),
        help="Root directory for exported sampling results.",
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
    config = InitSamplingConfig(
        urdf_path=args.urdf_path,
        num_candidates=args.num_candidates,
        clearance=args.clearance,
        radial_jitter=args.radial_jitter,
        apply_orientation_flip=not args.disable_orientation_flip,
        random_seed=args.random_seed,
        device=device,
    )
    result = sample_initial_hand_poses(sample, config)

    run_dir = _make_run_dir(args.output_root, sample.sample_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    _write_candidates_npz(run_dir / "initial_candidates.npz", result)
    _write_preview_scene(
        run_dir / "scene_points.ply",
        sample=sample,
        urdf_path=args.urdf_path,
        result=result,
        device=device,
    )
    _write_metadata(run_dir / "metadata.json", sample, args, config, result)

    payload = {
        "run_dir": str(run_dir),
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "num_candidates": args.num_candidates,
        "device": device,
        "sampling_radius": result.sampling_radius,
        "object_radius": result.object_radius,
        "palm_length": result.palm_length,
        "initial_candidates_path": str(run_dir / "initial_candidates.npz"),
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


def _write_candidates_npz(path: Path, result) -> None:
    np.savez(
        path,
        trans=result.trans.cpu().numpy(),
        rot6d=result.rot6d.cpu().numpy(),
        joints=result.joints.cpu().numpy(),
        object_center=result.object_center.cpu().numpy(),
        object_radius=np.array(result.object_radius, dtype=np.float32),
        palm_length=np.array(result.palm_length, dtype=np.float32),
        sampling_radius=np.array(result.sampling_radius, dtype=np.float32),
    )


def _write_preview_scene(
    path: Path,
    *,
    sample,
    urdf_path: Path,
    result,
    device: str,
) -> None:
    hand_model = HandKinematics(urdf_path).to(device=torch.device(device), dtype=torch.float32)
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
    cloud = trimesh.points.PointCloud(vertices=scene_points, colors=scene_colors)
    cloud.export(path)


def _write_metadata(
    path: Path,
    sample,
    args: argparse.Namespace,
    config: InitSamplingConfig,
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
        "clearance": config.clearance,
        "radial_jitter": config.radial_jitter,
        "apply_orientation_flip": config.apply_orientation_flip,
        "random_seed": config.random_seed,
        "device": config.device,
        "object_radius": result.object_radius,
        "palm_length": result.palm_length,
        "sampling_radius": result.sampling_radius,
        "visualization_notes": {
            "object_points": "Gray points show object geometry only. No target heatmap is used in this sampler.",
            "hand_collision_points": "Blue points show collision-only hand surface points from sampled initial poses.",
            "hand_contact_points": "Green points show contact-capable hand surface points from sampled initial poses.",
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _subtract_contact_points(
    collision_points: np.ndarray,
    contact_points: np.ndarray,
) -> np.ndarray:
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
