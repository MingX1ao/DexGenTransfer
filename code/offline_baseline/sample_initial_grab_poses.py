from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.cli_utils import make_timestamped_run_dir, parse_csv_tuple, resolve_device
from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses
from utils.init_sampling_export import (
    write_init_candidates_npz,
    write_init_metadata,
    write_init_preview_scene,
)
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
        "--joint-seeds",
        type=str,
        default=None,
        help="Comma-separated joint-seed labels used to tile the sampled candidates.",
    )
    parser.add_argument(
        "--num-surface-anchors",
        type=int,
        default=6,
        help="Number of object-surface anchor points used to generate initial candidates.",
    )
    parser.add_argument(
        "--min-anchor-separation",
        type=float,
        default=0.03,
        help="Minimum Euclidean separation between retained surface anchors.",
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
    device = resolve_device(args.device)
    config = InitSamplingConfig(
        urdf_path=args.urdf_path,
        num_candidates=args.num_candidates,
        joint_seed_labels=parse_csv_tuple(
            args.joint_seeds,
            default=("relaxed-open", "half-closed", "pinch-like"),
        ),
        num_surface_anchors=args.num_surface_anchors,
        min_anchor_separation=args.min_anchor_separation,
        clearance=args.clearance,
        radial_jitter=args.radial_jitter,
        apply_orientation_flip=not args.disable_orientation_flip,
        random_seed=args.random_seed,
        device=device,
    )
    result = sample_initial_hand_poses(sample, config)

    run_dir = make_timestamped_run_dir(args.output_root, sample.sample_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    write_init_candidates_npz(run_dir / "initial_candidates.npz", result)
    write_init_preview_scene(
        run_dir / "scene_points.ply",
        sample=sample,
        urdf_path=args.urdf_path,
        result=result,
        device=device,
    )
    write_init_metadata(
        run_dir / "metadata.json",
        sample=sample,
        args=args,
        config=config,
        result=result,
    )

    payload = {
        "run_dir": str(run_dir),
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "num_candidates": args.num_candidates,
        "joint_seed_labels": list(config.joint_seed_labels),
        "device": device,
        "sampling_radius": result.sampling_radius,
        "object_radius": result.object_radius,
        "palm_length": result.palm_length,
        "initial_candidates_path": str(run_dir / "initial_candidates.npz"),
        "scene_points_path": str(run_dir / "scene_points.ply"),
        "metadata_path": str(run_dir / "metadata.json"),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
