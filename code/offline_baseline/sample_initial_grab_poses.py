from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.cli_utils import make_timestamped_run_dir, parse_csv_tuple, resolve_device
from utils.contactmap_dataset import load_grab_sample
from utils.export import (
    write_init_candidates_npz,
    write_init_metadata,
    write_init_preview_scene,
)
from utils.init_sampling import InitSamplingConfig, sample_initial_hand_poses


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
        "--grab-mesh-root",
        type=Path,
        default=None,
        help="Path to the GRAB root that contains meshes referenced by mesh_source. Defaults to grab-root.parent.",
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
        default=30,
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
        help="Extra offset added beyond palm length when placing the hand outside each object anchor.",
    )
    parser.add_argument(
        "--radial-jitter",
        type=float,
        default=0.01,
        help="Uniform radial jitter around the nominal sampling radius.",
    )
    parser.add_argument(
        "--apply-orientation-flip",
        action="store_true",
        help="Optionally reverse the local grasp direction before object-facing alignment.",
    )
    parser.add_argument(
        "--disable-orientation-flip",
        dest="apply_orientation_flip",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(apply_orientation_flip=False)
    parser.add_argument(
        "--sdf-resolution",
        type=int,
        default=24,
        help="SDF grid resolution used for object-clearance filtering.",
    )
    parser.add_argument(
        "--sdf-padding",
        type=float,
        default=5e-3,
        help="Extra bounding-box padding used when building the object SDF.",
    )
    parser.add_argument(
        "--min-object-clearance",
        type=float,
        default=2e-3,
        help="Required minimum signed-distance clearance between all hand points and the object.",
    )
    parser.add_argument(
        "--max-object-clearance-refinement-steps",
        type=int,
        default=64,
        help="Maximum number of outward refinement steps used to enforce object clearance.",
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


def build_config(args: argparse.Namespace, *, device: str) -> InitSamplingConfig:
    return InitSamplingConfig(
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
        apply_orientation_flip=args.apply_orientation_flip,
        grab_mesh_root=args.grab_mesh_root or args.grab_root.parent,
        sdf_resolution=args.sdf_resolution,
        sdf_padding=args.sdf_padding,
        min_object_clearance=args.min_object_clearance,
        max_object_clearance_refinement_steps=args.max_object_clearance_refinement_steps,
        random_seed=args.random_seed,
        device=device,
    )


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


def run(args: argparse.Namespace) -> dict[str, object]:
    sample = load_grab_sample(args.grab_root, args.sample_index)
    device = resolve_device(args.device)
    config = build_config(args, device=device)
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

    return {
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


if __name__ == "__main__":
    main()
