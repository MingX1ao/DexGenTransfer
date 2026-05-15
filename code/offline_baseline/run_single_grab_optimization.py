from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.cli_utils import make_timestamped_run_dir, parse_csv_tuple, parse_loss_weights, resolve_device
from utils.optimization_export import (
    write_optimization_metadata,
    write_optimization_raw_data,
    write_optimization_scene_point_cloud,
)
from utils.optimizer_loop import (
    ContactObjectiveConfig,
    OptimizerConfig,
    load_grab_sample,
    optimize_grab_sample,
)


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
        default=60,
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
        "--gamma",
        type=float,
        default=1.0,
        help="Aligned-distance normal-alignment strength used in contact heatmap prediction.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=3e-2,
        help="Heatmap temperature used to convert aligned distance into contact probability.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=20,
        help="Number of geometry-only initial candidates for multi-start optimization.",
    )
    parser.add_argument(
        "--init-joint-seeds",
        type=str,
        default=None,
        help="Comma-separated joint-seed labels for multi-start initialization.",
    )
    parser.add_argument(
        "--init-clearance",
        type=float,
        default=0.02,
        help="Extra radial clearance used by the geometry-only initializer.",
    )
    parser.add_argument(
        "--init-num-surface-anchors",
        type=int,
        default=6,
        help="Number of object-surface anchor points used to generate initialization candidates.",
    )
    parser.add_argument(
        "--init-min-anchor-separation",
        type=float,
        default=0.03,
        help="Minimum Euclidean separation between retained initialization anchors.",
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
        "--touched-weight",
        type=float,
        default=3.0,
        help="Extra contact-loss weight for target vertices with any contact.",
    )
    parser.add_argument(
        "--high-contact-threshold",
        type=float,
        default=0.5,
        help="Threshold used to mark high-contact target vertices.",
    )
    parser.add_argument(
        "--high-contact-weight",
        type=float,
        default=4.0,
        help="Extra contact-loss weight for high-contact target vertices.",
    )
    parser.add_argument(
        "--topk-ratio",
        type=float,
        default=0.05,
        help="Top-k ratio used for both contact weighting and evaluation metrics.",
    )
    parser.add_argument(
        "--topk-min-count",
        type=int,
        default=32,
        help="Minimum top-k vertex count used for weighting and metrics.",
    )
    parser.add_argument(
        "--topk-weight",
        type=float,
        default=4.0,
        help="Extra contact-loss weight for target top-k vertices.",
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
    device = resolve_device(args.device)
    loss_weights = parse_loss_weights(args.loss_weights)
    config = OptimizerConfig(
        urdf_path=args.urdf_path,
        device=device,
        steps=args.steps,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        tau=args.tau,
        num_candidates=args.num_candidates,
        init_joint_seed_labels=parse_csv_tuple(
            args.init_joint_seeds,
            default=("relaxed-open", "half-closed", "pinch-like"),
        ),
        init_clearance=args.init_clearance,
        init_num_surface_anchors=args.init_num_surface_anchors,
        init_min_anchor_separation=args.init_min_anchor_separation,
        init_radial_jitter=args.init_radial_jitter,
        init_apply_orientation_flip=not args.disable_init_orientation_flip,
        init_random_seed=args.init_random_seed,
        self_collision_margin=args.self_collision_margin,
        self_collision_max_points=args.self_collision_max_points,
        loss_weights=loss_weights,
        contact_objective=ContactObjectiveConfig(
            touched_weight=args.touched_weight,
            high_contact_threshold=args.high_contact_threshold,
            high_contact_weight=args.high_contact_weight,
            topk_ratio=args.topk_ratio,
            topk_min_count=args.topk_min_count,
            topk_weight=args.topk_weight,
        ),
        object_point_budget=args.object_point_budget,
        contact_chunk_size=args.contact_chunk_size,
        sdf_resolution=args.sdf_resolution,
    )
    result = optimize_grab_sample(sample, config)

    run_dir = make_timestamped_run_dir(args.output_root, sample.sample_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    write_optimization_raw_data(run_dir / "raw_data.npz", sample, result)
    write_optimization_scene_point_cloud(run_dir / "scene_points.ply", sample, result)
    write_optimization_metadata(
        run_dir / "metadata.json",
        sample=sample,
        args=args,
        config=config,
        result=result,
    )

    final_metrics = {
        key: values[result.best_candidate_index]
        for key, values in result.final_metrics_per_candidate.items()
    }

    payload = {
        "run_dir": str(run_dir),
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "steps": args.steps,
        "num_candidates": args.num_candidates,
        "best_candidate_index": result.best_candidate_index,
        "best_joint_seed_label": result.best_joint_seed_label,
        "device": device,
        "final_total": float(final_metrics["total_loss"]),
        "final_contact_mse": float(final_metrics["contact_mse"]),
        "final_contact_mse_touched": float(final_metrics["contact_mse_touched"]),
        "final_topk_overlap": float(final_metrics["topk_overlap"]),
        "final_high_contact_recall": float(final_metrics["high_contact_recall"]),
        "final_penetration_mean": float(final_metrics["penetration_mean"]),
        "final_self_collision": float(final_metrics["self_collision_loss"]),
        "raw_data_path": str(run_dir / "raw_data.npz"),
        "scene_points_path": str(run_dir / "scene_points.ply"),
        "metadata_path": str(run_dir / "metadata.json"),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
