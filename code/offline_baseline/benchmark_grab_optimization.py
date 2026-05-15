from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

from run_single_grab_optimization import (
    build_arg_parser,
    build_config,
    export_single_result,
    summarize_result,
)
from utils.cli_utils import resolve_device
from utils.contactmap_dataset import GrabContactMapDataset
from utils.optimization import OptimizerConfig, optimize_grab_sample


def parse_args() -> argparse.Namespace:
    parser = build_arg_parser(
        description="Run a headless multi-sample GRAB optimization benchmark."
    )
    parser.add_argument(
        "--sample-indices",
        type=str,
        default=None,
        help="Comma-separated dataset sample indices. Overrides --sample-index/--max-samples.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="First dataset index used when --sample-indices is not provided.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=8,
        help="Number of consecutive samples used when --sample-indices is not provided.",
    )
    parser.add_argument(
        "--benchmark-name",
        type=str,
        default=None,
        help="Optional suffix for the benchmark output directory.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record per-sample failures and continue instead of stopping immediately.",
    )
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = GrabContactMapDataset(args.grab_root)
    sample_indices = _resolve_sample_indices(args, dataset_size=len(dataset))
    device = resolve_device(args.device)
    config = build_config(args, device=device)
    config_payload = _build_run_config_payload(
        args=args,
        config=config,
        device=device,
        sample_indices=sample_indices,
        dataset_size=len(dataset),
    )

    benchmark_dir = _make_benchmark_run_dir(args.output_root, args.benchmark_name)
    benchmark_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = benchmark_dir / "metrics.jsonl"
    config_path = benchmark_dir / "run_config.json"
    summary_path = benchmark_dir / "summary.json"

    config_path.write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for sample_index in sample_indices:
            try:
                sample = dataset[sample_index]
                result = optimize_grab_sample(sample, config)
                sample_run_dir = benchmark_dir / f"{sample_index:06d}_{sample.sample_id}"
                export_single_result(
                    sample_run_dir,
                    sample=sample,
                    args=args,
                    config=config,
                    result=result,
                )
                row = summarize_result(
                    sample_run_dir,
                    sample=sample,
                    args=args,
                    device=device,
                    result=result,
                )
                row["sample_index"] = sample_index
                row["status"] = "ok"
                row["run_config"] = config_payload["optimization"]
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                row = {
                    "sample_index": sample_index,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "run_config": config_payload["optimization"],
                }

            rows.append(row)
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()

    summary = _build_summary(rows)
    summary_payload = {
        "benchmark_dir": str(benchmark_dir),
        "metrics_path": str(metrics_path),
        "run_config_path": str(config_path),
        "sample_count_requested": len(sample_indices),
        **summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return {
        **summary_payload,
        "summary_path": str(summary_path),
    }


def _resolve_sample_indices(args: argparse.Namespace, *, dataset_size: int) -> list[int]:
    if dataset_size <= 0:
        raise ValueError(f"dataset_size must be positive, got {dataset_size}")
    if args.sample_indices is not None:
        indices = _parse_sample_indices(args.sample_indices)
    else:
        start_index = args.start_index if args.start_index is not None else args.sample_index
        if args.max_samples <= 0:
            raise ValueError(f"max_samples must be positive, got {args.max_samples}")
        indices = list(range(start_index, min(dataset_size, start_index + args.max_samples)))

    if not indices:
        raise ValueError("No sample indices selected")
    duplicates = sorted(
        {index for index in indices if indices.count(index) > 1}
    )
    if duplicates:
        raise ValueError(f"sample indices must be unique, got duplicates: {duplicates}")
    out_of_range = [index for index in indices if index < 0 or index >= dataset_size]
    if out_of_range:
        raise IndexError(
            f"sample indices out of range for dataset size {dataset_size}: {out_of_range}"
        )
    return indices


def _parse_sample_indices(value: str) -> list[int]:
    raw_items = [item.strip() for item in value.split(",") if item.strip()]
    if not raw_items:
        raise ValueError("--sample-indices must contain at least one integer")
    indices: list[int] = []
    for item in raw_items:
        try:
            indices.append(int(item))
        except ValueError as exc:
            raise ValueError(f"Invalid sample index in --sample-indices: {item}") from exc
    return indices


def _make_benchmark_run_dir(output_root: Path, benchmark_name: str | None) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if benchmark_name:
        clean_name = benchmark_name.strip().replace("/", "_")
        if not clean_name:
            raise ValueError("benchmark_name must not be empty when provided")
        return output_root / f"{timestamp}_benchmark_{clean_name}"
    return output_root / f"{timestamp}_benchmark"


def _build_run_config_payload(
    *,
    args: argparse.Namespace,
    config: OptimizerConfig,
    device: str,
    sample_indices: list[int],
    dataset_size: int,
) -> dict[str, Any]:
    return {
        "dataset": {
            "grab_root": str(args.grab_root),
            "grab_mesh_root": str(args.grab_mesh_root or args.grab_root.parent),
            "dataset_size": dataset_size,
            "sample_indices": sample_indices,
        },
        "optimization": _build_optimization_config_payload(config=config, device=device),
        "output": {
            "output_root": str(args.output_root),
            "benchmark_name": args.benchmark_name,
            "continue_on_error": args.continue_on_error,
        },
    }


def _build_optimization_config_payload(
    *,
    config: OptimizerConfig,
    device: str,
) -> dict[str, Any]:
    return {
        "urdf_path": str(config.urdf_path),
        "steps": config.steps,
        "learning_rate": config.learning_rate,
        "gamma": config.gamma,
        "tau": config.tau,
        "num_candidates": config.num_candidates,
        "init_joint_seed_labels": list(config.init_joint_seed_labels),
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
        "sdf_padding": config.sdf_padding,
        "device": device,
    }


def _build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful_rows = [row for row in rows if row.get("status") == "ok"]
    failed_rows = [row for row in rows if row.get("status") != "ok"]
    aggregate_fields = (
        "loss_total",
        "loss_contact",
        "loss_penetration",
        "loss_self_collision",
        "loss_joint_limit",
        "loss_joint_prior",
        "loss_pose_prior",
        "final_total",
        "final_contact_mse",
        "final_contact_mse_touched",
        "final_topk_overlap",
        "final_high_contact_recall",
        "final_heatmap_correlation",
        "final_penetration_mean",
        "final_penetration_ratio",
        "final_self_collision",
        "final_joint_limit_violation",
        "final_selection_score",
    )
    aggregates = {
        field: _summarize_numeric_field(successful_rows, field)
        for field in aggregate_fields
    }
    return {
        "sample_count_completed": len(successful_rows),
        "sample_count_failed": len(failed_rows),
        "aggregates": aggregates,
        "failed_samples": failed_rows,
    }


def _summarize_numeric_field(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, float | None]:
    values = [float(row[field]) for row in rows if field in row]
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


if __name__ == "__main__":
    main()
