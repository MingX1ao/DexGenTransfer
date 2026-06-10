from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from contact_adapter.dataset.derived_audit import audit_dataset, write_json
from contact_adapter.dataset.derived_dataset import (
    DerivedDatasetConfig,
    build_derived_dataset,
)
from contact_adapter.dataset.object_eligibility import (
    ObjectEligibilityConfig,
    build_object_eligibility,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage contact-adapter training dataset post-processing."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_pipeline_parser(subparsers)
    add_eligibility_parser(subparsers)
    add_build_parser(subparsers)
    add_audit_parser(subparsers)
    return parser


def add_pipeline_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "pipeline",
        help="Run eligibility, build, and audit in one command.",
    )
    add_build_arguments(parser)
    parser.add_argument(
        "--eligibility-output-path",
        type=Path,
        default=None,
        help="Defaults to <raw-root>/object_eligibility.json.",
    )
    parser.add_argument(
        "--audit-output-path",
        type=Path,
        default=None,
        help="Defaults to <output-root>/audit_summary.json.",
    )
    parser.add_argument("--min-success-episodes", type=int, default=50)
    parser.add_argument("--target-success-episodes", type=int, default=None)
    parser.set_defaults(func=run_pipeline)


def add_eligibility_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "eligibility",
        help="Build object-level eligibility JSON for a raw collection.",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Defaults to <raw-root>/object_eligibility.json.",
    )
    parser.add_argument("--min-success-episodes", type=int, default=50)
    parser.add_argument("--target-success-episodes", type=int, default=None)
    parser.set_defaults(func=run_eligibility)


def add_build_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "build",
        help="Build gripper-frame local contact samples from raw rollouts.",
    )
    add_build_arguments(parser)
    parser.add_argument("--object-eligibility-path", type=Path, default=None)
    parser.add_argument("--ignore-object-eligibility", action="store_true")
    parser.set_defaults(func=run_build)


def add_audit_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "audit",
        help="Audit derived dataset label and split statistics.",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Defaults to <dataset-root>/audit_summary.json.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true")
    parser.set_defaults(func=run_audit)


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--crop-radius-m", type=float, default=0.20)
    parser.add_argument("--heatmap-sigma-m", type=float, default=0.01)
    parser.add_argument("--binary-contact-threshold-m", type=float, default=0.005)
    parser.add_argument("--label-device", type=str, default="auto")
    parser.add_argument("--label-point-chunk-size", type=int, default=8192)
    parser.add_argument("--label-contact-chunk-size", type=int, default=8192)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")


def run_pipeline(args: argparse.Namespace) -> None:
    eligibility_path = (
        args.eligibility_output_path.resolve()
        if args.eligibility_output_path is not None
        else args.raw_root.resolve() / "object_eligibility.json"
    )
    eligibility_config = ObjectEligibilityConfig(
        raw_root=args.raw_root.resolve(),
        output_path=eligibility_path,
        min_success_episodes=args.min_success_episodes,
        target_success_episodes=args.target_success_episodes,
    )
    eligibility = build_object_eligibility(eligibility_config)
    print(
        "Wrote object eligibility: "
        f"{eligibility['num_eligible_objects']} eligible, "
        f"{eligibility['num_excluded_objects']} excluded -> {eligibility_path}"
    )

    build_config = build_config_from_args(
        args,
        object_eligibility_path=eligibility_path,
        ignore_object_eligibility=False,
    )
    build_metadata = build_derived_dataset(build_config)
    print(
        "Wrote derived dataset: "
        f"{build_metadata['num_samples']} samples, "
        f"{build_metadata['num_skipped']} skipped -> {build_config.output_root}"
    )

    audit_summary = audit_dataset(
        dataset_root=args.output_root.resolve(),
        max_samples=args.max_samples,
        show_progress=not bool(args.no_progress),
    )
    audit_path = (
        args.audit_output_path.resolve()
        if args.audit_output_path is not None
        else args.output_root.resolve() / "audit_summary.json"
    )
    write_json(audit_path, audit_summary)
    print(
        "Wrote audit summary: "
        f"{audit_summary['num_samples']} samples, "
        f"{audit_summary['num_objects']} objects -> {audit_path}"
    )


def run_eligibility(args: argparse.Namespace) -> None:
    config = ObjectEligibilityConfig(
        raw_root=args.raw_root.resolve(),
        output_path=(
            args.output_path.resolve() if args.output_path is not None else None
        ),
        min_success_episodes=args.min_success_episodes,
        target_success_episodes=args.target_success_episodes,
    )
    metadata = build_object_eligibility(config)
    print(
        "Wrote object eligibility: "
        f"{metadata['num_eligible_objects']} eligible, "
        f"{metadata['num_excluded_objects']} excluded -> "
        f"{config.resolved_output_path}"
    )


def run_build(args: argparse.Namespace) -> None:
    config = build_config_from_args(
        args,
        object_eligibility_path=(
            args.object_eligibility_path.resolve()
            if args.object_eligibility_path is not None
            else None
        ),
        ignore_object_eligibility=bool(args.ignore_object_eligibility),
    )
    metadata = build_derived_dataset(config)
    print(
        "Wrote derived dataset: "
        f"{metadata['num_samples']} samples, "
        f"{metadata['num_skipped']} skipped -> {config.output_root}"
    )


def build_config_from_args(
    args: argparse.Namespace,
    *,
    object_eligibility_path: Path | None,
    ignore_object_eligibility: bool,
) -> DerivedDatasetConfig:
    return DerivedDatasetConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        object_eligibility_path=object_eligibility_path,
        ignore_object_eligibility=ignore_object_eligibility,
        num_points=args.num_points,
        crop_radius_m=args.crop_radius_m,
        heatmap_sigma_m=args.heatmap_sigma_m,
        binary_contact_threshold_m=args.binary_contact_threshold_m,
        label_device=args.label_device,
        label_point_chunk_size=args.label_point_chunk_size,
        label_contact_chunk_size=args.label_contact_chunk_size,
        save_compressed=not bool(args.no_compress),
        show_progress=not bool(args.no_progress),
        max_samples=args.max_samples,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )


def run_audit(args: argparse.Namespace) -> None:
    summary = audit_dataset(
        dataset_root=args.dataset_root.resolve(),
        max_samples=args.max_samples,
        show_progress=not bool(args.no_progress),
    )
    output_path = (
        args.output_path.resolve()
        if args.output_path is not None
        else args.dataset_root.resolve() / "audit_summary.json"
    )
    write_json(output_path, summary)
    print(
        "Wrote audit summary: "
        f"{summary['num_samples']} samples, "
        f"{summary['num_objects']} objects -> {output_path}"
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
