from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from contact_adapter.dataset.derived_dataset import (
    DerivedDatasetConfig,
    build_derived_dataset,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build gripper-frame local contact samples from raw rollout episodes."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Root containing per-object raw rollout collections.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory for the derived dataset.",
    )
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--crop-radius-m", type=float, default=0.20)
    parser.add_argument("--heatmap-sigma-m", type=float, default=0.01)
    parser.add_argument("--binary-contact-threshold-m", type=float, default=0.005)
    parser.add_argument(
        "--label-device",
        type=str,
        default="auto",
        help=(
            "Device/backend for contact label nearest-neighbor computation: "
            "auto, numpy, cpu, cuda, or cuda:<index>. auto uses CUDA when "
            "available and otherwise uses numpy."
        ),
    )
    parser.add_argument(
        "--label-point-chunk-size",
        type=int,
        default=8192,
        help="Point chunk size for label nearest-neighbor computation.",
    )
    parser.add_argument(
        "--label-contact-chunk-size",
        type=int,
        default=8192,
        help="Contact chunk size for torch label nearest-neighbor computation.",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Write uncompressed .npz samples for faster dataset building.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress output.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for quick smoke-test builds.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--object-eligibility-path",
        type=Path,
        default=None,
        help=(
            "Object eligibility JSON. Defaults to "
            "<raw-root>/object_eligibility.json when present."
        ),
    )
    parser.add_argument(
        "--ignore-object-eligibility",
        action="store_true",
        help="Build from all objects even if an eligibility JSON exists.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = DerivedDatasetConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        object_eligibility_path=(
            args.object_eligibility_path.resolve()
            if args.object_eligibility_path is not None
            else None
        ),
        ignore_object_eligibility=bool(args.ignore_object_eligibility),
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
    metadata = build_derived_dataset(config)
    print(
        "Wrote derived dataset: "
        f"{metadata['num_samples']} samples, "
        f"{metadata['num_skipped']} skipped -> {config.output_root}"
    )


if __name__ == "__main__":
    main()
