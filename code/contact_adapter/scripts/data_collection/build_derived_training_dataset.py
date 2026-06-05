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
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = DerivedDatasetConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        num_points=args.num_points,
        crop_radius_m=args.crop_radius_m,
        heatmap_sigma_m=args.heatmap_sigma_m,
        binary_contact_threshold_m=args.binary_contact_threshold_m,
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
