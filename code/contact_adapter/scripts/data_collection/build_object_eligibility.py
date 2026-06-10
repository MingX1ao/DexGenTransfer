from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from contact_adapter.dataset.object_eligibility import (
    ObjectEligibilityConfig,
    build_object_eligibility,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build object-level rollout eligibility JSON for a raw collection."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Root containing per-object rollout collections.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="JSON output path. Defaults to <raw-root>/object_eligibility.json.",
    )
    parser.add_argument(
        "--min-success-episodes",
        type=int,
        default=50,
        help="Minimum successful episodes required for an object to be eligible.",
    )
    parser.add_argument(
        "--target-success-episodes",
        type=int,
        default=None,
        help="Optional target successful episode count recorded in the JSON.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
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


if __name__ == "__main__":
    main()
