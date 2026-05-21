from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.audit import aggregate_dex_audit, aggregate_grab_audit


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit GRAB and DexGraspNet contact data.")
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
        help="Path to canonical GRAB contact-map exports.",
    )
    parser.add_argument(
        "--dex-root",
        type=Path,
        default=Path("data/contactmap/DexGraspNet/contact_distance_npz"),
        help="Path to DexGraspNet raw distance dumps.",
    )
    parser.add_argument("--grab-limit", type=int, default=32, help="Optional GRAB sample limit.")
    parser.add_argument("--dex-limit", type=int, default=32, help="Optional Dex sample limit.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Audit all available samples in both datasets and ignore the per-dataset limits.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("outputs/dense_contact/audit_summary.json"),
        help="Where to write the combined audit summary.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    grab_limit = None if args.all else args.grab_limit
    dex_limit = None if args.all else args.dex_limit
    payload = {
        "grab": aggregate_grab_audit(args.grab_root, limit=grab_limit).__dict__,
        "dexgraspnet": aggregate_dex_audit(args.dex_root, limit=dex_limit).__dict__,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
