from __future__ import annotations

import argparse
import csv
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from contact_adapter.policies.vgn_policy import (
    candidate_from_vgn_pose,
    matrix_from_quat_xyzw_translation,
)


SCHEMA_VERSION = "contact_adapter_vgn_baseline_v0"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VGN's native simulation baseline and index its outputs."
    )
    parser.add_argument("--vgn-repo", type=Path, default=Path("data/githubRepo/vgn"))
    parser.add_argument("--model", type=Path, default=Path("data/models/vgn_conv.pth"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/contact_adapter/vgn_baseline"),
    )
    parser.add_argument("--description", type=str, default="vgn_policy_a")
    parser.add_argument("--scene", choices=("pile", "packed"), default="pile")
    parser.add_argument("--object-set", type=str, default="blocks")
    parser.add_argument("--num-objects", type=int, default=1)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--num-viewpoints", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-gui", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_dir = run_vgn_baseline(args)
    manifest_path = write_contact_adapter_manifest(run_dir, args)
    summary_path = write_summary(run_dir, manifest_path)
    print(f"VGN run: {run_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")


def run_vgn_baseline(args: argparse.Namespace) -> Path:
    vgn_repo = args.vgn_repo.resolve()
    output_root = args.output_root.resolve()
    model_path = resolve_model_path(args.model, vgn_repo)
    run_description = f"{args.description}_{uuid.uuid4().hex[:8]}"
    output_root.mkdir(parents=True, exist_ok=True)

    with pushd(vgn_repo):
        from vgn.detection import VGN
        from vgn.experiments import clutter_removal

        clutter_removal.run(
            grasp_plan_fn=VGN(model_path, rviz=False),
            logdir=output_root,
            description=run_description,
            scene=args.scene,
            object_set=args.object_set,
            num_objects=args.num_objects,
            n=args.num_viewpoints,
            num_rounds=args.num_rounds,
            seed=args.seed,
            sim_gui=args.sim_gui,
            rviz=False,
        )

    matches = sorted(output_root.glob(f"*_{run_description}"))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one VGN run directory for {run_description!r}, got {len(matches)}"
        )
    return matches[0]


def write_contact_adapter_manifest(run_dir: Path, args: argparse.Namespace) -> Path:
    manifest_path = run_dir / "contact_adapter_manifest.jsonl"
    rows = read_csv_rows(run_dir / "grasps.csv")
    with manifest_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            world_T_vgn_tcp = matrix_from_quat_xyzw_translation(
                [row["qx"], row["qy"], row["qz"], row["qw"]],
                [row["x"], row["y"], row["z"]],
            )
            candidate = candidate_from_vgn_pose(
                world_T_vgn_tcp=world_T_vgn_tcp,
                width_m=float(row["width"]),
                score=float(row["score"]),
                rank=0,
                metadata={"vgn_csv_index": index},
            )
            scene_path = run_dir / "scenes" / f"{row['scene_id']}.npz"
            record = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"{run_dir.name}_{index:06d}",
                "policy_A_id": f"vgn:{resolve_model_path(args.model, args.vgn_repo).as_posix()}",
                "baseline": "vgn_native_clutter_removal",
                "success": int(row["label"]) == 1,
                "label": int(row["label"]),
                "round_id": int(row["round_id"]),
                "scene_id": row["scene_id"],
                "scene_path": scene_path.as_posix(),
                "candidate": candidate.to_action_dict(),
                "integration_time_s": float(row["integration_time"]),
                "planning_time_s": float(row["planning_time"]),
                "run": {
                    "run_dir": run_dir.as_posix(),
                    "scene": args.scene,
                    "object_set": args.object_set,
                    "num_objects": int(args.num_objects),
                    "num_rounds": int(args.num_rounds),
                    "num_viewpoints": int(args.num_viewpoints),
                    "seed": int(args.seed),
                },
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return manifest_path


def write_summary(run_dir: Path, manifest_path: Path) -> Path:
    rows = load_jsonl(manifest_path)
    successes = sum(1 for row in rows if row["success"])
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_dir": run_dir.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "num_grasps": len(rows),
        "num_successes": successes,
        "success_rate": None if not rows else successes / len(rows),
    }
    summary_path = run_dir / "contact_adapter_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary_path


def resolve_model_path(model_path: Path, vgn_repo: Path) -> Path:
    path = model_path if model_path.is_absolute() else vgn_repo / model_path
    return path.resolve()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@contextmanager
def pushd(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
