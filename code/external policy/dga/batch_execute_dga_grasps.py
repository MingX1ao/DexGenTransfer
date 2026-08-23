"""Batch wrapper for execute_dga_grasp.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dga-repo", type=Path, default=Path("data/githubRepo/DexGrasp-Anything"))
    p.add_argument("--dga-checkpoint-dir", type=Path, default=Path("data/githubRepo/DexGrasp-Anything/ckpt"))
    p.add_argument("--dga-python", type=Path, default=Path("/data/home/wjh/miniforge3/envs/dga/bin/python"))
    p.add_argument("--dga-output-dir", type=Path, default=Path("outputs/external_policy/dga/inference"))
    p.add_argument("--dga-dataset", default="DexGraspNet")
    p.add_argument("--dga-dataset-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    p.add_argument("--obj-ids", type=int, nargs="+", required=True)
    p.add_argument("--object-names", nargs="+", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if len(args.obj_ids) != len(args.object_names):
        p.error("--obj-ids and --object-names must have equal length")
    script = Path(__file__).with_name("execute_dga_grasp.py")
    records = []
    for obj_id, name in zip(args.obj_ids, args.object_names):
        output = args.output_root / f"obj_{obj_id:03d}_{name}"
        cmd = [sys.executable, str(script), "--object-name", name,
               "--obj-id", str(obj_id), "--output-dir", str(output)]
        if args.execute:
            cmd.append("--execute")
        cmd.extend(args.extra[1:] if args.extra[:1] == ["--"] else args.extra)
        result = subprocess.run(cmd, cwd=CODE_ROOT.parent, check=False)
        summary = output / "summary.json"
        row = {"obj_id": obj_id, "object_name": name, "returncode": result.returncode,
               "output_dir": str(output)}
        if summary.is_file():
            row.update(json.loads(summary.read_text(encoding="utf-8")))
        records.append(row)
        if result.returncode and not args.continue_on_error:
            raise SystemExit(result.returncode)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "batch_summary.json").write_text(
        json.dumps({"records": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
