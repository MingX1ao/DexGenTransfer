from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run execute_grasp.py over multiple RoboDex obj-id values."
    )
    parser.add_argument("--obj-ids", type=int, nargs="*", default=None)
    parser.add_argument("--obj-id-start", type=int, default=None)
    parser.add_argument("--obj-id-end", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default="outputs/anygrasp_sapien/batch_execute_grasps")
    parser.add_argument("--execute-script", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "execute_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to execute_grasp.py. Prefix with --, e.g. -- --steps-per-phase 30.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    obj_ids = _resolve_obj_ids(args)
    execute_script = _resolve_execute_script(args.execute_script)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    extra_args = _strip_remainder_separator(args.execute_args)

    records = []
    for obj_id in obj_ids:
        output_dir = output_root / f"obj_{obj_id:03d}_seed{args.seed}"
        summary_path = output_dir / "summary.json"
        if args.skip_existing and summary_path.is_file():
            records.append({"obj_id": obj_id, "status": "skipped", "output_dir": str(output_dir)})
            print(f"[skip] obj-id={obj_id} output={output_dir}", flush=True)
            continue

        cmd = [
            sys.executable,
            str(execute_script),
            "--obj-id",
            str(obj_id),
            "--seed",
            str(args.seed),
            "--output-dir",
            str(output_dir),
            *extra_args,
        ]
        print("[run] " + " ".join(cmd), flush=True)
        start = time.time()
        if args.dry_run:
            records.append({"obj_id": obj_id, "status": "dry_run", "output_dir": str(output_dir), "cmd": cmd})
            continue

        result = subprocess.run(cmd, cwd=_repo_root(), check=False)
        elapsed_s = time.time() - start
        status = "ok" if result.returncode == 0 else "failed"
        records.append(
            {
                "obj_id": obj_id,
                "status": status,
                "returncode": int(result.returncode),
                "elapsed_s": elapsed_s,
                "output_dir": str(output_dir),
                "cmd": cmd,
            }
        )
        _write_batch_summary(output_root, records)
        if result.returncode != 0 and not args.continue_on_error:
            raise SystemExit(result.returncode)

    _write_batch_summary(output_root, records)
    failed = [record for record in records if record["status"] == "failed"]
    print(f"batch complete: {len(records) - len(failed)}/{len(records)} succeeded or skipped", flush=True)
    if failed:
        raise SystemExit(1)


def _resolve_obj_ids(args: argparse.Namespace) -> list[int]:
    obj_ids = list(args.obj_ids or [])
    if args.obj_id_start is not None or args.obj_id_end is not None:
        if args.obj_id_start is None or args.obj_id_end is None:
            raise SystemExit("--obj-id-start and --obj-id-end must be provided together.")
        if args.obj_id_end < args.obj_id_start:
            raise SystemExit("--obj-id-end must be >= --obj-id-start.")
        obj_ids.extend(range(args.obj_id_start, args.obj_id_end + 1))
    obj_ids = list(dict.fromkeys(obj_ids))
    if not obj_ids:
        raise SystemExit("Provide --obj-ids or --obj-id-start/--obj-id-end.")
    return obj_ids


def _resolve_execute_script(path: str | None) -> Path:
    if path is not None:
        script = Path(path)
        if not script.is_absolute():
            script = _repo_root() / script
    else:
        script = Path(__file__).resolve().with_name("execute_grasp.py")
    if not script.is_file():
        raise SystemExit(f"execute script not found: {script}")
    return script


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _strip_remainder_separator(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def _write_batch_summary(output_root: Path, records: list[dict]) -> None:
    payload = {
        "records": records,
        "success_count": sum(record["status"] in {"ok", "skipped", "dry_run"} for record in records),
        "failure_count": sum(record["status"] == "failed" for record in records),
    }
    (output_root / "batch_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
