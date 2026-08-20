from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


YCB_VARIANT_COUNTS = {63: 2, 65: 10, 70: 2, 72: 5, 73: 7}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run execute_generator_grasp.py over multiple RoboDex obj-id values."
        )
    )
    parser.add_argument("--obj-ids", type=int, nargs="*", default=None)
    parser.add_argument("--obj-id-start", type=int, default=None)
    parser.add_argument("--obj-id-end", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root",
        default="outputs/anygrasp_sapien/batch_execute_generator_grasps",
    )
    parser.add_argument("--execute-script", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "execute_args",
        nargs=argparse.REMAINDER,
        help=(
            "Extra arguments passed to execute_generator_grasp.py. Prefix with --, "
            "e.g. -- --generator-checkpoint path/to/best.pt."
        ),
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
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "summary.json"
        if args.skip_existing and summary_path.is_file():
            records.append(
                {
                    "obj_id": obj_id,
                    "variant_count": _variant_count(obj_id),
                    "status": "skipped",
                    "execute_script": str(execute_script),
                    "output_dir": str(output_dir),
                }
            )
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
            "--execute",
            *extra_args,
        ]
        print("[run] " + " ".join(cmd), flush=True)
        start = time.time()
        if args.dry_run:
            records.append(
                {
                    "obj_id": obj_id,
                    "variant_count": _variant_count(obj_id),
                    "status": "dry_run",
                    "execute_script": str(execute_script),
                    "output_dir": str(output_dir),
                    "cmd": cmd,
                }
            )
            continue

        try:
            result = subprocess.run(cmd, cwd=_repo_root(), check=False)
        except KeyboardInterrupt:
            elapsed_s = time.time() - start
            record = {
                "obj_id": obj_id,
                "variant_count": _variant_count(obj_id),
                "status": "interrupted",
                "execute_script": str(execute_script),
                "elapsed_s": elapsed_s,
                "output_dir": str(output_dir),
                "cmd": cmd,
            }
            records.append(record)
            _write_object_failure_summary(
                output_dir,
                record,
                "KeyboardInterrupt",
                "Batch run interrupted by user.",
            )
            _write_batch_summary(output_root, records)
            raise

        elapsed_s = time.time() - start
        task_status = _read_task_status(summary_path) if result.returncode == 0 else None
        status = _batch_status_from_result(result.returncode, task_status)
        record = {
            "obj_id": obj_id,
            "variant_count": _variant_count(obj_id),
            "status": status,
            "task_status": task_status,
            "execute_script": str(execute_script),
            "returncode": int(result.returncode),
            "elapsed_s": elapsed_s,
            "output_dir": str(output_dir),
            "cmd": cmd,
        }
        records.append(record)
        if result.returncode != 0 and not summary_path.is_file():
            _write_object_failure_summary(
                output_dir,
                record,
                "SubprocessFailed",
                f"Execution subprocess exited with return code {result.returncode}.",
            )
        _write_batch_summary(output_root, records)
        if result.returncode != 0 and not args.continue_on_error:
            raise SystemExit(result.returncode)

    _write_batch_summary(output_root, records)
    failures = [
        record for record in records if record["status"] in {"failed", "interrupted"}
    ]
    task_successes = [record for record in records if record["status"] == "task_success"]
    task_failures = [
        record for record in records if record["status"] == "task_failed_grasp"
    ]
    skipped_or_dry = [
        record for record in records if record["status"] in {"skipped", "dry_run"}
    ]
    print(
        f"batch complete: {len(task_successes)} task successes, "
        f"{len(task_failures)} task failures, {len(skipped_or_dry)} skipped/dry-run, "
        f"{len(failures)} process failures; weighted variants: "
        f"{_weighted_count(task_successes)} successes, "
        f"{_weighted_count(task_failures)} failures",
        flush=True,
    )
    if failures:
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
        script = Path(__file__).resolve().with_name("execute_generator_grasp.py")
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
        "success_count": sum(
            record["status"] in {"task_success", "skipped", "dry_run"}
            for record in records
        ),
        "task_failure_count": sum(
            record["status"] == "task_failed_grasp" for record in records
        ),
        "failure_count": sum(
            record["status"] in {"failed", "interrupted"} for record in records
        ),
        "variant_success_count": _weighted_count(
            record for record in records if record["status"] == "task_success"
        ),
        "variant_task_failure_count": _weighted_count(
            record for record in records if record["status"] == "task_failed_grasp"
        ),
        "variant_process_failure_count": _weighted_count(
            record
            for record in records
            if record["status"] in {"failed", "interrupted"}
        ),
        "variant_result_policy": (
            "For YCB IDs 63, 65, 70, 72, and 73, the representative execution "
            "result is applied to every variant of that ID."
        ),
    }
    (output_root / "batch_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_task_status(summary_path: Path) -> str | None:
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    execution = summary.get("execution")
    if isinstance(execution, dict):
        if execution.get("task_success") is True:
            return "success"
        if execution.get("task_success") is False:
            return "failed_grasp"
    status = summary.get("status")
    return status if isinstance(status, str) else None


def _batch_status_from_result(returncode: int, task_status: str | None) -> str:
    if returncode != 0:
        return "failed"
    if task_status == "success":
        return "task_success"
    if task_status == "failed_grasp":
        return "task_failed_grasp"
    return "ok"


def _variant_count(obj_id: int) -> int:
    return YCB_VARIANT_COUNTS.get(int(obj_id), 1)


def _weighted_count(records) -> int:
    return sum(int(record.get("variant_count", 1)) for record in records)


def _write_object_failure_summary(
    output_dir: Path,
    record: dict,
    error_type: str,
    error: str,
) -> None:
    payload = {
        "status": record["status"],
        "error_type": error_type,
        "error": error,
        "obj_id": record["obj_id"],
        "execute_script": record["execute_script"],
        "output_dir": record["output_dir"],
        "cmd": record["cmd"],
    }
    if "returncode" in record:
        payload["returncode"] = record["returncode"]
    if "elapsed_s" in record:
        payload["elapsed_s"] = record["elapsed_s"]
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
