"""Paired YCB benchmark: Panda gripper PPO versus Sharpa hybrid execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from gripper2dex.task.grasping import YCB_OBJECT_EXCLUSIONS, ycb_model_id_from_obj_id


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj-ids", type=int, nargs="*", default=None)
    parser.add_argument("--obj-id-start", type=int, default=None)
    parser.add_argument("--obj-id-end", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--ppo-arm-action-scale", type=float, default=0.2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "hybrid_args",
        nargs=argparse.REMAINDER,
        help="Extra hybrid evaluator arguments after --.",
    )
    return parser.parse_args()


def main() -> None:
    args = _args()
    obj_ids = _resolve_obj_ids(args)
    extra_hybrid_args = list(args.hybrid_args)
    if extra_hybrid_args and extra_hybrid_args[0] == "--":
        extra_hybrid_args = extra_hybrid_args[1:]
    args.output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for obj_id in obj_ids:
        for seed in args.seeds:
            pair_dir = args.output_root / f"obj_{obj_id:03d}_seed{seed}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            record = _run_pair(
                args, obj_id, seed, pair_dir, extra_hybrid_args
            )
            records.append(record)
            _write_summary(args.output_root, records, requested_pairs=len(obj_ids) * len(args.seeds))
            if record["process_failure"] and not args.continue_on_error:
                raise SystemExit(1)
    _write_summary(args.output_root, records, requested_pairs=len(obj_ids) * len(args.seeds))
    comparable = [record for record in records if record["comparable"]]
    print(
        f"paired benchmark complete: {len(comparable)}/{len(records)} comparable; "
        f"PPO={sum(r['ppo_success'] for r in comparable)}/{len(comparable)}, "
        f"Sharpa={sum(r['hybrid_success'] for r in comparable)}/{len(comparable)}",
        flush=True,
    )
    if any(record["process_failure"] for record in records):
        raise SystemExit(1)


def _run_pair(args, obj_id: int, seed: int, pair_dir: Path, extra_hybrid_args: list[str]) -> dict:
    ppo_result = pair_dir / "ppo" / "result.json"
    hybrid_result = pair_dir / "hybrid_sharpa" / "result.json"
    common = [
        "--checkpoint", str(args.checkpoint),
        "--obj-id", str(obj_id),
        "--seed", str(seed),
        "--steps", str(args.steps),
        "--ppo-arm-action-scale", str(args.ppo_arm_action_scale),
    ]
    commands = {
        "ppo": [
            sys.executable, "-m", "gripper2dex.scripts.eval_ppo_ycb",
            *common, "--output", str(ppo_result),
        ],
        "hybrid_sharpa": [
            sys.executable, "-m", "gripper2dex.scripts.eval_hybrid_sharpa",
            *common,
            "--generator-checkpoint", str(args.generator_checkpoint),
            "--output", str(hybrid_result),
            *(
                ["--segmentation-checkpoint", str(args.segmentation_checkpoint)]
                if args.segmentation_checkpoint is not None else []
            ),
            *extra_hybrid_args,
        ],
    }
    statuses = {}
    start = time.time()
    for method, command in commands.items():
        result_path = ppo_result if method == "ppo" else hybrid_result
        if args.skip_existing and _valid_result(result_path):
            statuses[method] = {"status": "skipped", "returncode": 0, "cmd": command}
            print(f"[skip] obj={obj_id} seed={seed} method={method}", flush=True)
            continue
        print("[run] " + " ".join(command), flush=True)
        if args.dry_run:
            statuses[method] = {"status": "dry_run", "returncode": 0, "cmd": command}
            continue
        log_path = pair_dir / method / "run.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=_repo_root(),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        statuses[method] = {
            "status": "ok" if completed.returncode == 0 and _valid_result(result_path) else "failed",
            "returncode": int(completed.returncode),
            "cmd": command,
            "log": str(log_path),
        }

    ppo = _read_json(ppo_result)
    hybrid = _read_json(hybrid_result)
    setting_match = _paired_setting_match(ppo, hybrid)
    comparable = ppo is not None and hybrid is not None and setting_match
    return {
        "obj_id": obj_id,
        "model_id": ycb_model_id_from_obj_id(obj_id),
        "seed": seed,
        "elapsed_s": time.time() - start,
        "methods": statuses,
        "process_failure": any(value["status"] == "failed" for value in statuses.values()),
        "setting_match": setting_match,
        "comparable": comparable,
        "ppo_success": bool(ppo.get("task_success")) if ppo is not None else False,
        "hybrid_success": bool(hybrid.get("task_success")) if hybrid is not None else False,
        "ppo_final_success": bool(ppo.get("final_task_success")) if ppo is not None else False,
        "hybrid_final_success": bool(hybrid.get("final_task_success")) if hybrid is not None else False,
        "ppo_result": str(ppo_result),
        "hybrid_result": str(hybrid_result),
    }


def _resolve_obj_ids(args) -> list[int]:
    ids = list(args.obj_ids or [])
    if args.obj_id_start is not None or args.obj_id_end is not None:
        if args.obj_id_start is None or args.obj_id_end is None:
            raise SystemExit("--obj-id-start and --obj-id-end must be provided together")
        if args.obj_id_end < args.obj_id_start:
            raise SystemExit("--obj-id-end must be >= --obj-id-start")
        ids.extend(range(args.obj_id_start, args.obj_id_end + 1))
    ids = list(dict.fromkeys(ids))
    if not ids:
        raise SystemExit("Provide --obj-ids or --obj-id-start/--obj-id-end")
    resolved = []
    for obj_id in ids:
        try:
            model_id = ycb_model_id_from_obj_id(obj_id)
        except ValueError as error:
            print(f"[skip-invalid] obj={obj_id}: {error}", flush=True)
            continue
        if model_id in YCB_OBJECT_EXCLUSIONS:
            print(f"[exclude] obj={obj_id} model={model_id}", flush=True)
            continue
        resolved.append(obj_id)
    if not resolved:
        raise SystemExit("No non-excluded YCB IDs remain")
    return resolved


def _paired_setting_match(ppo: dict | None, hybrid: dict | None) -> bool:
    if ppo is None or hybrid is None:
        return False
    return (
        ppo.get("obj_id") == hybrid.get("obj_id")
        and ppo.get("seed") == hybrid.get("seed")
        and ppo.get("object_support") == hybrid.get("object_support")
        and ppo.get("paired_scene") == hybrid.get("paired_scene")
        and ppo.get("step_budget") == hybrid.get("policy_step_budget", hybrid.get("policy_steps"))
        and ppo.get("ppo_arm_action_scale") == hybrid.get("ppo_arm_action_scale")
    )


def _write_summary(output_root: Path, records: list[dict], *, requested_pairs: int) -> None:
    comparable = [record for record in records if record["comparable"]]
    ppo_successes = sum(record["ppo_success"] for record in comparable)
    hybrid_successes = sum(record["hybrid_success"] for record in comparable)
    paired_both = sum(record["ppo_success"] and record["hybrid_success"] for record in comparable)
    hybrid_only = sum(not record["ppo_success"] and record["hybrid_success"] for record in comparable)
    ppo_only = sum(record["ppo_success"] and not record["hybrid_success"] for record in comparable)
    denominator = len(comparable)
    payload = {
        "requested_pair_count": requested_pairs,
        "completed_record_count": len(records),
        "comparable_pair_count": denominator,
        "ppo_success_count": ppo_successes,
        "ppo_success_rate": ppo_successes / denominator if denominator else None,
        "hybrid_success_count": hybrid_successes,
        "hybrid_success_rate": hybrid_successes / denominator if denominator else None,
        "absolute_success_rate_gain": (
            (hybrid_successes - ppo_successes) / denominator if denominator else None
        ),
        "paired_outcomes": {
            "both_success": paired_both,
            "hybrid_only_success": hybrid_only,
            "ppo_only_success": ppo_only,
            "both_failed": denominator - paired_both - hybrid_only - ppo_only,
        },
        "records": records,
    }
    (output_root / "batch_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _valid_result(path: Path) -> bool:
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("task_success"), bool):
        return False
    if data.get("method") == "ppo_gripper":
        video = data.get("video", {}).get("overview_camera")
        return isinstance(video, str) and Path(video).is_file()
    return True


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


if __name__ == "__main__":
    main()
