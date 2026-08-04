from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.rl.baseline import load_object_list, sha256_file, summarize_attempts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen generator with a zero robot residual."
    )
    parser.add_argument("--object-list", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet/meshdata"),
    )
    parser.add_argument("--hand-type", default="sharpa_wave_right")
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    objects = load_object_list(args.object_list)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "baseline_report.json"
    contract = _build_contract(args, objects)
    attempts = []
    if args.skip_existing and report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        _validate_resume_contract(previous["contract"], contract)
        contract = previous["contract"]
        attempts = previous.get("attempts", [])
    completed_keys = {
        (row["object_code"], int(row["seed"]))
        for row in attempts
        if row.get("status") == "completed"
    }
    for object_index, object_code in enumerate(objects):
        for seed in args.seeds:
            if (object_code, seed) in completed_keys:
                continue
            attempt_path = args.output_dir / "attempts" / f"object_{object_index:04d}_seed_{seed}.json"
            attempt_path.parent.mkdir(parents=True, exist_ok=True)
            command = _attempt_command(args, object_code, seed, attempt_path)
            print("[run] " + " ".join(command), flush=True)
            if args.dry_run:
                attempts.append({
                    "status": "dry_run",
                    "object_code": object_code,
                    "seed": seed,
                    "command": command,
                })
                continue

            started_at = time.perf_counter()
            result = subprocess.run(command, cwd=_repo_root(), check=False)
            process_elapsed_s = time.perf_counter() - started_at
            if result.returncode == 0 and attempt_path.is_file():
                row = {
                    "status": "completed",
                    "object_code": object_code,
                    "seed": seed,
                    "process_elapsed_s": process_elapsed_s,
                    "summary": json.loads(attempt_path.read_text(encoding="utf-8")),
                }
            else:
                row = {
                    "status": "process_error",
                    "object_code": object_code,
                    "seed": seed,
                    "returncode": result.returncode,
                    "process_elapsed_s": process_elapsed_s,
                    "command": command,
                }
            attempts.append(row)
            _write_report(report_path, contract, attempts)
            if row["status"] == "process_error" and not args.continue_on_error:
                raise SystemExit(result.returncode or 1)

    if args.dry_run:
        print(json.dumps(contract, indent=2), flush=True)
        return
    _write_report(report_path, contract, attempts)
    metrics = summarize_attempts(attempts)
    print(json.dumps(metrics, indent=2), flush=True)
    if metrics["process_failure_count"]:
        raise SystemExit(1)


def _build_contract(args: argparse.Namespace, objects: tuple[str, ...]) -> dict:
    executor_config = FreeHandExecutionConfig(
        lift_height_m=0.10,
        lift_steps=100,
    )
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": sys.executable,
        "env_id": "AnyGraspDexGraspNetPick-v1",
        "hand_type": args.hand_type,
        "robot_uid": get_hand_adapter(args.hand_type).robodex_free_hand_uid,
        "control_mode": "pd_joint_pos",
        "execution_mode": "free_hand_spawn_at_generated_root",
        "camera_names": ["base_camera", "side_camera"],
        "lift_height_m": 0.10,
        "lift_success_threshold_m": 0.025,
        "contact_checkpoint": None,
        "generator_checkpoint": _file_identity(args.generator_checkpoint),
        "segmentation_checkpoint": _file_identity(args.segmentation_checkpoint),
        "generator_weights": args.generator_weights,
        "diffusion_steps": args.diffusion_steps,
        "retarget_landmark_fit_steps": args.retarget_landmark_fit_steps,
        "generator_runtime": {
            "num_points": 8192,
            "segmentation_point_count": 2048,
            "source_depth_range_m": [0.0, 1.0],
            "segmentation_threshold": 0.5,
        },
        "executor": asdict(executor_config),
        "object_list": _file_identity(args.object_list),
        "objects": list(objects),
        "seeds": list(args.seeds),
        "dexgraspnet_mesh_root": str(args.dexgraspnet_mesh_root.resolve()),
        "dexgraspnet_mesh_scale": 0.1,
        "robodex_root": str(Path(args.robodex_root).resolve()),
        "action": "zero_robot_space_residual",
    }


def _attempt_command(args, object_code: str, seed: int, output: Path) -> list[str]:
    script = Path(__file__).resolve().parents[1] / "debug" / "debug_grasp_generator_rl_env.py"
    return [
        sys.executable, str(script),
        "--env-id", "AnyGraspDexGraspNetPick-v1",
        "--hand-type", args.hand_type,
        "--object-code", object_code,
        "--seed", str(seed),
        "--robodex-root", args.robodex_root,
        "--dexgraspnet-mesh-root", str(args.dexgraspnet_mesh_root),
        "--generator-checkpoint", str(args.generator_checkpoint),
        "--segmentation-checkpoint", str(args.segmentation_checkpoint),
        "--generator-weights", args.generator_weights,
        "--diffusion-steps", str(args.diffusion_steps),
        "--retarget-landmark-fit-steps", str(args.retarget_landmark_fit_steps),
        "--device", args.device,
        "--output", str(output),
    ]


def _file_identity(path: Path) -> dict[str, str]:
    resolved = path.expanduser().resolve()
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_repo_root(), capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _validate_resume_contract(previous: dict, current: dict) -> None:
    previous = {key: value for key, value in previous.items() if key != "created_at"}
    current = {key: value for key, value in current.items() if key != "created_at"}
    if previous != current:
        raise ValueError("existing baseline report has a different evaluation contract")


def _write_report(path: Path, contract: dict, attempts: list[dict]) -> None:
    payload = {
        "contract": contract,
        "metrics": summarize_attempts(attempts),
        "attempts": attempts,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


if __name__ == "__main__":
    main()
