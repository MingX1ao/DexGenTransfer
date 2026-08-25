"""Stage-2 DexDiffuser free-hand grasp-and-lift dataset evaluation.

The object sets and simulator settings match the local Stage-2 evaluator:
YCB uses ManiSkill actors/materials, ContactDB and EGAD use direct meshes, and
DexGraspNet uses native COACD assets from the held-out validation split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from grasp_generator.scripts.eval.evaluate_static_metrics_datasets import (
    DATASETS,
    DEFAULT_ROOTS,
    _dexgraspnet_eval_ids,
    _resolve_ycb_root,
)


ENV_ID = "AnyGraspDexGraspNetPick-v1"
DEFAULT_DEXDIFFUSER_PYTHON = Path(
    "/data/home/wjh/miniforge3/envs/dexdiff/bin/python"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument(
        "--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"]
    )
    parser.add_argument("--dexgraspnet-eval-list", type=Path, default=None)
    parser.add_argument(
        "--dexgraspnet-packed-root",
        type=Path,
        default=Path(
            "/mnt/ceph3/wjh/outputs/grasp_generator/"
            "dexgraspnet_robodex_world_rollouts"
        ),
    )
    parser.add_argument("--egad-scale", type=float, default=1e-3)
    parser.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    parser.add_argument("--object-static-friction", type=float, default=0.6)
    parser.add_argument("--object-dynamic-friction", type=float, default=0.6)
    parser.add_argument("--object-restitution", type=float, default=0.0)
    parser.add_argument("--object-density", type=float, default=1000.0)
    parser.add_argument("--support-height-m", type=float, default=0.10)
    parser.add_argument(
        "--support-half-size-m", type=float, nargs=2, default=(0.12, 0.12)
    )
    parser.add_argument("--support-thickness-m", type=float, default=0.01)
    parser.add_argument(
        "--dexdiffuser-python", type=Path, default=DEFAULT_DEXDIFFUSER_PYTHON
    )
    parser.add_argument(
        "--dexdiffuser-repo", type=Path, default=Path("data/githubRepo/DexDiffuser")
    )
    parser.add_argument("--dexdiffuser-checkpoint", type=Path, default=None)
    parser.add_argument("--dexdiffuser-steps", type=int, default=100)
    parser.add_argument(
        "--dexdiffuser-object-scale",
        type=float,
        choices=(0.06, 0.08, 0.10, 0.12, 0.15),
        default=0.10,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-objects-per-dataset", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-script", type=Path, default=None)
    parser.add_argument("--worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "execute_args",
        nargs=argparse.REMAINDER,
        help="Extra execute_dexdiffuser_grasp.py arguments after '--'.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_spec is not None:
        _run_worker(args)
    else:
        _run_batch(args)


def _run_batch(args: argparse.Namespace) -> None:
    _validate_args(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    execute_script = _resolve_execute_script(args.execute_script)
    objects = _discover_objects(args)
    records: list[dict[str, Any]] = []

    for dataset in args.datasets:
        selected = objects[dataset]
        if args.max_objects_per_dataset:
            selected = selected[: args.max_objects_per_dataset]
        for spec in selected:
            object_dir = output_dir / "objects" / dataset / _safe_name(spec["object_id"])
            summary_path = object_dir / "summary.json"
            if args.skip_existing and summary_path.is_file():
                record = _record_from_summary(spec, summary_path, launch_status="skipped")
                records.append(record)
                _write_report(output_dir, args, objects, records)
                print(f"[skip] {dataset}/{spec['object_id']}", flush=True)
                continue

            object_dir.mkdir(parents=True, exist_ok=True)
            worker_spec = {
                **spec,
                "output_dir": object_dir.as_posix(),
                "execute_script": execute_script.as_posix(),
                "seed": _stable_seed(args.seed, dataset, spec["object_id"]),
                "support_height_m": float(args.support_height_m),
                "support_half_size_m": list(args.support_half_size_m),
                "support_thickness_m": float(args.support_thickness_m),
                "static_friction": float(args.object_static_friction),
                "dynamic_friction": float(args.object_dynamic_friction),
                "restitution": float(args.object_restitution),
                "density": float(args.object_density),
            }
            spec_path = object_dir / "worker_spec.json"
            _write_json(spec_path, worker_spec)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--output-dir",
                str(output_dir),
                "--worker-spec",
                str(spec_path),
                "--dexdiffuser-python",
                str(args.dexdiffuser_python),
                "--dexdiffuser-repo",
                str(args.dexdiffuser_repo),
                "--dexdiffuser-steps",
                str(args.dexdiffuser_steps),
                "--dexdiffuser-object-scale",
                str(args.dexdiffuser_object_scale),
            ]
            if args.dexdiffuser_checkpoint is not None:
                cmd.extend(
                    ["--dexdiffuser-checkpoint", str(args.dexdiffuser_checkpoint)]
                )
            cmd.extend(["--", *_strip_separator(args.execute_args)])
            print(f"[run] {dataset}/{spec['object_id']}", flush=True)
            start = time.time()
            returncode = 0
            if not args.dry_run:
                returncode = subprocess.run(
                    cmd, cwd=_repo_root(), check=False
                ).returncode
            elapsed_s = time.time() - start
            if args.dry_run:
                record = {
                    "dataset": dataset,
                    "object_id": spec["object_id"],
                    "status": "dry_run",
                    "launch_status": "dry_run",
                }
            elif returncode != 0:
                record = {
                    "dataset": dataset,
                    "object_id": spec["object_id"],
                    "status": "process_error",
                    "launch_status": "completed",
                }
                process_summary = (
                    json.loads(summary_path.read_text(encoding="utf-8"))
                    if summary_path.is_file()
                    else {
                        "status": "process_error",
                        "dataset": dataset,
                        "object_id": spec["object_id"],
                    }
                )
                process_summary.update(
                    stage2_process_error=True,
                    stage2_process_returncode=int(returncode),
                )
                _write_json(summary_path, process_summary)
            elif summary_path.is_file():
                record = _record_from_summary(
                    spec, summary_path, launch_status="completed"
                )
            else:
                record = {
                    "dataset": dataset,
                    "object_id": spec["object_id"],
                    "status": "process_error",
                    "launch_status": "completed",
                }
                _write_json(
                    summary_path,
                    {
                        "status": "process_error",
                        "dataset": dataset,
                        "object_id": spec["object_id"],
                        "returncode": int(returncode),
                    },
                )
            record.update(
                returncode=int(returncode),
                elapsed_s=elapsed_s,
                seed=worker_spec["seed"],
                output_dir=object_dir.as_posix(),
                command=cmd,
            )
            records.append(record)
            _write_report(output_dir, args, objects, records)
            if returncode != 0 and not args.continue_on_error:
                raise SystemExit(returncode)

    report = _write_report(output_dir, args, objects, records)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


def _run_worker(args: argparse.Namespace) -> None:
    spec = json.loads(args.worker_spec.read_text(encoding="utf-8"))
    import execute_dexdiffuser_grasp as execute

    original_make_env = execute.make_grasping_env
    original_specialization = execute._ycb_object_specialization

    def dataset_specialization(obj_id: int) -> dict[str, object]:
        result = original_specialization(obj_id)
        result.update(
            use_suspended_support=spec["dataset"] == "YCB",
            support_persists_for_episode=True,
            support_half_size_xy_m=list(spec["support_half_size_m"]),
        )
        return result

    def make_dataset_env(env_id: str, obj_id: int, **kwargs):
        dataset = spec["dataset"]
        if dataset == "YCB":
            import task.grasping as grasping

            exact_model_id = str(spec["object_id"])
            grasping.ycb_model_id_from_obj_id = lambda _obj_id: exact_model_id
            return original_make_env(env_id, obj_id, **kwargs)

        injected = dict(kwargs)
        injected.update(
            object_support_height_m=float(spec["support_height_m"]),
            object_support_half_size_xy_m=tuple(spec["support_half_size_m"]),
            object_support_thickness_m=float(spec["support_thickness_m"]),
            object_static_friction=float(spec["static_friction"]),
            object_dynamic_friction=float(spec["dynamic_friction"]),
            object_restitution=float(spec["restitution"]),
            object_density=float(spec["density"]),
        )
        if dataset == "DexGraspNet":
            injected.update(
                dexgraspnet_mesh_root=spec["mesh_root"],
                dexgraspnet_mesh_scale=float(spec["mesh_scale"]),
                dexgraspnet_object_code=spec["object_id"],
            )
        else:
            injected.update(
                direct_object_mesh_path=spec["mesh_path"],
                direct_object_id=spec["object_id"],
                direct_object_mesh_scale=float(spec["mesh_scale"]),
                direct_object_dynamic=True,
            )
        return original_make_env(ENV_ID, -1, **injected)

    execute.make_grasping_env = make_dataset_env
    execute._ycb_object_specialization = dataset_specialization
    worker_argv = [
        str(spec["execute_script"]),
        "--output-dir",
        str(spec["output_dir"]),
        "--obj-id",
        str(_ycb_numeric_id(spec["object_id"]) if spec["dataset"] == "YCB" else 0),
        "--seed",
        str(spec["seed"]),
        "--object-suspension-height-m",
        str(spec["support_height_m"]),
        "--dexdiffuser-python",
        str(args.dexdiffuser_python),
        "--dexdiffuser-repo",
        str(args.dexdiffuser_repo),
        "--dexdiffuser-steps",
        str(args.dexdiffuser_steps),
        "--dexdiffuser-object-scale",
        str(args.dexdiffuser_object_scale),
        "--execute",
    ]
    if args.dexdiffuser_checkpoint is not None:
        worker_argv.extend(
            ["--dexdiffuser-checkpoint", str(args.dexdiffuser_checkpoint)]
        )
    if spec["dataset"] != "YCB":
        worker_argv.extend(
            [
                "--object-mesh-path",
                str(spec["mesh_path"]),
                "--object-mesh-scale",
                str(spec["mesh_scale"]),
                "--object-pose-origin",
                "mesh-origin",
            ]
        )
    worker_argv.extend(_strip_separator(args.execute_args))
    old_argv = sys.argv
    try:
        sys.argv = worker_argv
        execute.main()
    finally:
        sys.argv = old_argv

    summary_path = Path(spec["output_dir"]) / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["stage2_dataset"] = {
            key: spec[key]
            for key in (
                "dataset",
                "object_id",
                "mesh_path",
                "mesh_scale",
                "static_friction",
                "dynamic_friction",
                "restitution",
                "density",
                "support_height_m",
            )
            if key in spec
        }
        if spec["dataset"] == "YCB":
            summary["stage2_dataset"]["material"] = (
                "ManiSkill built-in (not overridden)"
            )
        _write_json(summary_path, summary)


def _discover_objects(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    roots = {
        "ContactDB": args.contactdb_root.expanduser().resolve(),
        "YCB": _resolve_ycb_root(args.ycb_root),
        "EGAD": args.egad_root.expanduser().resolve(),
        "DexGraspNet": args.dexgraspnet_mesh_root.expanduser().resolve(),
    }
    contactdb = [
        _mesh_spec("ContactDB", path.parent.name, path, 1.0)
        for path in roots["ContactDB"].glob("*/*.stl")
        if path.stem == path.parent.name
    ]
    ycb = [
        {
            "dataset": "YCB",
            "object_id": path.parent.name,
            "mesh_path": path.as_posix(),
            "mesh_scale": 1.0,
        }
        for path in roots["YCB"].glob("*/textured.obj")
    ]
    if not ycb:
        ycb = [
            {
                "dataset": "YCB",
                "object_id": path.parent.parent.name,
                "mesh_path": path.as_posix(),
                "mesh_scale": 1.0,
            }
            for path in roots["YCB"].glob("*/poisson/nontextured.stl")
        ]
    egad = [
        _mesh_spec("EGAD", path.stem, path, args.egad_scale)
        for path in roots["EGAD"].glob("*.obj")
    ]
    dexgraspnet = []
    if "DexGraspNet" in args.datasets:
        dexgraspnet = [
            {
                "dataset": "DexGraspNet",
                "object_id": object_id,
                "mesh_path": (
                    roots["DexGraspNet"] / object_id / "coacd" / "decomposed.obj"
                ).as_posix(),
                "mesh_root": roots["DexGraspNet"].as_posix(),
                "mesh_scale": float(args.dexgraspnet_scale),
            }
            for object_id in _dexgraspnet_eval_ids(args)
        ]
    result = {
        "ContactDB": sorted(contactdb, key=lambda row: row["object_id"]),
        "YCB": sorted(ycb, key=lambda row: row["object_id"]),
        "EGAD": sorted(egad, key=lambda row: row["object_id"]),
        "DexGraspNet": sorted(dexgraspnet, key=lambda row: row["object_id"]),
    }
    for dataset in args.datasets:
        if not result[dataset]:
            raise FileNotFoundError(f"no {dataset} objects found under {roots[dataset]}")
        missing = [
            row["mesh_path"]
            for row in result[dataset]
            if not Path(row["mesh_path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"missing {dataset} meshes: {missing[:10]}")
    return result


def _mesh_spec(dataset: str, object_id: str, path: Path, scale: float) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "object_id": object_id,
        "mesh_path": path.resolve().as_posix(),
        "mesh_scale": float(scale),
    }


def _record_from_summary(
    spec: dict[str, Any], path: Path, *, launch_status: str
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    task_success = payload.get("task_success")
    if payload.get("stage2_process_error") is True:
        status = "process_error"
    elif task_success is True:
        status = "task_success"
    elif task_success is False:
        status = "task_failed_grasp"
    else:
        status = "process_error" if payload.get("status") == "process_error" else "ok"
    return {
        "dataset": spec["dataset"],
        "object_id": spec["object_id"],
        "status": status,
        "launch_status": launch_status,
        "task_success": task_success,
        "output_dir": path.parent.as_posix(),
    }


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    objects: dict[str, list[dict[str, Any]]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries = {}
    for dataset in args.datasets:
        rows = [row for row in records if row["dataset"] == dataset]
        completed = [
            row
            for row in rows
            if row["status"] in {"task_success", "task_failed_grasp"}
        ]
        successes = sum(row["status"] == "task_success" for row in completed)
        summaries[dataset] = {
            "n_objects": len(objects[dataset]),
            "n_attempted": len(rows),
            "n_completed": len(completed),
            "n_success": successes,
            "success_rate": None if not completed else successes / len(completed),
            "n_process_errors": sum(row["status"] == "process_error" for row in rows),
        }
    report = {
        "stage": "free_hand_grasp_and_lift",
        "method": "DexDiffuser",
        "hand": "allegro_hand_right",
        "one_grasp_per_object": True,
        "dexdiffuser_checkpoint": (
            args.dexdiffuser_checkpoint.expanduser().resolve().as_posix()
            if args.dexdiffuser_checkpoint is not None
            else (
                args.dexdiffuser_repo.expanduser().resolve()
                / "ckpts/sampler/model_200.pth"
            ).as_posix()
        ),
        "dexgraspnet_split": "validation_only",
        "ycb_material_policy": "ManiSkill built-in; no friction override",
        "other_object_material": {
            "static_friction": float(args.object_static_friction),
            "dynamic_friction": float(args.object_dynamic_friction),
            "restitution": float(args.object_restitution),
            "density": float(args.object_density),
        },
        "support": {
            "height_m": float(args.support_height_m),
            "half_size_m": list(args.support_half_size_m),
            "thickness_m": float(args.support_thickness_m),
            "collision_policy": "object_only; hand does not collide",
        },
        "summary": summaries,
        "records": records,
    }
    _write_json(output_dir / "report.json", report)
    return report


def _validate_args(args: argparse.Namespace) -> None:
    if args.max_objects_per_dataset < 0:
        raise ValueError("--max-objects-per-dataset must be non-negative")
    if min(
        args.egad_scale,
        args.dexgraspnet_scale,
        args.object_density,
        args.support_thickness_m,
        *args.support_half_size_m,
    ) <= 0.0:
        raise ValueError("mesh scales, density, and support dimensions must be positive")
    if min(args.object_static_friction, args.object_dynamic_friction) < 0.0:
        raise ValueError("friction coefficients must be non-negative")
    if args.object_restitution < 0.0 or args.support_height_m < 0.0:
        raise ValueError("restitution and support height must be non-negative")
    if args.dexdiffuser_steps <= 0:
        raise ValueError("--dexdiffuser-steps must be positive")


def _resolve_execute_script(requested: Path | None) -> Path:
    path = requested or Path(__file__).with_name("execute_dexdiffuser_grasp.py")
    path = path if path.is_absolute() else _repo_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"execute script not found: {path}")
    return path.resolve()


def _stable_seed(seed: int, dataset: str, object_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{dataset}:{object_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31)


def _ycb_numeric_id(object_id: str) -> int:
    return int(object_id.split("_", 1)[0].split("-", 1)[0])


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_")


def _strip_separator(values: list[str]) -> list[str]:
    return values[1:] if values and values[0] == "--" else values


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
