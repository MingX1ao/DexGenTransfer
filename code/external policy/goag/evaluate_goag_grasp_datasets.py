"""Stage-2 GOAG grasp-and-lift evaluation over the four common datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
COMMON_ROOT = Path(__file__).resolve().parents[1] / "dexdiffuser"
sys.path.insert(0, str(COMMON_ROOT))

import evaluate_dexdiffuser_grasp_datasets as common
from grasp_generator.scripts.eval.evaluate_static_metrics_datasets import DATASETS, DEFAULT_ROOTS


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hand", choices=("allegro", "shadowhand"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    p.add_argument("--ycb-root", type=Path, default=None)
    p.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    p.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    p.add_argument("--dexgraspnet-eval-list", type=Path, default=None)
    p.add_argument("--dexgraspnet-packed-root", type=Path, default=Path(
        "/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"))
    p.add_argument("--egad-scale", type=float, default=1e-3)
    p.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    p.add_argument("--goag-repo", type=Path, default=Path("data/githubRepo/GOAG"))
    p.add_argument("--goag-data-root", type=Path, default=Path("data/githubRepo/GOAG_DATA"))
    p.add_argument("--goag-python", type=Path, default=Path(
        "/data/home/wjh/miniforge3/envs/grasp-generator/bin/python"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-objects-per-dataset", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--continue-on-error", action="store_true",
                   help="deprecated compatibility flag; evaluation always continues")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--object-static-friction", type=float, default=0.6)
    p.add_argument("--object-dynamic-friction", type=float, default=0.6)
    p.add_argument("--object-restitution", type=float, default=0.0)
    p.add_argument("--object-density", type=float, default=1000.0)
    p.add_argument("--support-height-m", type=float, default=0.10)
    p.add_argument("--support-half-size-m", type=float, nargs=2, default=(0.12, 0.12))
    p.add_argument("--support-thickness-m", type=float, default=0.01)
    p.add_argument("--worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("execute_args", nargs=argparse.REMAINDER)
    return p


def main() -> None:
    args = parser().parse_args()
    if args.worker_spec:
        run_worker(args)
    else:
        run_batch(args)


def run_batch(args) -> None:
    objects = common._discover_objects(args)
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    records = []
    for dataset in args.datasets:
        selected = objects[dataset][:args.max_objects_per_dataset or None]
        for spec in selected:
            directory = output / "objects" / dataset / common._safe_name(spec["object_id"])
            summary_path = directory / "summary.json"
            if args.skip_existing and summary_path.is_file():
                existing = json.loads(summary_path.read_text())
                source = existing.get("policy_input", {}).get("source")
                if source == "base_side_camera_partial_world_z_filtered":
                    records.append(common._record_from_summary(
                        spec, summary_path, launch_status="skipped"))
                    write_report(output, args, objects, records); continue
                print(f"[rerun stale input contract] {dataset}/{spec['object_id']}", flush=True)
            directory.mkdir(parents=True, exist_ok=True)
            worker = {**spec, "output_dir": str(directory),
                "seed": stable_seed(args.seed, dataset, spec["object_id"]),
                "support_height_m": args.support_height_m,
                "support_half_size_m": list(args.support_half_size_m),
                "support_thickness_m": args.support_thickness_m,
                "static_friction": args.object_static_friction,
                "dynamic_friction": args.object_dynamic_friction,
                "restitution": args.object_restitution, "density": args.object_density}
            spec_path = directory / "worker_spec.json"; write_json(spec_path, worker)
            command = [sys.executable, str(Path(__file__).resolve()), "--hand", args.hand,
                "--output-dir", str(output), "--worker-spec", str(spec_path),
                "--goag-repo", str(args.goag_repo), "--goag-data-root", str(args.goag_data_root),
                "--goag-python", str(args.goag_python), "--", *strip(args.execute_args)]
            print(f"[run] {dataset}/{spec['object_id']}", flush=True)
            start = time.time(); code = 0
            if not args.dry_run:
                code = subprocess.run(command, cwd=repo_root(), check=False).returncode
            if args.dry_run:
                record = {"dataset": dataset, "object_id": spec["object_id"], "status": "dry_run"}
            elif code != 0:
                record = {"dataset": dataset, "object_id": spec["object_id"], "status": "process_error"}
            elif summary_path.is_file():
                record = common._record_from_summary(spec, summary_path, launch_status="completed")
            else:
                record = {"dataset": dataset, "object_id": spec["object_id"], "status": "process_error"}
            record.update(returncode=code, elapsed_s=time.time() - start,
                          seed=worker["seed"], output_dir=str(directory), command=command)
            records.append(record); write_report(output, args, objects, records)
            # Dataset evaluation is exhaustive: per-object policy failures and
            # process errors are recorded in report.json without stopping later objects.
    print(json.dumps(write_report(output, args, objects, records)["summary"], indent=2))


def run_worker(args) -> None:
    spec = json.loads(args.worker_spec.read_text())
    import execute_goag_grasp as execute
    original_make = execute.make_grasping_env
    original_special = execute._ycb_object_specialization

    def specialization(obj_id):
        result = original_special(obj_id)
        result.update(use_suspended_support=spec["dataset"] == "YCB",
                      support_persists_for_episode=True,
                      support_half_size_xy_m=spec["support_half_size_m"])
        return result

    def make_env(env_id, obj_id, **kwargs):
        if spec["dataset"] == "YCB":
            import task.grasping as grasping
            grasping.ycb_model_id_from_obj_id = lambda _: str(spec["object_id"])
            return original_make(env_id, obj_id, **kwargs)
        injected = dict(kwargs, object_support_height_m=spec["support_height_m"],
            object_support_half_size_xy_m=tuple(spec["support_half_size_m"]),
            object_support_thickness_m=spec["support_thickness_m"],
            object_static_friction=spec["static_friction"],
            object_dynamic_friction=spec["dynamic_friction"],
            object_restitution=spec["restitution"], object_density=spec["density"])
        if spec["dataset"] == "DexGraspNet":
            injected.update(dexgraspnet_mesh_root=spec["mesh_root"],
                            dexgraspnet_mesh_scale=spec["mesh_scale"],
                            dexgraspnet_object_code=spec["object_id"])
        else:
            injected.update(direct_object_mesh_path=spec["mesh_path"],
                            direct_object_id=spec["object_id"],
                            direct_object_mesh_scale=spec["mesh_scale"], direct_object_dynamic=True)
        return original_make(common.ENV_ID, -1, **injected)

    execute.make_grasping_env = make_env; execute._ycb_object_specialization = specialization
    argv = ["execute_goag_grasp.py", "--hand", args.hand, "--output-dir", spec["output_dir"],
            "--obj-id", str(common._ycb_numeric_id(spec["object_id"]) if spec["dataset"] == "YCB" else 0),
            "--seed", str(spec["seed"]), "--goag-repo", str(args.goag_repo),
            "--goag-data-root", str(args.goag_data_root), "--goag-python", str(args.goag_python), "--execute"]
    if spec["dataset"] != "YCB":
        argv += ["--object-mesh-path", spec["mesh_path"],
                 "--object-mesh-scale", str(spec["mesh_scale"])]
    argv += strip(args.execute_args)
    old = sys.argv
    try: sys.argv = argv; execute.main()
    finally: sys.argv = old


def write_report(output, args, objects, records):
    summary = {}
    for dataset in args.datasets:
        rows = [r for r in records if r["dataset"] == dataset]
        completed = [r for r in rows if r["status"] in {"task_success", "task_failed_grasp"}]
        success = sum(r["status"] == "task_success" for r in completed)
        summary[dataset] = {"n_objects": len(objects[dataset]), "n_attempted": len(rows),
            "n_completed": len(completed), "n_success": success,
            "success_rate": success / len(completed) if completed else None,
            "n_process_errors": sum(r["status"] == "process_error" for r in rows)}
    report = {"stage": "free_hand_grasp_and_lift", "method": "GOAG",
              "hand": "allegro_hand_right" if args.hand == "allegro" else "shadow_hand_right",
              "one_grasp_per_object": True,
              "policy_input": "base_side_camera_partial_2048_with_estimated_normals",
              "default_max_contact_tries": 20,
              "tabletop_accessibility": "palm >= observed_bottom + 0.005m by default",
              "summary": summary, "records": records}
    write_json(output / "report.json", report); return report


def stable_seed(seed, dataset, object_id):
    return int.from_bytes(hashlib.sha256(f"{seed}:{dataset}:{object_id}".encode()).digest()[:4], "little") % 2**31


def strip(values): return values[1:] if values and values[0] == "--" else values
def repo_root(): return Path(__file__).resolve().parents[3]
def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__": main()
