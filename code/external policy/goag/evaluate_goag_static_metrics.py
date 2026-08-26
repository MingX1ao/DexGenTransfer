"""Run GOAG Shadow/Allegro checkpoints on the common Stage-1 datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from tqdm import tqdm

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
EVAL_ROOT = CODE_ROOT / "grasp_generator/scripts/eval"
sys.path.insert(0, str(EVAL_ROOT))

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from goag_adapter import (
    DEFAULT_DATA_ROOT, DEFAULT_PYTHON, GoagPolicyFailure, goag_pose_to_robot,
    run_goag, validate_goag_runtime,
)
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter
from evaluate_static_metrics_datasets import (
    DATASETS, DEFAULT_ROOTS, _dataset_scale, _discover_objects, _load_dataset_mesh,
    _dexgraspnet_eval_ids, _place_mesh_on_table, _resolve_ycb_root, _summarize,
    _write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=("allegro", "shadowhand", "all"), default="all")
    parser.add_argument("--goag-repo", type=Path, default=Path("data/githubRepo/GOAG"))
    parser.add_argument("--goag-data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--goag-python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument("--egad-scale", type=float, default=1e-3)
    parser.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    parser.add_argument("--dexgraspnet-eval-list", type=Path, default=None,
                        help="Held-out DexGraspNet object list; if omitted, derive validation objects from the packed dataset.")
    parser.add_argument("--dexgraspnet-packed-root", type=Path, default=Path(
        "/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"),
                        help="Packed DexGraspNet dataset used to derive split_id==1 validation objects.")
    parser.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    parser.add_argument("--objects-per-dataset", type=int, default=0)
    parser.add_argument("--mesh-point-count", type=int, default=2048)
    parser.add_argument("--num-proposals", type=int, default=1)
    parser.add_argument("--radius", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--max-contact-tries", type=int, default=20,
                        help="maximum latent contact proposals per root pose (default: 20)")
    parser.add_argument("--surface-samples-per-geometry", type=int, default=256)
    parser.add_argument("--export-ply-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true",
                        help="reuse existing per-object JSON records and resume missing objects")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hands = ("allegro", "shadowhand") if args.hand == "all" else (args.hand,)
    for hand in hands:
        validate_goag_runtime(args.goag_repo, args.goag_data_root, hand,
                              args.hand_assets_root)
    roots = {"ContactDB": args.contactdb_root, "YCB": _resolve_ycb_root(args.ycb_root),
             "EGAD": args.egad_root, "DexGraspNet": args.dexgraspnet_mesh_root}
    dgn_ids = _dexgraspnet_eval_ids(args) if "DexGraspNet" in args.datasets else set()
    objects = _discover_objects(args, roots, dgn_ids)
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for hand in hands:
        hand_type = "allegro_hand_right" if hand == "allegro" else "shadow_hand_right"
        spec = get_hand_adapter(hand_type).create_spec(args.hand_assets_root)
        evaluator = MeshStaticEvaluator(robot_spec=spec, config=MeshStaticEvaluationConfig(
            surface_samples_per_geometry=args.surface_samples_per_geometry))
        exporter = UrdfVisualMeshExporter(spec.urdf_path)
        records = {dataset: [] for dataset in args.datasets}
        for dataset in args.datasets:
            selected = objects[dataset]
            if args.objects_per_dataset > 0:
                selected = selected[:args.objects_per_dataset]
            progress = tqdm(selected, desc=f"GOAG-{hand} {dataset}", unit="object")
            for index, (object_id, mesh_path) in enumerate(progress):
                record_path = output / hand / "objects" / dataset / f"{object_id}.json"
                if args.skip_existing and record_path.is_file():
                    row = json.loads(record_path.read_text(encoding="utf-8"))
                    if "error" not in row:
                        records[dataset].append(row)
                        continue
                try:
                    row = evaluate_object(args, hand, dataset, object_id, mesh_path,
                                          roots[dataset], evaluator, exporter,
                                          index < args.export_ply_count, output)
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    row = {"dataset": dataset, "object_id": object_id,
                           "error": f"{type(exc).__name__}: {exc}"}
                records[dataset].append(row)
                _write_json(record_path, row)
        report = {"method": "GOAG", "hand": hand_type,
                  "checkpoint_pair": _checkpoint_paths(args.goag_repo, hand),
                  "hand_geometry": str(spec.urdf_path.resolve()),
                  "hand_geometry_adaptation": (
                      "GOAG optimization uses the same local right-hand URDF as evaluation; "
                      "Shadow uses a palm-root temporary view and neutral wrists at export"
                  ),
                  "input_contract": "complete_metric_object_surface_2048_with_outward_normals",
                  "summary": {name: _summarize(rows) for name, rows in records.items()},
                  "records": records}
        _write_json(output / hand / "report.json", report)
        reports[hand] = report["summary"]
    print(json.dumps(reports, indent=2, sort_keys=True))


def evaluate_object(args, hand, dataset, object_id, mesh_path, root, evaluator,
                    exporter, export, output):
    vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, root)
    vertices = vertices * float(_dataset_scale(dataset, args))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    digest = hashlib.sha256(f"{dataset}:{object_id}".encode()).digest()
    seed = args.seed + int.from_bytes(digest[:4], "little")
    # trimesh's surface sampler uses NumPy's global RNG.
    state = np.random.get_state(); np.random.seed(seed & 0xFFFFFFFF)
    try:
        points, face_indices = trimesh.sample.sample_surface(mesh, args.mesh_point_count)
    finally:
        np.random.set_state(state)
    normals = mesh.face_normals[face_indices]
    policy_input = np.concatenate((points, normals), axis=1).astype(np.float32)
    try:
        native = run_goag(policy_input, hand=hand, data_root=args.goag_data_root,
                          hand_assets_root=args.hand_assets_root,
                          python=args.goag_python, repo=args.goag_repo, seed=seed,
                          num_samples=args.num_proposals, radius=args.radius,
                          max_iterations=args.max_iterations,
                          max_contact_tries=args.max_contact_tries,
                          min_palm_height_above_bottom=-1e6)
    except GoagPolicyFailure:
        return {"dataset": dataset, "object_id": object_id, "policy": "GOAG",
                "hand": hand, "seed": seed, "proposal_count": 0,
                "native_qpos": None, "policy_failure": True,
                "failure_reason": "no_force_closure_proposal",
                "metrics": _failed_policy_metrics()}
    table_vertices = _place_mesh_on_table(vertices)
    object_translation = (table_vertices[0] - vertices[0]).astype(np.float32)
    proposals = []
    for q in native:
        pose = goag_pose_to_robot(q, hand=hand,
            object_translation_world=object_translation,
            object_rotation_world=np.eye(3, dtype=np.float32))
        metrics = evaluator.evaluate(object_vertices=table_vertices, object_faces=faces,
            robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
            robot_joints=pose["robot_joints"])
        proposals.append((metrics, pose))
    metrics, pose = min(proposals, key=lambda item: item[0]["static_cost"])
    row = {"dataset": dataset, "object_id": object_id, "policy": "GOAG",
           "hand": hand, "seed": seed, "proposal_count": len(proposals),
           "native_qpos": pose["native_qpos"].tolist(), "metrics": metrics}
    if export:
        directory = output / hand / "exports" / dataset / object_id
        directory.mkdir(parents=True, exist_ok=True)
        hand_vertices, hand_faces = exporter.mesh_for_pose(
            joint_names=pose["robot_joint_names"], joints=pose["robot_joints"],
            trans=pose["robot_trans"], global_orient=pose["robot_global_orient"])
        write_colored_mesh_ply(directory / "robot_hand.ply", hand_vertices, hand_faces,
            np.tile(np.asarray((90, 170, 235), np.uint8), (len(hand_vertices), 1)))
        write_colored_mesh_ply(directory / "object_mesh.ply", table_vertices, faces,
            np.tile(np.asarray((180, 180, 180), np.uint8), (len(table_vertices), 1)))
        write_colored_point_cloud_ply(directory / "policy_input_points.ply",
            points + object_translation,
            np.tile(np.asarray((70, 150, 235), np.uint8), (len(points), 1)))
        row["visualization"] = str(directory)
    return row


def _failed_policy_metrics():
    """Represent a policy-level miss as a worst-case Stage-1 metric sample."""
    raw_names = (
        "contact_distance_m", "force_closure_epsilon", "object_penetration_m",
        "object_max_penetration_m", "object_raw_penetration_m",
        "object_raw_max_penetration_m", "self_penetration_m",
        "joint_limit_violation",
    )
    metric_names = (
        "contact_distance", "force_closure", "object_penetration",
        "self_penetration", "joint_limits",
    )
    validity_names = (
        "contact_feasible", "force_closure", "object_penetration",
        "self_penetration", "joint_limits",
    )
    return {
        "static_cost": 1.0,
        "static_valid": False,
        "raw": {name: 1.0 for name in raw_names},
        "penalties": {name: 1.0 for name in metric_names},
        "validity": {name: False for name in validity_names},
        "policy_failure": True,
        "failure_reason": "no_force_closure_proposal",
    }


def _checkpoint_paths(repo: Path, hand: str) -> list[str]:
    return [str((repo / f"logs/{hand}_{model}_0801/ckpts_dir/"
                 f"{hand}_{model}_0801_state_dict.pth").resolve())
            for model in ("cvae", "pointnet")]


if __name__ == "__main__":
    main()
