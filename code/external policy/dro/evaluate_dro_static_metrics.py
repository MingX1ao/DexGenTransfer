"""Evaluate native DRO-Grasp Allegro/Shadow checkpoints on Stage-1 datasets."""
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
from dro_adapter import DEFAULT_PYTHON, DEFAULT_REPO, dro_pose_to_robot, run_dro, validate_dro_runtime
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
from grasp_generator.retargeting.allegro import create_allegro_hand_left_spec
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter
from evaluate_static_metrics_datasets import (
    DATASETS, DEFAULT_ROOTS, _dataset_scale, _discover_objects, _load_dataset_mesh,
    _dexgraspnet_eval_ids, _place_mesh_on_table, _resolve_ycb_root, _summarize,
    _write_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hand", choices=("allegro", "shadowhand", "all"), default="all")
    p.add_argument("--dro-repo", type=Path, default=DEFAULT_REPO)
    p.add_argument("--dro-python", type=Path, default=DEFAULT_PYTHON)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    p.add_argument("--ycb-root", type=Path, default=None)
    p.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    p.add_argument("--egad-scale", type=float, default=1e-3)
    p.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    p.add_argument("--dexgraspnet-eval-list", type=Path, default=None,
                   help="Held-out DexGraspNet object list; if omitted, derive validation objects from the packed dataset.")
    p.add_argument("--dexgraspnet-packed-root", type=Path, default=Path(
        "/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"),
        help="Packed DexGraspNet dataset used to derive split_id==1 validation objects.")
    p.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    p.add_argument("--objects-per-dataset", type=int, default=0)
    p.add_argument("--num-proposals", type=int, default=1)
    p.add_argument("--optimization-steps", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--surface-samples-per-geometry", type=int, default=256)
    p.add_argument("--export-ply-count", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hands = ("allegro", "shadowhand") if args.hand == "all" else (args.hand,)
    for hand in hands:
        validate_dro_runtime(args.dro_repo, args.dro_python, hand)
    roots = {"ContactDB": args.contactdb_root, "YCB": _resolve_ycb_root(args.ycb_root),
             "EGAD": args.egad_root, "DexGraspNet": args.dexgraspnet_mesh_root}
    dgn_ids = _dexgraspnet_eval_ids(args) if "DexGraspNet" in args.datasets else set()
    objects = _discover_objects(args, roots, dgn_ids)
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for hand in hands:
        hand_type = "allegro_hand_left" if hand == "allegro" else "shadow_hand_right"
        spec = (create_allegro_hand_left_spec(
            urdf_path=args.hand_assets_root / "allegro_hand/allegro_hand_left_glb.urdf")
            if hand == "allegro" else
            get_hand_adapter(hand_type).create_spec(args.hand_assets_root))
        evaluator = MeshStaticEvaluator(robot_spec=spec, config=MeshStaticEvaluationConfig(
            surface_samples_per_geometry=args.surface_samples_per_geometry))
        exporter = UrdfVisualMeshExporter(spec.urdf_path)
        records = {dataset: [] for dataset in args.datasets}
        for dataset in args.datasets:
            selected = objects[dataset][:args.objects_per_dataset or None]
            progress = tqdm(selected, desc=f"DRO-{hand} {dataset}", unit="object")
            for index, (object_id, mesh_path) in enumerate(progress):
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
                _write_json(output / hand / "objects" / dataset / f"{object_id}.json", row)
        report = {"method": "DRO-Grasp", "hand": hand_type,
                  "checkpoint": str((args.dro_repo / f"ckpt/model/model_{hand}.pth").resolve()),
                  "native_embodiment": hand_type,
                  "input_contract": "complete_metric_bbox_centered_surface_512",
                  "summary": {name: _summarize(rows) for name, rows in records.items()},
                  "records": records}
        _write_json(output / hand / "report.json", report)
        summaries[hand] = report["summary"]
    print(json.dumps(summaries, indent=2, sort_keys=True))


def evaluate_object(args, hand, dataset, object_id, mesh_path, root, evaluator,
                    exporter, export, output):
    vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, root)
    vertices = vertices * float(_dataset_scale(dataset, args))
    center = ((vertices.min(0) + vertices.max(0)) * 0.5).astype(np.float32)
    centered = vertices - center
    mesh = trimesh.Trimesh(vertices=centered, faces=faces, process=False)
    seed = args.seed + int.from_bytes(
        hashlib.sha256(f"{dataset}:{object_id}".encode()).digest()[:4], "little")
    state = np.random.get_state(); np.random.seed(seed & 0xFFFFFFFF)
    try:
        points = trimesh.sample.sample_surface(mesh, 512)[0].astype(np.float32)
    finally:
        np.random.set_state(state)
    native = run_dro(points, hand=hand, python=args.dro_python, repo=args.dro_repo,
                     seed=seed, num_samples=args.num_proposals,
                     optimization_steps=args.optimization_steps, device=args.device)
    table_vertices = _place_mesh_on_table(vertices)
    table_shift = (table_vertices[0] - vertices[0]).astype(np.float32)
    canonical_origin = table_shift + center
    proposals = []
    for q in native:
        pose = dro_pose_to_robot(q, hand=hand,
            object_translation_world=canonical_origin,
            object_rotation_world=np.eye(3, dtype=np.float32))
        metrics = evaluator.evaluate(object_vertices=table_vertices, object_faces=faces,
            robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
            robot_joints=pose["robot_joints"])
        proposals.append((metrics, pose))
    metrics, pose = min(proposals, key=lambda item: item[0]["static_cost"])
    row = {"dataset": dataset, "object_id": object_id, "policy": "DRO-Grasp",
           "hand": pose["hand_type"], "seed": seed, "proposal_count": len(proposals),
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
            points + canonical_origin,
            np.tile(np.asarray((70, 150, 235), np.uint8), (len(points), 1)))
        row["visualization"] = str(directory)
    return row


if __name__ == "__main__":
    main()
