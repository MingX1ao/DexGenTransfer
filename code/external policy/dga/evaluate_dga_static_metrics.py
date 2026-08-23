"""Batch static evaluation of DexGrasp-Anything results on local datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import trimesh

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from dexgrasp_anything_adapter import infer_direct, shadow_pose_from_q
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
EVAL_DIR = CODE_ROOT / "grasp_generator" / "scripts" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from evaluate_static_metrics_datasets import (
    DATASETS, DEFAULT_ROOTS, _discover_objects, _load_dataset_mesh, _dataset_scale,
    _place_mesh_on_table, _summarize, _resolve_ycb_root, _write_json,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dga-repo", type=Path, default=Path("data/githubRepo/DexGrasp-Anything"))
    p.add_argument("--dga-checkpoint-dir", type=Path, default=Path("data/githubRepo/DexGrasp-Anything/ckpt"))
    p.add_argument("--dga-python", type=Path, default=Path("/data/home/wjh/miniforge3/envs/dga/bin/python"))
    p.add_argument("--dga-output-dir", type=Path, default=Path("outputs/external_policy/dga/inference"))
    p.add_argument("--dga-dataset", default="DexGraspNet")
    p.add_argument("--dga-dataset-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    p.add_argument("--ycb-root", type=Path, default=None)
    p.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    p.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    p.add_argument("--objects-per-dataset", type=int, default=0,
                   help="Objects to export/score; 0 scores every discovered object.")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--translation-scale", type=float, default=1.0)
    p.add_argument("--surface-samples-per-geometry", type=int, default=256)
    p.add_argument("--continue-on-error", action="store_true")
    args = p.parse_args()
    adapter = get_hand_adapter("shadow_hand_right")
    spec = adapter.create_spec(args.hand_assets_root)
    evaluator = MeshStaticEvaluator(robot_spec=spec, config=MeshStaticEvaluationConfig(
        surface_samples_per_geometry=args.surface_samples_per_geometry))
    roots = {"ContactDB": args.contactdb_root, "YCB": _resolve_ycb_root(args.ycb_root),
             "EGAD": args.egad_root, "DexGraspNet": args.dexgraspnet_mesh_root}
    dga_ids = {path.name for path in roots["DexGraspNet"].iterdir() if path.is_dir()}
    objects = _discover_objects(args, roots, dga_ids)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    records = {name: [] for name in args.datasets}
    for dataset in args.datasets:
        selected = objects[dataset]
        if args.objects_per_dataset > 0:
            selected = selected[:args.objects_per_dataset]
        for object_id, mesh_path in selected:
            try:
                vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, roots[dataset])
                vertices = _place_mesh_on_table(vertices * _dataset_scale(dataset, args))
                np.random.seed(hash((dataset, object_id)) & 0xFFFFFFFF)
                mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                points, face_index = mesh.sample(2048, return_index=True)
                normals = mesh.face_normals[face_index]
                q = infer_direct(points_with_normals=np.concatenate((points, normals), axis=1),
                    repo=args.dga_repo, checkpoint=args.dga_checkpoint_dir / "model.pth",
                    python=args.dga_python, output=out / "inference" / f"{dataset}_{object_id}.npy")
                pose = shadow_pose_from_q(q)
                metrics = evaluator.evaluate(object_vertices=vertices, object_faces=faces,
                    robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
                    robot_joints=pose["robot_joints"])
                row = {"dataset": dataset, "object_id": object_id,
                       "mesh_path": str(mesh_path), "source": pose["source"],
                       "sample": args.sample, "metrics": metrics}
            except Exception as exc:
                if not args.continue_on_error: raise
                row = {"dataset": dataset, "object_id": object_id,
                       "error": f"{type(exc).__name__}: {exc}"}
            records[dataset].append(row)
            _write_json(out / "objects" / dataset / f"{object_id}.json", row)
    report = {"method": "DexGrasp-Anything", "hand": "shadow_hand_right",
              "dga_checkpoint": str((args.dga_checkpoint_dir / "model.pth").resolve()),
              "summary": {name: _summarize(rows) for name, rows in records.items()},
              "records": records}
    _write_json(out / "report.json", report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
