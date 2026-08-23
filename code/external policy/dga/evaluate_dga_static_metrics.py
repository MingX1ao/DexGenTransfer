"""Batch static evaluation of DexGrasp-Anything results on local datasets."""
from __future__ import annotations

import argparse
import json
import sys
import pickle
from pathlib import Path
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from dexgrasp_anything_adapter import infer_direct, load_policy_object_points, shadow_pose_from_q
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
    p.add_argument("--dga-dataset-root", type=Path, default=Path("data/DGA_eval_datasets"),
                   help="Root containing one DGA-compatible object_pcds_nors.pkl per dataset.")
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
        policy_root = (args.dga_dataset_root / dataset).resolve()
        pcd_path = policy_root / "object_pcds_nors.pkl"
        if not pcd_path.is_file():
            raise FileNotFoundError(f"missing official DGA point cloud: {pcd_path}")
        with pcd_path.open("rb") as handle:
            policy_objects = set(pickle.load(handle))
        selected = [(object_id, mesh_path) for object_id, mesh_path in objects[dataset]
                    if object_id in policy_objects]
        if not selected:
            raise ValueError(f"no evaluation meshes overlap {pcd_path}")
        if args.objects_per_dataset > 0:
            selected = selected[:args.objects_per_dataset]
        for object_id, mesh_path in selected:
            try:
                vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, roots[dataset])
                vertices = _place_mesh_on_table(vertices * _dataset_scale(dataset, args))
                policy_input = load_policy_object_points(policy_root, object_id,
                                                         seed=0, num_points=2048)
                q = infer_direct(points_with_normals=policy_input,
                    repo=args.dga_repo, checkpoint=args.dga_checkpoint_dir / "model.pth",
                    python=args.dga_python, output=out / "inference" / f"{dataset}_{object_id}.npy")
                pose = shadow_pose_from_q(q)
                metrics = evaluator.evaluate(object_vertices=vertices, object_faces=faces,
                    robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
                    robot_joints=pose["robot_joints"])
                row = {"dataset": dataset, "object_id": object_id,
                       "mesh_path": str(mesh_path), "source": pose["source"],
                       "sample": args.sample, "metrics": metrics,
                       "policy_input": str(pcd_path),
                       "policy_input_source": "official_object_pcds_nors.pkl_seed0_permutation"}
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
