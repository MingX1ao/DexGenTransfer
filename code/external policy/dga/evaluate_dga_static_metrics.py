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
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter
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
    p.add_argument("--dga-gpu", type=int, default=0,
                   help="CUDA device index used by the DGA inference worker.")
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
    p.add_argument("--egad-scale", type=float, default=1e-3,
                   help="Convert EGAD source OBJ millimetres to metres.")
    p.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    p.add_argument("--dexgraspnet-scale", type=float, default=0.1,
                   help="Match the DGA DexGraspNet mesh scale contract.")
    p.add_argument("--objects-per-dataset", type=int, default=0,
                   help="Objects to export/score; 0 scores every discovered object.")
    p.add_argument("--export-ply-count", type=int, default=10,
                   help="Export visual PLYs for the first N objects per dataset; 0 disables export.")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--translation-scale", type=float, default=1.0)
    p.add_argument("--surface-samples-per-geometry", type=int, default=256)
    p.add_argument("--continue-on-error", action="store_true")
    args = p.parse_args()
    adapter = get_hand_adapter("shadow_hand_right")
    spec = adapter.create_spec(args.hand_assets_root)
    evaluator = MeshStaticEvaluator(robot_spec=spec, config=MeshStaticEvaluationConfig(
        surface_samples_per_geometry=args.surface_samples_per_geometry))
    robot_mesh_exporter = UrdfVisualMeshExporter(spec.urdf_path)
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
            policy_data = pickle.load(handle)
        policy_objects = set(policy_data)
        selected = [(object_id, mesh_path) for object_id, mesh_path in objects[dataset]
                    if object_id in policy_objects]
        if not selected:
            raise ValueError(f"no evaluation meshes overlap {pcd_path}")
        if args.objects_per_dataset > 0:
            selected = selected[:args.objects_per_dataset]
        for index, (object_id, mesh_path) in enumerate(selected):
            try:
                vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, roots[dataset])
                vertices = vertices * _dataset_scale(dataset, args)
                table_vertices = _place_mesh_on_table(vertices)
                # DGA predicts in the canonical mesh frame used by
                # object_pcds_nors.pkl. Static evaluation places that mesh on
                # the table, so the identical rigid translation must also be
                # applied to the predicted hand and exported policy points.
                object_translation_world = (table_vertices[0] - vertices[0]).astype(np.float32)
                vertices = table_vertices
                policy_input = load_policy_object_points(policy_root, object_id,
                                                         seed=0, num_points=2048)
                # Catch unit mismatches before inference. The generated DGA
                # pkl and evaluation mesh must represent the same metric
                # object, up to sampling noise.
                policy_extent = np.ptp(np.asarray(policy_data[object_id])[:, :3], axis=0)
                mesh_extent = np.ptp(vertices, axis=0)
                extent_ratio = np.divide(mesh_extent, policy_extent,
                                         out=np.ones(3, dtype=np.float32),
                                         where=policy_extent > 1e-8)
                if not np.all(np.isfinite(extent_ratio)) or not np.allclose(
                    extent_ratio, 1.0, rtol=0.03, atol=0.0
                ):
                    raise ValueError(
                        f"{dataset}/{object_id} mesh/policy scale mismatch: "
                        f"mesh_extent={mesh_extent.tolist()} "
                        f"policy_extent={policy_extent.tolist()} "
                        f"ratio={extent_ratio.tolist()}"
                    )
                q = infer_direct(points_with_normals=policy_input,
                    repo=args.dga_repo, checkpoint=args.dga_checkpoint_dir / "model.pth",
                    python=args.dga_python, output=out / "inference" / f"{dataset}_{object_id}.npy",
                    seed=args.sample, gpu=args.dga_gpu)
                pose = shadow_pose_from_q(
                    q,
                    object_translation_world=object_translation_world,
                    object_rotation_world=np.eye(3, dtype=np.float32),
                    translation_scale=args.translation_scale,
                )
                metrics = evaluator.evaluate(object_vertices=vertices, object_faces=faces,
                    robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
                    robot_joints=pose["robot_joints"])
                ply_exports = None
                if index < args.export_ply_count:
                    ply_exports = _export_dga_plys(
                        output_dir=out / "exports" / dataset / object_id,
                        object_vertices=vertices, object_faces=faces,
                        policy_input=policy_input,
                        object_translation_world=object_translation_world,
                        pose=pose,
                        robot_mesh_exporter=robot_mesh_exporter,
                    )
                row = {"dataset": dataset, "object_id": object_id,
                       "mesh_path": str(mesh_path), "source": pose["source"],
                       "sample": args.sample, "metrics": metrics,
                       "policy_input": str(pcd_path),
                       "policy_input_source": "official_object_pcds_nors.pkl_seed0_permutation",
                       "object_translation_world": object_translation_world.astype(float).tolist(),
                       "translation_scale": float(args.translation_scale)}
                if ply_exports is not None:
                    row["ply_exports"] = ply_exports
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


DGA_SHADOW_JOINT_NAMES = [
    "WRJ2", "WRJ1", "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1", "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
]


def _export_dga_plys(*, output_dir: Path, object_vertices: np.ndarray,
                     object_faces: np.ndarray, policy_input: np.ndarray,
                     object_translation_world: np.ndarray,
                     pose: dict, robot_mesh_exporter: UrdfVisualMeshExporter) -> dict[str, str]:
    """Export the DGA input, object mesh, and predicted hand for inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    write_colored_mesh_ply(
        output_dir / "object_mesh.ply", object_vertices, object_faces,
        np.tile(np.asarray((180, 180, 180), dtype=np.uint8), (len(object_vertices), 1)),
    )
    write_colored_point_cloud_ply(
        output_dir / "policy_input_points.ply",
        policy_input[:, :3] + np.asarray(object_translation_world, dtype=np.float32),
        np.tile(np.asarray((70, 150, 235), dtype=np.uint8), (len(policy_input), 1)),
    )
    hand_vertices, hand_faces = robot_mesh_exporter.mesh_for_pose(
        joint_names=DGA_SHADOW_JOINT_NAMES,
        joints=pose["robot_joints"], trans=pose["robot_trans"],
        global_orient=pose["robot_global_orient"],
    )
    write_colored_mesh_ply(
        output_dir / "robot_hand.ply", hand_vertices, hand_faces,
        np.tile(np.asarray((90, 170, 235), dtype=np.uint8), (len(hand_vertices), 1)),
    )
    return {name: (output_dir / name).as_posix()
            for name in ("robot_hand.ply", "object_mesh.ply", "policy_input_points.ply")}


if __name__ == "__main__":
    main()
