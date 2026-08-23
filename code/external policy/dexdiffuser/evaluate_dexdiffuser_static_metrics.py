"""Run DexDiffuser on every local mesh and score native Allegro grasps.

This adapter leaves ``evaluate_static_metrics_datasets.py`` unchanged. It
evaluates the complete selected dataset and exports visualizations for the
first ten objects of each dataset, matching the existing Stage 1 convention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
EVAL_ROOT = CODE_ROOT / "grasp_generator" / "scripts" / "eval"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from dexdiffuser_adapter import allegro_grasp_to_robot, run_dexdiffuser
from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter
from evaluate_static_metrics_datasets import (
    DATASETS,
    DEFAULT_ROOTS,
    _dataset_scale,
    _discover_objects,
    _dexgraspnet_eval_ids,
    _load_dataset_mesh,
    _place_mesh_on_table,
    _summarize,
    _write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands")
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument(
        "--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"]
    )
    parser.add_argument(
        "--dexgraspnet-eval-list", type=Path, default=None,
        help="Held-out DexGraspNet object list. If omitted, derive val objects from the packed dataset.",
    )
    parser.add_argument(
        "--dexgraspnet-packed-root", type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"),
        help="Packed dataset used to derive the object-level train/val split.",
    )
    parser.add_argument(
        "--objects-per-dataset", type=int, default=0,
        help="0 evaluates every discovered object; visualizes the first 10.",
    )
    parser.add_argument(
        "--dexdiffuser-python", type=Path,
        default=Path("/data/home/wjh/miniforge3/envs/dexdiff/bin/python"),
    )
    parser.add_argument(
        "--dexdiffuser-repo", type=Path, default=Path("data/githubRepo/DexDiffuser")
    )
    parser.add_argument("--dexdiffuser-checkpoint", type=Path, default=None)
    parser.add_argument("--dexdiffuser-steps", type=int, default=100)
    parser.add_argument(
        "--dexdiffuser-object-scale", type=float, default=0.10,
        choices=(0.06, 0.08, 0.10, 0.12, 0.15),
        help="Canonical DexGraspNet object scale used for policy conditioning.",
    )
    parser.add_argument("--mesh-point-count", type=int, default=2048)
    parser.add_argument(
        "--egad-scale", type=float, default=1e-3,
        help="Convert EGAD source OBJ millimetres to metres.",
    )
    parser.add_argument(
        "--dexgraspnet-scale", type=float, default=0.1,
        help="Match the DexGraspNet metric mesh scale contract.",
    )
    parser.add_argument("--surface-samples-per-geometry", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    adapter = get_hand_adapter("allegro_hand_right")
    spec = adapter.create_spec(args.hand_assets_root)
    evaluator = MeshStaticEvaluator(
        robot_spec=spec,
        config=MeshStaticEvaluationConfig(
            surface_samples_per_geometry=args.surface_samples_per_geometry
        ),
    )
    exporter = UrdfVisualMeshExporter(spec.urdf_path)
    # Static mesh metrics intentionally use the project's local evaluation
    # assets. The execution adapter uses ManiSkill assets separately because
    # it must match the simulator's loaded object exactly.
    roots = {
        "ContactDB": args.contactdb_root,
        "YCB": (
            args.ycb_root.expanduser().resolve()
            if args.ycb_root is not None
            else Path("data/HandsAndObejects/object/YCB_objects").resolve()
        ),
        "EGAD": args.egad_root,
        "DexGraspNet": args.dexgraspnet_mesh_root,
    }
    dex_ids = _dexgraspnet_eval_ids(args)
    objects = _discover_objects(args, roots, dex_ids)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = {dataset: [] for dataset in args.datasets}

    for dataset in args.datasets:
        selected = objects[dataset]
        if args.objects_per_dataset:
            selected = selected[: args.objects_per_dataset]
        for index, (object_id, mesh_path) in enumerate(
            tqdm(selected, desc=f"DexDiffuser {dataset}", unit="object")
        ):
            try:
                row = _evaluate_object(
                    args=args,
                    dataset=dataset,
                    object_id=object_id,
                    mesh_path=mesh_path,
                    root=roots[dataset],
                    spec=spec,
                    evaluator=evaluator,
                    exporter=exporter,
                    export=(index < 10),
                    output_dir=output_dir,
                )
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                row = {"dataset": dataset, "object_id": object_id,
                       "error": f"{type(exc).__name__}: {exc}"}
            records[dataset].append(row)
            _write_json(output_dir / "objects" / dataset / f"{object_id}.json", row)

    report = {
        "method": "DexDiffuser",
        "hand": "allegro_hand_right",
        "object_counts": {name: len(rows) for name, rows in records.items()},
        "summary": {name: _summarize(rows) for name, rows in records.items()},
        "records": records,
    }
    _write_json(output_dir / "report.json", report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


def _evaluate_object(*, args, dataset, object_id, mesh_path, root, spec,
                     evaluator, exporter, export, output_dir):
    joint_names = evaluator.hand_model.joint_names
    vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, root)
    dataset_scale = float(_dataset_scale(dataset, args))
    if dataset_scale <= 0.0:
        raise ValueError(f"{dataset} scale must be positive, got {dataset_scale}")
    # EGAD source OBJs are millimetres; all policy and evaluator geometry is
    # metres. DexGraspNet uses its established 0.1 metric mesh scale.
    vertices = vertices * dataset_scale
    # DexDiffuser's training data is bbox-centered, normalized to a unit sphere,
    # then multiplied by one of the five canonical object scales. Keep the
    # physical/tabletop mesh for metrics, but condition the policy on this
    # canonical scaled frame and undo the translation scale on output.
    canonical_center = ((vertices.min(0) + vertices.max(0)) * 0.5).astype(np.float32)
    canonical_radius = float(
        np.linalg.norm(vertices - canonical_center, axis=1).max() * 1.03
    )
    policy_metric_scale = float(args.dexdiffuser_object_scale) / max(canonical_radius, 1e-8)
    table_center_xy = (vertices[:, :2].min(0) + vertices[:, :2].max(0)) * 0.5
    object_translation_world = canonical_center - np.array(
        [table_center_xy[0], table_center_xy[1], vertices[:, 2].min() - 1e-5],
        dtype=np.float32,
    )
    vertices = _place_mesh_on_table(vertices)
    digest = hashlib.sha256(f"{dataset}:{object_id}".encode()).digest()
    object_seed = args.seed + int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(object_seed)
    replace = len(vertices) < args.mesh_point_count
    indices = rng.choice(len(vertices), size=args.mesh_point_count, replace=replace)
    points = (vertices[indices] - object_translation_world) * policy_metric_scale
    native = run_dexdiffuser(
        points, python=args.dexdiffuser_python, repo=args.dexdiffuser_repo,
        checkpoint=args.dexdiffuser_checkpoint, steps=args.dexdiffuser_steps,
        seed=object_seed,
    )[0]
    pose = allegro_grasp_to_robot(
        native,
        points,
        joint_names,
        object_translation_world=object_translation_world,
        object_rotation_world=np.eye(3, dtype=np.float32),
        local_translation_scale=policy_metric_scale,
    )
    metrics = evaluator.evaluate(
        object_vertices=vertices, object_faces=faces,
        robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
        robot_joints=pose["robot_joints"],
    )
    row = {"dataset": dataset, "object_id": object_id, "policy": "DexDiffuser",
           "dataset_mesh_scale": dataset_scale,
           "policy_object_scale": float(args.dexdiffuser_object_scale),
           "canonical_mesh_radius_m": canonical_radius,
           "policy_metric_scale": policy_metric_scale,
           "native_qpos": native.tolist(), "metrics": metrics}
    if export:
        export_dir = output_dir / "exports" / dataset / object_id
        export_dir.mkdir(parents=True, exist_ok=True)
        hand_vertices, hand_faces = exporter.mesh_for_pose(
            joint_names=joint_names, joints=pose["robot_joints"],
            trans=pose["robot_trans"], global_orient=pose["robot_global_orient"],
        )
        write_colored_mesh_ply(
            export_dir / "robot_hand.ply", hand_vertices, hand_faces,
            np.tile(np.asarray((90, 170, 235), np.uint8), (len(hand_vertices), 1)),
        )
        write_colored_mesh_ply(
            export_dir / "object_mesh.ply", vertices, faces,
            np.tile(np.asarray((180, 180, 180), np.uint8), (len(vertices), 1)),
        )
        row["visualization"] = {
            "robot_hand": str(export_dir / "robot_hand.ply"),
            "object_mesh": str(export_dir / "object_mesh.ply"),
        }
    return row


if __name__ == "__main__":
    main()
