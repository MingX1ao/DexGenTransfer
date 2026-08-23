"""Stage 1 static metrics for the native DexGraspNet2 LEAP policy."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from tqdm import tqdm

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "grasp_generator/scripts/eval"))
sys.path.insert(0, str(CODE_ROOT))

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from dexgraspnet2_adapter import leap_pose_to_robot, run_dexgraspnet2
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
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--objects-per-dataset", type=int, default=0)
    parser.add_argument("--mesh-point-count", type=int, default=2048)
    parser.add_argument("--observation", choices=("partial", "complete"), default="partial")
    parser.add_argument("--camera-eye", type=float, nargs=3, default=(-0.5, -0.15, 0.6))
    parser.add_argument("--camera-target", type=float, nargs=3, default=(-0.15, -0.15, 0.1))
    parser.add_argument("--side-camera-eye", type=float, nargs=3, default=(0.30, -0.30, 0.40))
    parser.add_argument("--side-camera-target", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--grasp-num", type=int, default=128)
    parser.add_argument("--dgn2-python", type=Path,
                        default=Path("/data/home/wjh/miniforge3/envs/dgn2/bin/python"))
    parser.add_argument("--dgn2-repo", type=Path,
                        default=Path("data/githubRepo/DexGraspNet2"))
    parser.add_argument("--dgn2-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--hand-assets-root", type=Path,
                        default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument("--egad-scale", type=float, default=1e-3)
    parser.add_argument("--dexgraspnet-mesh-root", type=Path,
                        default=DEFAULT_ROOTS["DexGraspNet"])
    parser.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    parser.add_argument("--dexgraspnet-eval-list", type=Path, default=None)
    parser.add_argument(
        "--dexgraspnet-packed-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    roots = {
        "ContactDB": args.contactdb_root,
        "YCB": args.ycb_root or Path("data/HandsAndObejects/object/YCB_objects"),
        "EGAD": args.egad_root,
        "DexGraspNet": args.dexgraspnet_mesh_root,
    }
    eval_ids = _dexgraspnet_eval_ids(args) if "DexGraspNet" in args.datasets else set()
    objects = _discover_objects(args, roots, eval_ids)
    spec = get_hand_adapter("leap_hand_right").create_spec(args.hand_assets_root)
    evaluator = MeshStaticEvaluator(
        robot_spec=spec,
        config=MeshStaticEvaluationConfig(surface_samples_per_geometry=256),
    )
    exporter = UrdfVisualMeshExporter(spec.urdf_path)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = {dataset: [] for dataset in args.datasets}

    for dataset in args.datasets:
        selected = objects[dataset]
        if args.objects_per_dataset:
            selected = selected[:args.objects_per_dataset]
        for index, (object_id, mesh_path) in enumerate(
            tqdm(selected, desc=f"DexGraspNet2 {dataset}")
        ):
            try:
                row = evaluate_object(
                    args, dataset, object_id, mesh_path, roots[dataset], evaluator,
                    exporter, output_dir, index < 10, index,
                )
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                row = {"dataset": dataset, "object_id": object_id,
                       "error": f"{type(exc).__name__}: {exc}"}
            records[dataset].append(row)
            _write_json(output_dir / "objects" / dataset / f"{object_id}.json", row)

    report = {
        "method": "DexGraspNet2",
        "hand": "leap_hand_right",
        "object_counts": {name: len(rows) for name, rows in records.items()},
        "summary": {name: _summarize(rows) for name, rows in records.items()},
        "records": records,
    }
    _write_json(output_dir / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


def evaluate_object(args, dataset, object_id, mesh_path, root, evaluator, exporter,
                    output_dir, export, index):
    vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, root)
    # EGAD source meshes are millimetres (1e-3 -> metres). DexGraspNet meshes
    # use the established 0.1 metric scale used by the other external adapters.
    dataset_mesh_scale = _dataset_scale(dataset, args)
    vertices = _place_mesh_on_table(vertices * dataset_mesh_scale)
    rng = np.random.default_rng(args.seed + index)
    indices = rng.choice(
        len(vertices), args.mesh_point_count,
        replace=len(vertices) < args.mesh_point_count,
    )
    points, edge, camera_rotation, camera_origin = _build_policy_observation(
        vertices, faces, args, index
    )
    checkpoint = args.dgn2_checkpoint or args.dgn2_repo / "ckpt/ckpt/ckpt_50000.pth"
    rotation, translation, joints, score = run_dexgraspnet2(
        points, python=args.dgn2_python, repo=args.dgn2_repo, checkpoint=checkpoint,
        device=args.device, grasp_num=args.grasp_num, seed=args.seed + index,
        edge=edge,
    )
    pose = leap_pose_to_robot(
        rotation,
        translation,
        joints,
        object_translation_world=camera_origin,
        object_rotation_world=camera_rotation,
    )
    metrics = evaluator.evaluate(
        object_vertices=vertices, object_faces=faces,
        robot_trans=pose["robot_trans"], robot_global_orient=pose["robot_global_orient"],
        robot_joints=pose["robot_joints"],
    )
    row = {
        "dataset": dataset,
        "object_id": object_id,
        "policy": "DexGraspNet2",
        "hand": "leap_hand_right",
        "dataset_mesh_scale": dataset_mesh_scale,
        "policy_input_units": "metres_camera_frame",
        "observation": args.observation,
        "native_score": score,
        "metrics": metrics,
    }
    if export:
        export_dir = output_dir / "exports" / dataset / object_id
        export_dir.mkdir(parents=True, exist_ok=True)
        write_point_cloud_ply(export_dir / "policy_input_camera.ply", points, (70, 150, 235))
        hand_vertices, hand_faces = exporter.mesh_for_pose(
            joint_names=evaluator.hand_model.joint_names, joints=pose["robot_joints"],
            trans=pose["robot_trans"], global_orient=pose["robot_global_orient"],
        )
        color = np.tile(np.asarray((90, 170, 235), np.uint8), (len(hand_vertices), 1))
        write_colored_mesh_ply(export_dir / "robot_hand.ply", hand_vertices, hand_faces, color)
        object_color = np.tile(
            np.asarray((180, 180, 180), np.uint8), (len(vertices), 1)
        )
        write_colored_mesh_ply(
            export_dir / "object_mesh.ply", vertices, faces, object_color
        )
        row["visualization"] = str(export_dir)
    return row


def _build_policy_observation(vertices, faces, args, seed):
    """Fuse base and side visible clouds, expressed in the base-camera frame."""
    rng = np.random.default_rng(args.seed + seed)
    base = _camera_view(vertices, faces, args.camera_eye, args.camera_target,
                        args.observation, 20000, rng)
    side = _camera_view(vertices, faces, args.side_camera_eye, args.side_camera_target,
                        args.observation, 20000, rng)
    base_points, base_edge, base_rotation, base_eye = base
    side_points, side_edge, side_rotation, side_eye = side
    world_side = side_rotation @ side_points.T + side_eye[:, None]
    base_points_side = (world_side - base_eye[:, None]).T @ base_rotation
    points = np.concatenate((base_points, base_points_side), axis=0)
    edge = np.concatenate((base_edge, side_edge), axis=0)
    count = 40000
    indices = rng.choice(len(points), count, replace=len(points) < count)
    return points[indices].astype(np.float32), edge[indices], base_rotation, base_eye


def _camera_view(vertices, faces, eye, target, observation, count, rng):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-8)
    world_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward), axis=1).astype(np.float32)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    sampled, face_ids = mesh.sample(max(count, 40000), return_index=True)
    normals = mesh.face_normals[face_ids]
    if observation == "partial":
        toward_camera = eye[None] - sampled
        visible = np.sum(normals * toward_camera, axis=1) > 0.0
        sampled, normals = sampled[visible], normals[visible]
    indices = rng.choice(len(sampled), count, replace=len(sampled) < count)
    sampled, normals = sampled[indices], normals[indices]
    points = (sampled - eye) @ rotation
    edge = np.zeros(count, dtype=np.int64)
    if observation == "partial":
        toward_camera = eye[None] - sampled
        edge[np.abs(np.sum(normals * toward_camera, axis=1)) <
             0.2 * np.linalg.norm(toward_camera, axis=1)] = 255
    return points.astype(np.float32), edge, rotation, eye


if __name__ == "__main__":
    main()
