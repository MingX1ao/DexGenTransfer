"""Plan or execute one native GOAG grasp in RoboDex/SAPIEN (Stage 2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
DGA_ROOT = Path(__file__).resolve().parents[1] / "dga"
sys.path.insert(0, str(DGA_ROOT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud, sample_or_interpolate_points,
)
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from anygrasp_sapien.scripts.debug.execute_generator_grasp import (
    _execute_refined_free_hand_grasp, _raise_object_for_suspension,
    _set_object_planar_pose, _ycb_object_specialization,
)
from execute_dga_grasp import _find_maniskill_ycb_mesh, _find_ycb_mesh, _object_world_pose
from goag_adapter import DEFAULT_DATA_ROOT, DEFAULT_PYTHON, goag_pose_to_robot, run_goag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=("allegro", "shadowhand"), required=True)
    parser.add_argument("--goag-repo", type=Path, default=Path("data/githubRepo/GOAG"))
    parser.add_argument("--goag-data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--goag-python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--object-mesh-path", type=Path, default=None)
    parser.add_argument("--object-mesh-scale", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hand-assets-root", type=Path,
                        default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-proposals", type=int, default=1)
    parser.add_argument("--radius", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--max-contact-tries", type=int, default=20,
                        help="maximum latent contact proposals for the selected root pose (default: 20)")
    parser.add_argument("--min-palm-height-above-bottom", type=float, default=0.005)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--object-spawn-center-xy", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--object-yaw-deg", type=float, default=0.0)
    parser.add_argument("--lift-height-m", type=float, default=0.10)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--contract-fraction", type=float, default=0.3)
    parser.add_argument("--contract-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=50)
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hand_type = "allegro_hand_right" if args.hand == "allegro" else "shadow_hand_right"
    adapter = get_hand_adapter(hand_type)
    add_robodex_to_path(args.robodex_root)
    special = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(args.env_id, args.obj_id,
        robot_uids=adapter.robodex_free_hand_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_support_height_m=0.10 if special["use_suspended_support"] else None,
        object_support_half_size_xy_m=special["support_half_size_xy_m"],
        enabled_scene_cameras=("base_camera", "side_camera"), enable_agent_cameras=False,
        control_mode="pd_joint_pos", max_episode_steps=args.close_steps + args.settle_steps +
        args.contract_steps + args.lift_steps + 10)
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    try:
        env.reset(seed=args.seed)
        _set_object_planar_pose(env, xy=tuple(args.object_spawn_center_xy),
            yaw_deg=args.object_yaw_deg + special["yaw_offset_deg"])
        if special["use_suspended_support"]:
            _raise_object_for_suspension(env, height_m=0.10)
        object_translation, object_rotation = _object_world_pose(env)
        frames = _capture_frames(env, output)
        mesh_path = (args.object_mesh_path.resolve() if args.object_mesh_path else
                     (_find_ycb_mesh(args.ycb_root, args.obj_id) if args.ycb_root
                      else _find_maniskill_ycb_mesh(args.obj_id)))
        policy_input, policy_world, input_stats = _build_partial_policy_input(
            frames, object_translation, object_rotation, args.seed)
        input_stats["min_palm_height_above_observed_bottom_m"] = float(
            args.min_palm_height_above_bottom)
        input_stats["max_contact_tries"] = int(args.max_contact_tries)
        np.save(output / "policy_input_partial_points_local.npy", policy_input)
        np.save(output / "policy_input_partial_points_world.npy", policy_world)
        trimesh.PointCloud(policy_input[:, :3]).export(
            output / "policy_input_partial_points_local.ply")
        trimesh.PointCloud(policy_world[:, :3]).export(
            output / "policy_input_partial_points_world.ply")
        try:
            native = run_goag(policy_input, hand=args.hand, data_root=args.goag_data_root,
                hand_assets_root=args.hand_assets_root,
                python=args.goag_python, repo=args.goag_repo, seed=args.seed,
                num_samples=args.num_proposals, radius=args.radius,
                max_iterations=args.max_iterations, max_contact_tries=args.max_contact_tries,
                min_palm_height_above_bottom=args.min_palm_height_above_bottom)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 20:
                raise
            summary = {"status": "failed_grasp", "source": "GOAG",
                       "hand": hand_type, "obj_id": args.obj_id,
                       "execute": args.execute, "task_success": False,
                       "failure_stage": "policy_inference",
                       "failure_reason": "no_force_closure_proposal",
                       "policy_input": input_stats, "mesh_path": str(mesh_path)}
            write_json(output / "summary.json", summary)
            print(json.dumps(summary, indent=2))
            return
        observed_bottom = float(policy_input[:, 2].min())
        selected_palm_z = float(native[0, 2])
        input_stats.update(
            observed_bottom_local_m=observed_bottom,
            selected_palm_z_local_m=selected_palm_z,
            selected_palm_clearance_m=selected_palm_z - observed_bottom,
        )
        # GOAG has no learned proposal score. Stage 2 uses the first seeded proposal;
        # best-of-K selection belongs to Stage 1's common static evaluator.
        pose = goag_pose_to_robot(native[0], hand=args.hand,
            object_translation_world=object_translation,
            object_rotation_world=object_rotation)
        execution = None
        if args.execute:
            execution = _execute_refined_free_hand_grasp(env,
                refined_hand_trans_world=pose["robot_trans"],
                refined_hand_global_orient_world=pose["robot_global_orient"],
                refined_hand_joints=pose["robot_joints"],
                refined_hand_joint_names=pose["robot_joint_names"],
                camera_names=("base_camera", "side_camera"),
                config=FreeHandExecutionConfig(lift_height_m=args.lift_height_m,
                    generator_steps=args.close_steps, settle_steps=args.settle_steps,
                    lift_steps=args.lift_steps), contract_fraction=args.contract_fraction,
                four_finger_contract_fraction=None, contract_steps=args.contract_steps)
        success = None if execution is None else bool(execution.is_grasping_after_lift)
        summary = {"status": "planned" if success is None else
                   ("success" if success else "failed_grasp"), "source": "GOAG",
                   "hand": hand_type, "obj_id": args.obj_id, "execute": args.execute,
                   "task_success": success, "mesh_path": str(mesh_path),
                   "policy_input": input_stats,
                   "native_qpos": native[0].tolist(),
                   "robot_trans": pose["robot_trans"].tolist(),
                   "robot_global_orient": pose["robot_global_orient"].tolist(),
                   "robot_joints": pose["robot_joints"].tolist(),
                   "robot_joint_names": pose["robot_joint_names"]}
        write_json(output / "summary.json", summary)
        if execution is not None:
            for camera, images in execution.frames_by_camera.items():
                if images:
                    save_mp4(np.asarray(images), output / f"execution_{camera}.mp4", fps=args.fps)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


def _build_partial_policy_input(frames, object_translation, object_rotation, seed):
    cloud = build_world_fused_generator_pointcloud(
        {name: frames[name] for name in ("base_camera", "side_camera")},
        num_points=8192, source_min_depth_m=0.0, source_max_depth_m=1.0,
        seed=seed)
    visible_world = cloud.world_points[cloud.world_points[:, 2] > 0.002]
    if len(visible_world) < 8:
        raise RuntimeError(f"camera partial cloud has only {len(visible_world)} visible points")
    visible_local = ((visible_world - object_translation) @ object_rotation).astype(np.float32)
    points_local, _, _ = sample_or_interpolate_points(
        visible_local, np.zeros_like(visible_local), 2048, seed=seed)
    point_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_local))
    point_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    normals = np.asarray(point_cloud.normals, dtype=np.float32)
    radial = points_local - points_local.mean(axis=0, keepdims=True)
    flip = np.sum(normals * radial, axis=1) < 0.0
    normals[flip] *= -1.0
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = norm[:, 0] < 1e-6
    normals[~fallback] /= norm[~fallback]
    if np.any(fallback):
        radial_norm = np.maximum(np.linalg.norm(radial[fallback], axis=1, keepdims=True), 1e-6)
        normals[fallback] = radial[fallback] / radial_norm
    points_world = points_local @ object_rotation.T + object_translation
    normals_world = normals @ object_rotation.T
    policy_local = np.concatenate((points_local, normals), axis=1).astype(np.float32)
    policy_world = np.concatenate((points_world, normals_world), axis=1).astype(np.float32)
    stats = {"source": "base_side_camera_partial_world_z_filtered",
             "fused_scene_point_count": 8192,
             "visible_point_count": int(len(visible_world)),
             "policy_point_count": 2048,
             "normal_source": "partial_cloud_knn30_pca",
             "world_z_segmentation_min_m": 0.002}
    return policy_local, policy_world, stats


def _capture_frames(env, output: Path) -> dict:
    obs = env.unwrapped.get_obs(); frames = {}
    for camera in ("base_camera", "side_camera"):
        frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, camera)); frames[camera] = frame
        save_rgbd_images(frame, output / camera, {"source": "GOAG", "phase": "initial"})
    return frames


if __name__ == "__main__":
    main()
