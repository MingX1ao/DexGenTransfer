"""Plan or execute one native DRO-Grasp grasp in RoboDex/SAPIEN (Stage 2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from sapien_env.execution import FreeHandExecutionConfig
from sapien_env.export import save_rgbd_images, write_json
from sapien_env.export import save_mp4
from grasp_generator.retargeting.hand_registry import get_hand_adapter
from sapien_env.perception import (
    build_world_fused_generator_pointcloud,
    sample_or_interpolate_points,
)
from sapien_env.perception import copy_rgbd_frame, extract_base_camera_rgbd
from sapien_env.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from sapien_env.simulation.free_hand_agent import FREE_ALLEGRO_LEFT_ROBOT_UID
from grasp_generator.retargeting import RobotHandModel, create_allegro_hand_left_spec
from sapien_env.execution import (
    execute_refined_free_hand_grasp as _execute_refined_free_hand_grasp,
)
from sapien_env.simulation.object_setup import (
    raise_object_for_suspension as _raise_object_for_suspension,
    set_object_planar_pose as _set_object_planar_pose,
    ycb_object_specialization as _ycb_object_specialization,
)
from sapien_env.simulation.object_geometry import (
    find_maniskill_ycb_mesh as _find_maniskill_ycb_mesh,
    find_ycb_mesh as _find_ycb_mesh,
    object_world_pose as _object_world_pose,
)
from dro_adapter import (
    DEFAULT_PYTHON,
    DEFAULT_REPO,
    dro_pose_to_robot,
    run_dro,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hand", choices=("allegro", "shadowhand"), required=True)
    p.add_argument("--dro-repo", type=Path, default=DEFAULT_REPO)
    p.add_argument("--dro-python", type=Path, default=DEFAULT_PYTHON)
    p.add_argument(
        "--dro-checkpoint",
        type=Path,
        default=None,
        help="Stage-2 checkpoint; defaults to ckpt/model/model_3robots_partial.pth.",
    )
    p.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    p.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    p.add_argument("--obj-id", type=int, required=True)
    p.add_argument("--ycb-root", type=Path, default=None)
    p.add_argument("--object-mesh-path", type=Path, default=None)
    p.add_argument("--object-mesh-scale", type=float, default=1.0)
    p.add_argument("--object-pose-origin", choices=("canonical-center", "mesh-origin"),
                   default="canonical-center")
    p.add_argument("--hand-assets-root", type=Path,
                   default=Path("data/HandsAndObejects/hands"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-proposals", type=int, default=16)
    p.add_argument("--optimization-steps", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--table-height-m", type=float, default=0.0)
    p.add_argument("--min-hand-clearance-above-table-m", type=float, default=0.01)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--object-spawn-center-xy", type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument("--object-yaw-deg", type=float, default=0.0)
    p.add_argument("--lift-height-m", type=float, default=0.10)
    p.add_argument("--close-steps", type=int, default=40)
    p.add_argument("--settle-steps", type=int, default=20)
    p.add_argument("--contract-fraction", type=float, default=0.3)
    p.add_argument("--contract-steps", type=int, default=20)
    p.add_argument("--lift-steps", type=int, default=50)
    p.add_argument("--fps", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.object_mesh_scale <= 0:
        raise ValueError("--object-mesh-scale must be positive")
    if args.num_proposals <= 0:
        raise ValueError("--num-proposals must be positive")
    if args.min_hand_clearance_above_table_m < 0:
        raise ValueError("--min-hand-clearance-above-table-m must be non-negative")
    hand_type = "allegro_hand_left" if args.hand == "allegro" else "shadow_hand_right"
    robot_uid = (FREE_ALLEGRO_LEFT_ROBOT_UID if args.hand == "allegro" else
                 get_hand_adapter(hand_type).robodex_free_hand_uid)
    add_robodex_to_path(args.robodex_root)
    special = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(args.env_id, args.obj_id,
        robot_uids=robot_uid,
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
        points, points_world, canonical_origin, input_stats = _build_partial_input(
            frames, mesh_path, args.object_mesh_scale, args.object_pose_origin,
            object_translation, object_rotation, args.seed)
        np.save(output / "policy_input_partial_points_local.npy", points)
        np.save(output / "policy_input_partial_points_world.npy", points_world)
        trimesh.PointCloud(points).export(output / "policy_input_partial_points_local.ply")
        trimesh.PointCloud(points_world).export(output / "policy_input_partial_points_world.ply")
        checkpoint = (args.dro_checkpoint.expanduser().resolve()
                      if args.dro_checkpoint is not None else
                      args.dro_repo.expanduser().resolve() /
                      "ckpt/model/model_3robots_partial.pth")
        native = run_dro(points, hand=args.hand, python=args.dro_python,
            repo=args.dro_repo, checkpoint=checkpoint,
            seed=args.seed, num_samples=args.num_proposals,
            optimization_steps=args.optimization_steps, device=args.device)
        poses = [dro_pose_to_robot(q, hand=args.hand,
            object_translation_world=canonical_origin,
            object_rotation_world=object_rotation) for q in native]
        hand_model = _create_hand_model(args.hand, args.hand_assets_root)
        selected_index, selection = _select_tabletop_feasible_pose(
            poses, hand_model=hand_model, table_height_m=args.table_height_m,
            min_clearance_m=args.min_hand_clearance_above_table_m)
        pose = None if selected_index is None else poses[selected_index]
        execution = None
        if args.execute and pose is not None:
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
        if pose is None:
            success = False
            status = "failed_tabletop_infeasible"
        else:
            success = None if execution is None else bool(execution.is_grasping_after_lift)
            status = ("planned" if success is None else
                      ("success" if success else "failed_grasp"))
        summary = {"status": status, "source": "DRO-Grasp",
                   "hand": hand_type, "obj_id": args.obj_id, "execute": args.execute,
                   "task_success": success, "mesh_path": str(mesh_path),
                   "checkpoint": str(checkpoint),
                   "policy_input": input_stats, "proposal_selection": selection,
                   "native_qpos": None if pose is None else pose["native_qpos"].tolist(),
                   "robot_trans": None if pose is None else pose["robot_trans"].tolist(),
                   "robot_global_orient": (None if pose is None else
                                            pose["robot_global_orient"].tolist()),
                   "robot_joints": None if pose is None else pose["robot_joints"].tolist(),
                   "robot_joint_names": None if pose is None else pose["robot_joint_names"]}
        write_json(output / "summary.json", summary)
        if execution is not None:
            for camera, images in execution.frames_by_camera.items():
                if images:
                    save_mp4(np.asarray(images), output / f"execution_{camera}.mp4", fps=args.fps)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


def _create_hand_model(hand, hand_assets_root):
    hand_assets_root = Path(hand_assets_root).expanduser().resolve()
    if hand == "allegro":
        spec = create_allegro_hand_left_spec(
            urdf_path=hand_assets_root / "allegro_hand/allegro_hand_left_glb.urdf")
    else:
        spec = get_hand_adapter("shadow_hand_right").create_spec(hand_assets_root)
    return RobotHandModel(spec)


def _select_tabletop_feasible_pose(poses, *, hand_model, table_height_m, min_clearance_m):
    """Keep DRO order and select the first pose whose full hand clears the table."""
    threshold = float(table_height_m) + float(min_clearance_m)
    candidates = []
    selected_index = None
    for index, pose in enumerate(poses):
        if pose["robot_joint_names"] != hand_model.joint_names:
            raise ValueError("DRO joint order does not match the tabletop hand model")
        geometries = hand_model.collision_meshes(
            trans=pose["robot_trans"], global_orient=pose["robot_global_orient"],
            joints=pose["robot_joints"])
        hand_min_z = min(float(vertices[:, 2].min()) for _, vertices, _ in geometries)
        feasible = hand_min_z >= threshold
        candidates.append({"index": index, "hand_min_world_z_m": hand_min_z,
                           "tabletop_feasible": feasible})
        if selected_index is None and feasible:
            selected_index = index
    selection = {
        "method": "first_seeded_tabletop_feasible_collision_mesh",
        "candidate_count": len(poses),
        "selected_index": selected_index,
        "rejected_below_table_clearance_count": sum(
            not item["tabletop_feasible"] for item in candidates),
        "table_height_world_z_m": float(table_height_m),
        "min_hand_clearance_above_table_m": float(min_clearance_m),
        "minimum_allowed_hand_world_z_m": threshold,
        "uses_object_contact_or_penetration": False,
        "candidates": candidates,
    }
    return selected_index, selection


def _build_partial_input(
    frames, mesh_path, scale, pose_origin, translation, rotation, seed
):
    """Build DRO's 512-point object-local input from the two RGB-D views."""
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, np.float32) * float(scale)
    center = ((vertices.min(0) + vertices.max(0)) * 0.5).astype(np.float32)
    translation = np.asarray(translation, np.float32)
    rotation = np.asarray(rotation, np.float32)
    canonical_origin = (translation + rotation @ center if pose_origin == "mesh-origin"
                        else translation).astype(np.float32)
    cloud = build_world_fused_generator_pointcloud(
        {name: frames[name] for name in ("base_camera", "side_camera")},
        num_points=8192,
        source_min_depth_m=0.0,
        source_max_depth_m=1.0,
        seed=seed,
    )
    visible_world = cloud.world_points[cloud.world_points[:, 2] > 0.002]
    if len(visible_world) < 8:
        raise RuntimeError(
            f"camera partial cloud has only {len(visible_world)} visible points"
        )
    visible_local = ((visible_world - canonical_origin) @ rotation).astype(np.float32)
    points, _, _ = sample_or_interpolate_points(
        visible_local, np.zeros_like(visible_local), 512, seed=seed
    )
    points_world = (points @ rotation.T + canonical_origin).astype(np.float32)
    stats = {"source": "base_side_camera_partial_world_z_filtered",
             "point_count": 512,
             "fused_scene_point_count": 8192,
             "visible_point_count": int(len(visible_world)),
             "world_z_segmentation_min_m": 0.002,
             "coordinate_frame": "object_local_metric",
             "metric_scale_source": "simulated_rgbd_actor_geometry",
             "local_min_m": points.min(0).astype(float).tolist(),
             "local_max_m": points.max(0).astype(float).tolist(),
             "local_extent_m": np.ptp(points, axis=0).astype(float).tolist(),
             "mesh_scale_for_origin": float(scale), "object_pose_origin": pose_origin,
             "mesh_bbox_center_local_m": center.astype(float).tolist(),
             "canonical_origin_world_m": canonical_origin.astype(float).tolist()}
    return points, points_world, canonical_origin, stats


def _capture_frames(env, output):
    obs = env.unwrapped.get_obs(); frames = {}
    for camera in ("base_camera", "side_camera"):
        frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, camera)); frames[camera] = frame
        save_rgbd_images(frame, output / camera, {"source": "DRO-Grasp", "phase": "initial"})
    return frames


if __name__ == "__main__":
    main()
