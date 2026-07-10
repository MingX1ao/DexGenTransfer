from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.control.panda_execute import execute_anygrasp_pose_grasp
from anygrasp_sapien.debug.export import save_pointcloud_debug, save_rgb_image, save_rgbd_images, write_json
from anygrasp_sapien.debug.grasp_render import draw_grasp_overlay
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.inference.anygrasp_runner import AnyGraspRunner
from anygrasp_sapien.perception.pointcloud import build_anygrasp_pointcloud
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd, to_numpy
from anygrasp_sapien.perception.workspace import workspace_around_camera_point, world_point_to_camera_cv
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from anygrasp_sapien.perception.transforms import (
    anygrasp_rotation_to_panda_tcp_world,
    camera_cv_point_to_world,
    camera_cv_rotation_to_world,
    transform_between_camera_cv_frames,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--anygrasp-sdk-root", default="data/githubRepo/anygrasp_sdk/grasp_detection")
    parser.add_argument("--checkpoint-path", default="data/githubRepo/anygrasp_sdk/grasp_detection/log/checkpoint_detection.pth")
    parser.add_argument("--dataset", choices=["ycb", "dexgraspnet"], default="ycb")
    parser.add_argument("--dexgraspnet-mesh-root", default="data/githubRepo/DexGraspNet/meshdata")
    parser.add_argument("--dexgraspnet-mesh-scale", type=float, default=0.1)
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-camera", default="hand_camera")
    parser.add_argument("--video-cameras", nargs="+", default=["base_camera", "side_camera", "hand_camera"])
    parser.add_argument("--output-dir", default="outputs/anygrasp_sapien/execute_grasp_seed0_obj2")
    parser.add_argument("--head-camera-eye", type=float, nargs=3, default=(0.38, -0.32, 0.52))
    parser.add_argument("--head-camera-target", type=float, nargs=3, default=(-0.08, -0.02, 0.13))
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--min-depth-m", type=float, default=0.01)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--workspace-radius-xy-m", type=float, default=0.18)
    parser.add_argument("--workspace-radius-z-m", type=float, default=0.25)
    parser.add_argument("--steps-per-phase", type=int, default=50)
    parser.add_argument("--grasp-world-z-offset-m", type=float, default=-0.02)
    parser.add_argument("--grasp-approach-offset-m", type=float, default=0.0)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--candidate-top-k", type=int, default=10)
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1.")
    if args.candidate_top_k < 1:
        raise ValueError("--candidate-top-k must be >= 1.")
    robodex_root = add_robodex_to_path(args.robodex_root)
    env_id = args.env_id
    if args.dataset == "dexgraspnet" and env_id == "PickSpecificSingleYCB-v1":
        env_id = "AnyGraspDexGraspNetPick-v1"
    env = make_grasping_env(
        env_id,
        args.obj_id,
        robot_uids=args.robot_uid,
        dexgraspnet_mesh_root=args.dexgraspnet_mesh_root,
        dexgraspnet_mesh_scale=args.dexgraspnet_mesh_scale,
        head_camera_eye=tuple(args.head_camera_eye),
        head_camera_target=tuple(args.head_camera_target),
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        control_mode="pd_ee_pose",
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        frames_by_camera: dict[str, list[np.ndarray]] = {name: [] for name in args.video_cameras}
        attempt_records = []
        first_frame = None
        first_grasps = None
        initial_top_frame = None
        initial_side_frame = None
        runner = AnyGraspRunner(args.anygrasp_sdk_root, args.checkpoint_path)
        final_result = None
        final_top = None
        final_grasp_center_cam = None
        final_grasp_center_world = None
        final_grasp_rotation_world = None
        final_tcp_rotation_world = None
        final_object_center_world = None

        for attempt_index in range(args.max_attempts):
            if attempt_index > 0:
                obs, _ = env.reset(seed=args.seed)
                retry_reset_record = {
                    "mode": "reset",
                    "seed": int(args.seed),
                }
            else:
                retry_reset_record = None

            frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, args.policy_camera))
            if first_frame is None:
                first_frame = frame
                if args.policy_camera != "base_camera":
                    initial_top_frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, "base_camera"))
                if args.policy_camera != "side_camera":
                    initial_side_frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, "side_camera"))

            points_cam, colors = build_anygrasp_pointcloud(frame, args.min_depth_m, args.max_depth_m)
            object_center_world = to_numpy(env.unwrapped.obj.pose.p)[0].astype(np.float32)
            object_center_cam = world_point_to_camera_cv(frame, object_center_world)
            workspace_lims = workspace_around_camera_point(
                object_center_cam,
                args.workspace_radius_xy_m,
                args.workspace_radius_z_m,
            )
            grasps, _ = runner.run(points_cam, colors, workspace_lims)
            if len(grasps) == 0:
                attempt_records.append(
                    {
                        "attempt": attempt_index + 1,
                        "status": "no_grasp_candidates",
                        "reset_before_attempt": retry_reset_record,
                        "object_center_world": object_center_world.astype(float).tolist(),
                        "object_center_cam": object_center_cam.astype(float).tolist(),
                        "workspace_lims": workspace_lims,
                        "point_count": int(points_cam.shape[0]),
                        "candidate_top_k": int(args.candidate_top_k),
                    }
                )
                if first_grasps is None:
                    first_grasps = grasps[:]
                final_object_center_world = object_center_world
                break
            if first_grasps is None:
                first_grasps = grasps[:]

            candidate_index = min(attempt_index, args.candidate_top_k - 1)
            if candidate_index >= len(grasps):
                attempt_records.append(
                    {
                        "attempt": attempt_index + 1,
                        "status": "no_unused_grasp_candidate",
                        "reset_before_attempt": retry_reset_record,
                        "candidate_index": int(candidate_index),
                        "grasp_count": int(len(grasps)),
                        "candidate_top_k": int(args.candidate_top_k),
                    }
                )
                break
            top = grasps[candidate_index]
            grasp_center_cam = top.translation.astype(np.float32)
            grasp_center_world = camera_cv_point_to_world(frame, grasp_center_cam).astype(np.float32)
            grasp_rotation_world = camera_cv_rotation_to_world(frame, top.rotation_matrix.astype(np.float32))
            tcp_rotation_world = anygrasp_rotation_to_panda_tcp_world(grasp_rotation_world)
            result = execute_anygrasp_pose_grasp(
                env,
                grasp_center_world,
                list(args.video_cameras),
                tcp_rotation_world=tcp_rotation_world,
                steps_per_phase=args.steps_per_phase,
                grasp_world_z_offset_m=args.grasp_world_z_offset_m,
                grasp_approach_offset_m=args.grasp_approach_offset_m,
            )
            _extend_frames(frames_by_camera, result.frames_by_camera)
            success = bool(result.is_grasping_after_lift)
            attempt_records.append(
                {
                    "attempt": attempt_index + 1,
                    "status": "success" if success else "failed_grasp",
                    "reset_before_attempt": retry_reset_record,
                    "candidate_index": int(candidate_index),
                    "candidate_rank": int(candidate_index + 1),
                    "grasp_count": int(len(grasps)),
                    "top_grasp_score": float(top.score),
                    "top_grasp_width": float(top.width),
                    "grasp_center_cam": grasp_center_cam.astype(float).tolist(),
                    "grasp_center_world": grasp_center_world.astype(float).tolist(),
                    "executed_grasp_center_world": _offset_grasp_center(
                        grasp_center_world,
                        tcp_rotation_world,
                        args.grasp_world_z_offset_m,
                        args.grasp_approach_offset_m,
                    ).astype(float).tolist(),
                    "object_center_world": object_center_world.astype(float).tolist(),
                    "initial_object_height": result.initial_object_height,
                    "final_object_height": result.final_object_height,
                    "max_object_height": result.max_object_height,
                    "lift_delta": result.final_object_height - result.initial_object_height,
                    "max_lift_delta": result.max_object_height - result.initial_object_height,
                    "final_tcp_world": result.final_tcp_world,
                    "is_grasping_after_close": result.is_grasping_after_close,
                    "is_grasping_after_lift": result.is_grasping_after_lift,
                }
            )
            final_result = result
            final_top = top
            final_grasp_center_cam = grasp_center_cam
            final_grasp_center_world = grasp_center_world
            final_grasp_rotation_world = grasp_rotation_world
            final_tcp_rotation_world = tcp_rotation_world
            final_object_center_world = object_center_world
            if success:
                break
            obs = env.unwrapped.get_obs()

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for stale_npy in output_dir.glob("*.npy"):
            stale_npy.unlink()

        final_frame = extract_base_camera_rgbd(env.unwrapped.get_obs(), args.policy_camera)
        if final_result is None or final_top is None:
            summary = {
                "status": "no_grasp_candidates",
                "task_success": False,
                "dataset": args.dataset,
                "env_id": env_id,
                "robot_uid": args.robot_uid,
                "obj_id": args.obj_id,
                "seed": args.seed,
                "policy_camera": args.policy_camera,
                "video_cameras": list(args.video_cameras),
                "camera_width": int(args.camera_width),
                "camera_height": int(args.camera_height),
                "robodex_root": str(robodex_root),
                "dexgraspnet_mesh_root": str(Path(args.dexgraspnet_mesh_root).expanduser().resolve())
                if args.dataset == "dexgraspnet"
                else None,
                "dexgraspnet_mesh_scale": float(args.dexgraspnet_mesh_scale)
                if args.dataset == "dexgraspnet"
                else None,
                "object_model_id": str(env.unwrapped.available_model_ids[0]),
                "object_center_world_initial": None
                if final_object_center_world is None
                else final_object_center_world.astype(float).tolist(),
                "steps_per_phase": args.steps_per_phase,
                "max_attempts": args.max_attempts,
                "retry_mode": "reset",
                "candidate_top_k": args.candidate_top_k,
                "attempt_count": len(attempt_records),
                "attempts": attempt_records,
                "controller": "pd_ee_pose",
                "execution_strategy": "anygrasp_reset_retry_next_candidate",
                "grasp_world_z_offset_m": float(args.grasp_world_z_offset_m),
                "grasp_approach_offset_m": float(args.grasp_approach_offset_m),
            }
            save_rgbd_images(final_frame, output_dir, summary)
            if first_frame is not None and first_grasps is not None:
                draw_grasp_overlay(first_frame, first_grasps, output_dir / "grasp_overlay_initial.png", max_grasps=10)
            if initial_top_frame is not None:
                save_rgb_image(initial_top_frame, output_dir / "rgb_top.png")
            if initial_side_frame is not None:
                save_rgb_image(initial_side_frame, output_dir / "rgb_side.png")
            if "points_cam" in locals() and "colors" in locals():
                save_pointcloud_debug(output_dir, points_cam, colors)
            print(f"saved {output_dir}")
            return
        task_success = bool(final_result.is_grasping_after_lift)
        summary = {
            "status": "success" if task_success else "failed_grasp",
            "task_success": task_success,
            "dataset": args.dataset,
            "env_id": env_id,
            "robot_uid": args.robot_uid,
            "obj_id": args.obj_id,
            "seed": args.seed,
            "policy_camera": args.policy_camera,
            "video_cameras": list(args.video_cameras),
            "camera_width": int(args.camera_width),
            "camera_height": int(args.camera_height),
            "robodex_root": str(robodex_root),
            "dexgraspnet_mesh_root": str(Path(args.dexgraspnet_mesh_root).expanduser().resolve())
            if args.dataset == "dexgraspnet"
            else None,
            "dexgraspnet_mesh_scale": float(args.dexgraspnet_mesh_scale)
            if args.dataset == "dexgraspnet"
            else None,
            "object_model_id": str(env.unwrapped.available_model_ids[0]),
            "top_grasp_score": float(final_top.score),
            "top_grasp_width": float(final_top.width),
            "grasp_center_cam": final_grasp_center_cam.astype(float).tolist(),
            "grasp_center_world": final_grasp_center_world.astype(float).tolist(),
            "executed_grasp_center_world": _offset_grasp_center(
                final_grasp_center_world,
                final_tcp_rotation_world,
                args.grasp_world_z_offset_m,
                args.grasp_approach_offset_m,
            ).astype(float).tolist(),
            "grasp_rotation_world": final_grasp_rotation_world.astype(float).tolist(),
            "tcp_rotation_world": final_tcp_rotation_world.astype(float).tolist(),
            "used_anygrasp_orientation_for_control": True,
            "object_center_world_initial": final_object_center_world.astype(float).tolist(),
            "initial_object_height": final_result.initial_object_height,
            "final_object_height": final_result.final_object_height,
            "max_object_height": final_result.max_object_height,
            "lift_delta": final_result.final_object_height - final_result.initial_object_height,
            "max_lift_delta": final_result.max_object_height - final_result.initial_object_height,
            "final_tcp_world": final_result.final_tcp_world,
            "is_grasping_after_close": final_result.is_grasping_after_close,
            "is_grasping_after_lift": final_result.is_grasping_after_lift,
            "steps_per_phase": args.steps_per_phase,
            "max_attempts": args.max_attempts,
            "retry_mode": "reset",
            "candidate_top_k": args.candidate_top_k,
            "attempt_count": len(attempt_records),
            "attempts": attempt_records,
            "controller": "pd_ee_pose",
            "execution_strategy": "anygrasp_reset_retry_next_candidate",
            "grasp_world_z_offset_m": float(args.grasp_world_z_offset_m),
            "grasp_approach_offset_m": float(args.grasp_approach_offset_m),
        }

        save_rgbd_images(final_frame, output_dir, summary)
        draw_grasp_overlay(first_frame, first_grasps, output_dir / "grasp_overlay_initial.png", max_grasps=10)
        if initial_top_frame is not None:
            top_frame = initial_top_frame
            save_rgb_image(top_frame, output_dir / "rgb_top.png")
            top_grasps = first_grasps[:]
            top_grasps.transform(transform_between_camera_cv_frames(first_frame, top_frame))
            draw_grasp_overlay(top_frame, top_grasps, output_dir / "grasp_overlay_initial_top.png", max_grasps=10)
        if initial_side_frame is not None:
            side_frame = initial_side_frame
            save_rgb_image(side_frame, output_dir / "rgb_side.png")
            side_grasps = first_grasps[:]
            side_grasps.transform(transform_between_camera_cv_frames(first_frame, side_frame))
            draw_grasp_overlay(side_frame, side_grasps, output_dir / "grasp_overlay_initial_side.png", max_grasps=10)
        for camera_name, frames in frames_by_camera.items():
            save_mp4(np.stack(frames, axis=0), output_dir / f"execution_{camera_name}.mp4", fps=args.fps)
        write_json(output_dir / "summary.json", summary)
        print(f"saved {output_dir}")
    finally:
        env.close()


def _extend_frames(
    target: dict[str, list[np.ndarray]],
    source: dict[str, list[np.ndarray]],
) -> None:
    for camera_name, frames in source.items():
        target.setdefault(camera_name, []).extend(frames)


def _offset_grasp_center(
    grasp_center_world: np.ndarray,
    tcp_rotation_world: np.ndarray,
    world_z_offset_m: float,
    approach_offset_m: float,
) -> np.ndarray:
    offset = np.array([0.0, 0.0, world_z_offset_m], dtype=np.float32)
    offset += tcp_rotation_world[:, 2].astype(np.float32) * np.float32(approach_offset_m)
    return grasp_center_world.astype(np.float32) + offset


if __name__ == "__main__":
    main()
