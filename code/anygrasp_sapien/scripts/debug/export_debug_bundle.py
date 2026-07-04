from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.debug.export import save_rgb_image, save_rgbd_images, write_json
from anygrasp_sapien.debug.grasp_render import draw_grasp_overlay
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.inference.anygrasp_runner import AnyGraspRunner
from anygrasp_sapien.perception.pointcloud import build_anygrasp_pointcloud
from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd, to_numpy
from anygrasp_sapien.perception.transforms import transform_between_camera_cv_frames
from anygrasp_sapien.perception.workspace import workspace_around_camera_point, world_point_to_camera_cv
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--anygrasp-sdk-root", default="data/githubRepo/anygrasp_sdk/grasp_detection")
    parser.add_argument(
        "--checkpoint-path",
        default="data/githubRepo/anygrasp_sdk/grasp_detection/log/checkpoint_detection.pth",
    )
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-camera", default="hand_camera")
    parser.add_argument("--video-cameras", nargs="+", default=["base_camera", "side_camera", "hand_camera"])
    parser.add_argument("--head-camera-eye", type=float, nargs=3, default=(0.38, -0.32, 0.52))
    parser.add_argument("--head-camera-target", type=float, nargs=3, default=(-0.08, -0.02, 0.13))
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--output-dir", default="outputs/anygrasp_sapien/debug_bundle_seed0_obj2")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--min-depth-m", type=float, default=0.01)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--workspace-radius-xy-m", type=float, default=0.18)
    parser.add_argument("--workspace-radius-z-m", type=float, default=0.25)
    parser.add_argument("--max-render-grasps", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    robodex_root = add_robodex_to_path(args.robodex_root)

    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=args.robot_uid,
        head_camera_eye=tuple(args.head_camera_eye),
        head_camera_target=tuple(args.head_camera_target),
        camera_width=args.camera_width,
        camera_height=args.camera_height,
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        frames = []

        policy_frame = extract_base_camera_rgbd(obs, args.policy_camera)
        frames_by_camera = {}
        for camera_name in args.video_cameras:
            video_frame = extract_base_camera_rgbd(obs, camera_name)
            frames_by_camera[camera_name] = [(video_frame.rgb * 255.0).astype(np.uint8)]

        for _ in range(args.frames - 1):
            for camera_name in args.video_cameras:
                frames_by_camera[camera_name].append(frames_by_camera[camera_name][0])

        policy_frame = extract_base_camera_rgbd(obs, args.policy_camera)
        points_cam, colors = build_anygrasp_pointcloud(policy_frame, args.min_depth_m, args.max_depth_m)

        object_center_world = to_numpy(env.unwrapped.obj.pose.p)[0].astype(np.float32)
        object_center_cam = world_point_to_camera_cv(policy_frame, object_center_world)
        workspace_lims = workspace_around_camera_point(
            object_center_cam,
            args.workspace_radius_xy_m,
            args.workspace_radius_z_m,
        )

        runner = AnyGraspRunner(args.anygrasp_sdk_root, args.checkpoint_path)
        grasps, _ = runner.run(points_cam, colors, workspace_lims)

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for stale_npy in output_dir.glob("*.npy"):
            stale_npy.unlink()
        for stale_image in ["grasps_render.png"]:
            stale_path = output_dir / stale_image
            if stale_path.exists():
                stale_path.unlink()

        summary = {
            "env_id": args.env_id,
            "robot_uid": args.robot_uid,
            "obj_id": args.obj_id,
            "seed": args.seed,
            "policy_camera": args.policy_camera,
            "video_cameras": list(args.video_cameras),
            "head_camera_eye": list(args.head_camera_eye),
            "head_camera_target": list(args.head_camera_target),
            "camera_width": int(args.camera_width),
            "camera_height": int(args.camera_height),
            "robodex_root": str(robodex_root),
            "object_model_id": str(env.unwrapped.available_model_ids[0]),
            "object_center_world": object_center_world.tolist(),
            "object_center_cam": object_center_cam.tolist(),
            "workspace_lims": workspace_lims,
            "rgb_shape": list(policy_frame.rgb.shape),
            "depth_shape": list(policy_frame.depth_m.shape),
            "depth_min_m": float(policy_frame.depth_m[policy_frame.depth_m > 0].min()),
            "depth_max_m": float(policy_frame.depth_m.max()),
            "point_count": int(points_cam.shape[0]),
            "frame_count": int(args.frames),
            "fps": int(args.fps),
            "video_motion": "static_repeated_frame",
            "grasp_count": int(len(grasps)),
        }
        if len(grasps) > 0:
            summary.update(
                {
                    "top_grasp_score": float(grasps[0].score),
                    "top_grasp_width": float(grasps[0].width),
                    "top_grasp_translation_cam": grasps[0].translation.astype(float).tolist(),
                }
            )

        for camera_name, frames in frames_by_camera.items():
            save_mp4(np.stack(frames, axis=0), output_dir / f"{camera_name}.mp4", fps=args.fps)
        save_rgbd_images(policy_frame, output_dir, summary)
        draw_grasp_overlay(
            policy_frame,
            grasps,
            output_dir / "grasp_overlay.png",
            max_grasps=args.max_render_grasps,
        )
        if args.policy_camera != "base_camera":
            top_frame = extract_base_camera_rgbd(obs, "base_camera")
            save_rgb_image(top_frame, output_dir / "rgb_top.png")
            top_grasps = grasps[:]
            top_grasps.transform(transform_between_camera_cv_frames(policy_frame, top_frame))
            draw_grasp_overlay(
                top_frame,
                top_grasps,
                output_dir / "grasp_overlay_top.png",
                max_grasps=args.max_render_grasps,
            )
        if args.policy_camera != "side_camera":
            side_frame = extract_base_camera_rgbd(obs, "side_camera")
            save_rgb_image(side_frame, output_dir / "rgb_side.png")
            side_grasps = grasps[:]
            side_grasps.transform(transform_between_camera_cv_frames(policy_frame, side_frame))
            draw_grasp_overlay(
                side_frame,
                side_grasps,
                output_dir / "grasp_overlay_side.png",
                max_grasps=args.max_render_grasps,
            )
        write_json(output_dir / "summary.json", summary)
        print(f"saved {output_dir}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
