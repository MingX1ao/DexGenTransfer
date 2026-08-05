from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd
from anygrasp_sapien.rl.grasp_generator_env import GraspGeneratorEnv
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one grasp-generator robot-space RL macro action."
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="AnyGraspDexGraspNetPick-v1")
    parser.add_argument("--hand-type", default="sharpa_wave_right")
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--object-code", default=None)
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet/meshdata"),
    )
    parser.add_argument("--dexgraspnet-mesh-scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument(
        "--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands")
    )
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--segmentation-point-count", type=int, default=2048)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--source-max-depth-m", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--action", type=float, nargs="+")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=None,
        help="Optional directory for executor camera MP4 files.",
    )
    parser.add_argument(
        "--video-camera",
        action="append",
        default=[],
        help="Camera to record; may be repeated.",
    )
    parser.add_argument("--placement-steps", type=int, default=2)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--lift-steps", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hand_adapter = get_hand_adapter(args.hand_type)
    add_robodex_to_path(args.robodex_root)
    execution_config = FreeHandExecutionConfig(
        lift_height_m=0.10,
        placement_steps=args.placement_steps,
        close_steps=args.close_steps,
        lift_steps=args.lift_steps,
    )
    max_episode_steps = (
        execution_config.placement_steps
        + execution_config.close_steps
        + execution_config.settle_steps
        + execution_config.lift_steps
        + 10
    )
    simulation_env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=hand_adapter.robodex_free_hand_uid,
        dexgraspnet_mesh_root=args.dexgraspnet_mesh_root,
        dexgraspnet_mesh_scale=args.dexgraspnet_mesh_scale,
        dexgraspnet_object_code=args.object_code,
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        control_mode="pd_joint_pos",
        max_episode_steps=max_episode_steps,
    )
    runtime = GeneratorRuntime(
        config=GeneratorRuntimeConfig(
            generator_checkpoint=args.generator_checkpoint,
            contact_checkpoint=args.contact_checkpoint,
            segmentation_checkpoint=args.segmentation_checkpoint,
            generator_weights=args.generator_weights,
            segmentation_point_count=args.segmentation_point_count,
            mano_root=args.mano_root,
            hand_assets_root=args.hand_assets_root,
            diffusion_steps=args.diffusion_steps,
            retarget_landmark_fit_steps=args.retarget_landmark_fit_steps,
            device=args.device,
            seed=args.seed,
        ),
        hand_adapter=hand_adapter,
    )

    def scene_points_fn(env, observation):
        frames = {
            name: extract_base_camera_rgbd(observation, name)
            for name in ("base_camera", "side_camera")
        }
        return build_world_fused_generator_pointcloud(
            frames,
            num_points=args.num_points,
            source_min_depth_m=0.0,
            source_max_depth_m=args.source_max_depth_m,
            seed=args.seed,
        ).world_points

    env = GraspGeneratorEnv.from_runtime(
        simulation_env=simulation_env,
        scene_points_fn=scene_points_fn,
        generator_runtime=runtime,
        execution_config=execution_config,
        query_point_count=args.segmentation_point_count,
        camera_names=tuple(args.video_camera),
    )
    try:
        started_at = time.perf_counter()
        observation, _ = env.reset(seed=args.seed)
        action = (
            np.zeros(env.action_space.shape, dtype=np.float32)
            if args.action is None
            else np.asarray(args.action, dtype=np.float32)
        )
        _, reward, _, _, info = env.step(action)
        elapsed_s = time.perf_counter() - started_at
        execution = info["execution"]
        video_paths = {}
        if args.video_dir is not None:
            for camera_name, frames in execution.frames_by_camera.items():
                if frames:
                    video_path = args.video_dir / (
                        f"{args.env_id}_obj{args.obj_id}_seed{args.seed}_{camera_name}.mp4"
                    )
                    save_mp4(np.asarray(frames), video_path)
                    video_paths[camera_name] = str(video_path)
        summary = {
            "obj_id": args.obj_id,
            "object_code": args.object_code,
            "seed": args.seed,
            "observation_size": int(observation.size),
            "action_size": int(env.action_space.shape[0]),
            "action": np.asarray(action, dtype=float).tolist(),
            "lift_height_m": execution_config.lift_height_m,
            "reward": reward,
            "reward_terms": info["reward_terms"],
            "success": info["success"],
            "failure": info["failure"],
            "execution_status": execution.execution_status,
            "failure_reason": execution.failure_reason,
            "grasping_after_close": execution.is_grasping_after_close,
            "grasping_after_lift": execution.is_grasping_after_lift,
            "initial_object_height": execution.initial_object_height,
            "final_object_height": execution.final_object_height,
            "max_object_height": execution.max_object_height,
            "placement_object_displacement_m": (
                execution.placement_object_displacement_m
            ),
            "retarget_fit_error": runtime_output_retarget_error(env),
            "elapsed_s": elapsed_s,
            "video_paths": video_paths,
        }
        text = json.dumps(summary, indent=2)
        print(text)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
    finally:
        env.close()


def runtime_output_retarget_error(env: GraspGeneratorEnv) -> dict[str, float]:
    return {
        str(name): float(value)
        for name, value in env._generated.retarget_fit_error.items()
    }


if __name__ == "__main__":
    main()
