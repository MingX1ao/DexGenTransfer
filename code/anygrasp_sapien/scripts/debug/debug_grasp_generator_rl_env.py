from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time

import numpy as np
import torch


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.generator.hand_registry import (
    get_hand_adapter,
    supported_hand_types,
)
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.rl.checkpoint import (
    load_checkpoint,
    runtime_compatibility_contract,
)
from anygrasp_sapien.rl.grasp_generator_env import GraspGeneratorEnv
from anygrasp_sapien.rl.action_transform import RobotHandTarget
from anygrasp_sapien.rl.ppo import PPOTrainer
from anygrasp_sapien.rl.policy import ResidualActorCritic, ResidualPolicyConfig
from anygrasp_sapien.rl.reward import RewardConfig
from anygrasp_sapien.scripts.train.train_grasp_generator_rl import (
    _resolve_policy_device,
    build_rl_contract,
)
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter


POINTCLOUD_CAMERAS = ("base_camera", "side_camera")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run and export one deterministic residual-PPO free-hand grasp in "
            "RoboDex/SAPIEN."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Residual PPO checkpoint produced by train_grasp_generator_rl.py.",
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="AnyGraspDexGraspNetPick-v1")
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="sharpa_wave_right",
    )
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
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument("--sim-backend", default="physx_cpu")
    parser.add_argument("--render-backend", default="sapien_cuda")
    parser.add_argument(
        "--action",
        type=float,
        nargs="+",
        help="Override the deterministic PPO action for residual debugging.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        choices=POINTCLOUD_CAMERAS,
        default=list(POINTCLOUD_CAMERAS),
    )
    parser.add_argument("--video-static-frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--placement-steps", type=int, default=2)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=50)
    parser.add_argument("--lift-height-m", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_args(args)
    hand_adapter = get_hand_adapter(args.hand_type)
    robodex_root = add_robodex_to_path(args.robodex_root)
    execution_config = FreeHandExecutionConfig(
        lift_height_m=args.lift_height_m,
        placement_steps=args.placement_steps,
        close_steps=args.close_steps,
        settle_steps=args.settle_steps,
        lift_steps=args.lift_steps,
    )
    rl_refine_steps = 6
    rl_close_steps = 10
    control_steps_per_action = 4
    # Keep the simulator horizon identical to the RL rollout horizon used by
    # train_grasp_generator_rl.py.
    max_episode_steps = (
        execution_config.generator_steps
        + (rl_refine_steps + rl_close_steps) * control_steps_per_action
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
        enabled_scene_cameras=tuple(dict.fromkeys((*POINTCLOUD_CAMERAS, *args.video_cameras))),
        enable_agent_cameras=False,
        control_mode="pd_joint_pos",
        max_episode_steps=max_episode_steps,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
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
    planning: dict[str, object] = {}

    def scene_points_fn(env, observation):
        frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(observation, name))
            for name in POINTCLOUD_CAMERAS
        }
        pointcloud = build_world_fused_generator_pointcloud(
            frames,
            num_points=args.num_points,
            source_min_depth_m=0.0,
            source_max_depth_m=args.source_max_depth_m,
            seed=args.seed,
        )
        planning["frames"] = frames
        planning["pointcloud"] = pointcloud
        planning["video_frames"] = _static_video_frames(
            observation,
            args.video_cameras,
            args.video_static_frames,
        )
        return pointcloud.world_points

    env = GraspGeneratorEnv.from_runtime(
        simulation_env=simulation_env,
        scene_points_fn=scene_points_fn,
        generator_runtime=runtime,
        execution_config=execution_config,
        reward_config=RewardConfig(
            lift_success_threshold_m=execution_config.lift_success_threshold_m
        ),
        camera_names=tuple(args.video_cameras),
        refine_steps=rl_refine_steps,
        close_steps=rl_close_steps,
        control_steps_per_action=control_steps_per_action,
    )
    try:
        started_at = time.perf_counter()
        observation, reset_info = env.reset(seed=args.seed)
        contract = build_rl_contract(
            _contract_args(args), env, runtime, hand_adapter, (args.object_code,)
        )
        trainer, checkpoint_payload = _load_policy(args, env, observation, contract)
        policy_actions = []
        executed_actions = []
        close_final_target = None
        close_final_policy_action = None
        close_final_action = None
        close_final_step = None
        close_final_policy_value = None
        close_final_policy_log_prob = None
        done = False
        while not done:
            rl_step = int(env._rl_step)
            policy_output = trainer.act(observation, deterministic=True)
            policy_action = policy_output.action.squeeze(0).cpu().numpy()
            action = (
                policy_action
                if args.action is None
                else np.asarray(args.action, dtype=np.float32)
            )
            if action.shape != env.action_space.shape:
                raise ValueError(
                    f"action has shape {action.shape}, expected {env.action_space.shape}"
                )
            current_translation, current_orientation, current_joints = (
                env._controller.current_target()
            )
            current_target = RobotHandTarget(
                root_translation=current_translation,
                root_orientation=current_orientation,
                joints=current_joints,
                joint_names=env.action_transform.joint_names,
            )
            corrected = env.action_transform.apply(current_target, action)
            observation, reward, terminated, truncated, info = env.step(action)
            # The exported RL hand represents the end of the final close
            # action, before the policy-controlled lift phase begins.
            if rl_step == env.refine_steps + env.close_steps - 1:
                final_translation, final_orientation, final_joints = (
                    env._controller.current_target()
                )
                close_final_target = RobotHandTarget(
                    root_translation=final_translation,
                    root_orientation=final_orientation,
                    joints=final_joints,
                    joint_names=env.action_transform.joint_names,
                )
                close_final_policy_action = policy_action.copy()
                close_final_action = action.copy()
                close_final_step = rl_step
                close_final_policy_value = float(policy_output.value.squeeze(0).cpu())
                close_final_policy_log_prob = float(
                    policy_output.log_prob.squeeze(0).cpu()
                )
            policy_actions.append(policy_action.astype(float).tolist())
            executed_actions.append(action.astype(float).tolist())
            done = bool(terminated or truncated)
        elapsed_s = time.perf_counter() - started_at
        _write_outputs(
            args=args,
            env=env,
            planning=planning,
            corrected=(close_final_target if close_final_target is not None else corrected),
            action=action,
            policy_action=policy_action,
            policy_actions=policy_actions,
            executed_actions=executed_actions,
            policy_output=policy_output,
            checkpoint_payload=checkpoint_payload,
            contract=contract,
            reset_info=reset_info,
            reward=reward,
            info=info,
            elapsed_s=elapsed_s,
            robodex_root=robodex_root,
            execution_config=execution_config,
            max_episode_steps=max_episode_steps,
            exported_stage=("close_final" if close_final_target is not None else "last_available"),
            exported_step=(close_final_step if close_final_step is not None else int(env._rl_step) - 1),
            exported_policy_action=(
                close_final_policy_action if close_final_policy_action is not None else policy_action
            ),
            exported_action=(close_final_action if close_final_action is not None else action),
            exported_policy_value=(
                close_final_policy_value
                if close_final_policy_value is not None
                else float(policy_output.value.squeeze(0).cpu())
            ),
            exported_policy_log_prob=(
                close_final_policy_log_prob
                if close_final_policy_log_prob is not None
                else float(policy_output.log_prob.squeeze(0).cpu())
            ),
        )
        print(f"saved {args.output_dir}")
    finally:
        env.close()


def _load_policy(args, env, observation, contract):
    policy_device = _resolve_policy_device(args.policy_device)
    saved = load_checkpoint(args.checkpoint, map_location=policy_device)
    policy_config = dict(saved.get("metadata", {}).get("policy", {}))
    policy = ResidualActorCritic(
        observation.size,
        env.action_space.shape[0],
        config=ResidualPolicyConfig(
            hidden_sizes=tuple(policy_config["hidden_sizes"]),
            point_hidden_size=int(policy_config.get("point_hidden_size", 16)),
            point_feature_size=int(policy_config.get("point_feature_size", 32)),
            prior_hidden_size=int(policy_config.get("prior_hidden_size", 64)),
            prior_feature_size=int(policy_config.get("prior_feature_size", 32)),
            hand_hidden_size=int(policy_config.get("hand_hidden_size", 64)),
            hand_feature_size=int(policy_config.get("hand_feature_size", 64)),
            initial_log_std=float(policy_config["initial_log_std"]),
            min_log_std=float(policy_config["min_log_std"]),
            max_log_std=float(policy_config["max_log_std"]),
        ),
    ).to(policy_device)
    trainer = PPOTrainer(policy)
    payload = load_checkpoint(
        args.checkpoint,
        policy=policy,
        expected_contract=runtime_compatibility_contract(contract),
        map_location=policy_device,
    )
    policy.eval()
    return trainer, payload


def _write_outputs(
    *,
    args,
    env,
    planning,
    corrected,
    action,
    policy_action,
    policy_actions,
    executed_actions,
    policy_output,
    checkpoint_payload,
    contract,
    reset_info,
    reward,
    info,
    elapsed_s,
    robodex_root,
    execution_config,
    max_episode_steps,
    exported_stage,
    exported_step,
    exported_policy_action,
    exported_action,
    exported_policy_value,
    exported_policy_log_prob,
) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = env._generated
    pointcloud = planning["pointcloud"]
    frames = planning["frames"]
    execution = info["execution"]
    robot_spec = env.generator_runtime.hand_adapter.create_spec(args.hand_assets_root)
    _export_geometry(output_dir, pointcloud, robot_spec, generated, corrected)

    policy_frame = frames["side_camera"]
    summary = {
        "status": "success" if info["success"] else "failed_grasp",
        "execution_mode": "policy_refine_close_then_fixed_settle_lift",
        "exported_hand_stage": exported_stage,
        "exported_hand_rl_step": int(exported_step),
        "env_id": args.env_id,
        "robot_uid": env.generator_runtime.hand_adapter.robodex_free_hand_uid,
        "hand_type": args.hand_type,
        "obj_id": int(args.obj_id),
        "object_code": args.object_code,
        "seed": int(args.seed),
        "robodex_root": str(robodex_root),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": int(checkpoint_payload.get("step", 0)),
        "checkpoint_update": int(checkpoint_payload.get("update", 0)),
        "action_source": "deterministic_actor_mean" if args.action is None else "cli_override",
        "policy_action": exported_policy_action.astype(float).tolist(),
        "executed_action": exported_action.astype(float).tolist(),
        "policy_actions": policy_actions,
        "executed_actions": executed_actions,
        "policy_value": exported_policy_value,
        "policy_log_prob": exported_policy_log_prob,
        "contract": contract,
        "generator_frame": "robodex_world_z_up",
        "pointcloud_source_frame": "robodex_world_z_up",
        "pointcloud_cameras": list(POINTCLOUD_CAMERAS),
        "video_cameras": list(args.video_cameras),
        "source_depth_filter_m": [0.0, float(args.source_max_depth_m)],
        "sampled_points_by_camera": {
            name: int(np.count_nonzero(pointcloud.source_names == name))
            for name in POINTCLOUD_CAMERAS
        },
        "filtered_points_by_camera": {
            name: int(pointcloud.filtered_points_by_source[name].shape[0])
            for name in POINTCLOUD_CAMERAS
        },
        "scene_point_stats": _pointcloud_stats(generated.scene_points),
        "segmented_object_point_stats": _pointcloud_stats(generated.object_points),
        "segmented_object_bbox_center_world": generated.object_center.astype(float).tolist(),
        "segmentation_score_stats": _score_stats(generated.segmentation_scores),
        "contact_score_stats": _score_stats(generated.contact_scores),
        "runtime": generated.metadata,
        "mano": {
            "wrist_translation": generated.wrist_translation.astype(float).tolist(),
            "mano_orient": generated.mano_orient.astype(float).tolist(),
            "hand_pose": generated.mano_hand_pose.astype(float).tolist(),
            "translation": generated.mano_translation.astype(float).tolist(),
        },
        "retarget_seed": {
            "robot_trans": generated.robot_trans.astype(float).tolist(),
            "robot_global_orient": generated.robot_global_orient.astype(float).tolist(),
            "robot_joints": generated.robot_joints.astype(float).tolist(),
            "robot_joint_names": generated.robot_joint_names,
            "fit_error": generated.retarget_fit_error,
        },
        "rl_corrected": {
            "robot_trans": corrected.root_translation.astype(float).tolist(),
            "robot_global_orient": corrected.root_orientation.astype(float).tolist(),
            "robot_joints": corrected.joints.astype(float).tolist(),
            "robot_joint_names": list(corrected.joint_names),
        },
        "reset_info": _json_compatible(reset_info),
        "reward": float(reward),
        "reward_terms": info["reward_terms"],
        "success": bool(info["success"]),
        "failure": info["failure"],
        "execution": _execution_summary(execution),
        "execution_config": {
            **asdict(execution_config),
            "max_episode_steps": int(max_episode_steps),
        },
        "elapsed_s": float(elapsed_s),
    }
    if "execution_exception" in info:
        summary["execution_exception"] = info["execution_exception"]
    save_rgbd_images(policy_frame, output_dir, summary)
    for camera_name, camera_frames in planning["video_frames"].items():
        save_mp4(
            np.stack(camera_frames, axis=0),
            output_dir / f"planning_{camera_name}.mp4",
            fps=args.fps,
        )
    for camera_name, camera_frames in execution.frames_by_camera.items():
        if camera_frames:
            save_mp4(
                np.stack(camera_frames, axis=0),
                output_dir / f"execution_{camera_name}.mp4",
                fps=args.fps,
            )
    write_json(output_dir / "summary.json", summary)


def _export_geometry(output_dir, pointcloud, robot_spec, generated, corrected) -> None:
    write_point_cloud_ply(
        output_dir / "scene_points_world.ply",
        pointcloud.world_points,
        (180, 180, 180),
    )
    for camera_name, camera_points in pointcloud.filtered_points_by_source.items():
        write_point_cloud_ply(
            output_dir / f"{camera_name}_points_after_depth_filter_world.ply",
            camera_points,
            (180, 180, 180),
        )
    write_point_cloud_ply(
        output_dir / "segmented_object_points_world.ply",
        generated.object_points,
        (80, 170, 255),
    )
    write_colored_point_cloud_ply(
        output_dir / "scene_contact_scores_world.ply",
        generated.contact_points,
        _heatmap_colors(generated.contact_scores),
    )
    write_colored_mesh_ply(
        output_dir / "mano_prior_world.ply",
        generated.mano_vertices,
        generated.mano_faces,
        _solid_colors(generated.mano_vertices.shape[0], (120, 220, 120)),
    )
    exporter = UrdfVisualMeshExporter(robot_spec.urdf_path)
    seed_vertices, seed_faces = exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=generated.robot_joints,
        trans=generated.robot_trans,
        global_orient=generated.robot_global_orient,
    )
    corrected_vertices, corrected_faces = exporter.mesh_for_pose(
        joint_names=list(corrected.joint_names),
        joints=corrected.joints,
        trans=corrected.root_translation,
        global_orient=corrected.root_orientation,
    )
    write_colored_mesh_ply(
        output_dir / "retargeted_hand_world.ply",
        seed_vertices,
        seed_faces,
        _solid_colors(seed_vertices.shape[0], (255, 130, 80)),
    )
    write_colored_mesh_ply(
        output_dir / "rl_corrected_hand_world.ply",
        corrected_vertices,
        corrected_faces,
        _solid_colors(corrected_vertices.shape[0], (80, 170, 255)),
    )
    # Keep the reference exporter name as an alias for downstream viewers.
    write_colored_mesh_ply(
        output_dir / "refined_hand_world.ply",
        corrected_vertices,
        corrected_faces,
        _solid_colors(corrected_vertices.shape[0], (80, 170, 255)),
    )


def _execution_summary(execution) -> dict[str, object]:
    return {
        "task_success": bool(execution.is_grasping_after_lift),
        "controller": "free_hand_pd_joint_pos_with_kinematic_root_lift",
        "phase_records": execution.phase_records,
        "target_hand_qpos": execution.target_hand_qpos.astype(float).tolist(),
        "target_hand_root_world": execution.target_hand_root_world,
        "final_hand_root_world": execution.final_hand_root_world,
        "initial_object_height": float(execution.initial_object_height),
        "final_object_height": float(execution.final_object_height),
        "max_object_height": float(execution.max_object_height),
        "lift_delta": float(execution.final_object_height - execution.initial_object_height),
        "max_lift_delta": float(execution.max_object_height - execution.initial_object_height),
        "placement_object_displacement_m": float(
            execution.placement_object_displacement_m
        ),
        "prelift_object_displacement_m": float(
            execution.prelift_object_displacement_m
        ),
        "lift_object_drop_m": float(execution.lift_object_drop_m),
        "max_object_slip_m": float(execution.max_object_slip_m),
        "max_finger_contact_count": int(execution.max_finger_contact_count),
        "max_palm_contact_count": int(execution.max_palm_contact_count),
        "max_finger_contact_impulse": float(
            execution.max_finger_contact_impulse
        ),
        "mean_finger_contact_impulse": float(
            execution.mean_finger_contact_impulse
        ),
        "max_palm_contact_impulse": float(execution.max_palm_contact_impulse),
        "mean_active_finger_contact_impulse": float(
            execution.mean_active_finger_contact_impulse
        ),
        "sustained_contact_fraction": float(execution.sustained_contact_fraction),
        "mean_contact_enclosure": float(execution.mean_contact_enclosure),
        "max_contact_penetration_depth_m": float(
            execution.max_contact_penetration_depth_m
        ),
        "object_equivalent_radius_m": float(execution.object_equivalent_radius_m),
        "object_followed_hand": bool(execution.object_followed_hand),
        "is_grasping_after_close": bool(execution.is_grasping_after_close),
        "is_grasping_after_lift": bool(execution.is_grasping_after_lift),
        "finger_contact_links": execution.finger_contact_links or {},
        "execution_status": execution.execution_status,
        "failure_reason": execution.failure_reason,
    }


def _contract_args(args: argparse.Namespace) -> argparse.Namespace:
    # build_rl_contract accepts the shared training CLI namespace.
    values = vars(args).copy()
    is_ycb = "ycb" in str(args.env_id).lower()
    values["dataset"] = "ycb" if is_ycb else "dexgraspnet"
    # Training uses the canonical custom YCB registration. Standard RoboDex
    # YCB aliases are still valid execution environments, but must map to the
    # same contract so a YCB-trained checkpoint can be loaded.
    if is_ycb:
        values["env_id"] = "AnyGraspYCBPick-v1"
    values["object_list"] = None
    return argparse.Namespace(**values)


def _static_video_frames(observation, camera_names, frame_count):
    frames = {}
    for camera_name in camera_names:
        frame = extract_base_camera_rgbd(observation, camera_name)
        rgb = np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
        frames[camera_name] = [rgb.copy() for _ in range(frame_count)]
    return frames


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_points <= 0 or args.segmentation_point_count <= 0:
        raise ValueError("point counts must be positive")
    if args.source_max_depth_m <= 0.0:
        raise ValueError("--source-max-depth-m must be positive")
    if args.video_static_frames <= 0 or args.fps <= 0:
        raise ValueError("--video-static-frames and --fps must be positive")
    if not args.video_cameras:
        raise ValueError("--video-cameras must contain at least one camera")


def _pointcloud_stats(points: np.ndarray) -> dict[str, object]:
    points = np.asarray(points, dtype=np.float32)
    norms = np.linalg.norm(points, axis=1)
    return {
        "count": int(points.shape[0]),
        "xyz_min": points.min(axis=0).astype(float).tolist(),
        "xyz_max": points.max(axis=0).astype(float).tolist(),
        "xyz_mean": points.mean(axis=0).astype(float).tolist(),
        "xyz_std": points.std(axis=0).astype(float).tolist(),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_mean": float(norms.mean()),
    }


def _score_stats(scores: np.ndarray) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    return {
        "min": float(scores.min()),
        "max": float(scores.max()),
        "mean": float(scores.mean()),
    }


def _json_compatible(value):
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), 0.0, 1.0)
    colors = np.zeros((clipped.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.clip(255.0 * clipped, 0, 255).astype(np.uint8)
    colors[:, 1] = np.clip(
        255.0 * (1.0 - np.abs(clipped - 0.5) * 2.0), 0, 255
    ).astype(np.uint8)
    colors[:, 2] = np.clip(255.0 * (1.0 - clipped), 0, 255).astype(np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


if __name__ == "__main__":
    main()
