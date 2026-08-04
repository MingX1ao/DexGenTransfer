from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.control.dexhand_execute import (
    DexHandExecutionConfig,
    execute_refined_dexhand_grasp,
)
from anygrasp_sapien.generator.hand_registry import get_hand_adapter, supported_hand_types
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.refinement.contact_refiner import (
    ContactRefinementConfig,
    ContactRefinementResult,
    ContactRefiner,
)
from anygrasp_sapien.simulation.robodex_env import (
    add_robodex_to_path,
    anygrasp_vertical_arm_qpos,
    make_grasping_env,
)
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run grasp_generator + contact refinement in RoboDex/SAPIEN."
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="SharpaPickSpecificSingleYCB-v1")
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="sharpa_wave_right",
    )
    parser.add_argument("--robot-uid", default="")
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--object-spawn-center-xy",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        help="World-frame center of the 0.2 x 0.2 m object spawn region.",
    )
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        default=[
            "base_camera",
            "recording_camera",
            "side_camera",
            "right_wrist_camera",
        ],
    )
    parser.add_argument(
        "--arm-init",
        choices=("anygrasp_vertical", "robot_rest"),
        default="robot_rest",
    )
    parser.add_argument(
        "--arm-init-qpos",
        type=float,
        nargs=7,
        default=None,
        help="Override the seven-joint reset pose for both Panda arms.",
    )
    parser.add_argument("--video-static-frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--override-wrist-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Override the RoboDex right wrist camera pose from this wrapper.",
    )
    parser.add_argument(
        "--wrist-camera-p",
        type=float,
        nargs=3,
        default=(-0.045, 0.0, 0.105),
        help="Palm-link-frame wrist camera translation used when override is enabled.",
    )
    parser.add_argument(
        "--wrist-camera-q",
        type=float,
        nargs=4,
        default=(0.5, 0.5, -0.5, 0.5),
        help="Palm-link-frame wrist camera quaternion wxyz used when override is enabled.",
    )
    parser.add_argument("--wrist-camera-fov-deg", type=float, default=70.0)
    parser.add_argument(
        "--head-camera-eye",
        type=float,
        nargs=3,
        default=(-0.5, -0.15, 0.6),
        help="RoboDex base-camera position for the current arm mounting.",
    )
    parser.add_argument(
        "--head-camera-target",
        type=float,
        nargs=3,
        default=(-0.15, -0.15, 0.10),
        help="RoboDex base-camera look-at target for the current arm mounting.",
    )
    parser.add_argument(
        "--recording-camera-eye",
        type=float,
        nargs=3,
        default=(-1.35, 0.0, 1.05),
        help="World-frame position of the video-only legacy base-camera view.",
    )
    parser.add_argument(
        "--recording-camera-target",
        type=float,
        nargs=3,
        default=(-0.10, 0.0, 0.15),
        help="World-frame look-at target of the video-only legacy base-camera view.",
    )
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--contact-checkpoint",
        type=Path,
        default=None,
        help="Optional contact checkpoint. Refinement is skipped when omitted.",
    )
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument(
        "--hand-assets-root",
        type=Path,
        default=Path("data/HandsAndObejects/hands"),
    )
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--refine-steps", type=int, default=0)
    parser.add_argument("--refine-contact-normal-weight", type=float, default=1e-2)
    parser.add_argument(
        "--num-points",
        type=int,
        default=8192,
        help=(
            "Scene points passed to segmentation. The v7 segmentation cache and "
            "generator checkpoint were built from 8192-point scenes."
        ),
    )
    parser.add_argument("--segmentation-threshold", type=float, default=0.5)
    parser.add_argument("--segmentation-point-count", type=int, default=2048)
    parser.add_argument(
        "--source-max-depth-m",
        type=float,
        default=1.0,
        help="Discard side-camera points beyond this depth.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pregrasp-distance-m", type=float, default=0.12)
    parser.add_argument("--lift-height-m", type=float, default=0.20)
    parser.add_argument("--preshape-fraction", type=float, default=0.5)
    parser.add_argument("--move-steps", type=int, default=200)
    parser.add_argument("--preshape-steps", type=int, default=30)
    parser.add_argument("--approach-steps", type=int, default=80)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument(
        "--contract-fraction",
        type=float,
        default=0.2,
        help="Move hand joints this fraction farther toward their closed (upper) limits after closing.",
    )
    parser.add_argument("--contract-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=100)
    parser.add_argument("--pose-position-gain", type=float, default=0.5)
    parser.add_argument("--pose-rotation-gain", type=float, default=0.5)
    parser.add_argument("--max-position-step-m", type=float, default=0.01)
    parser.add_argument("--max-rotation-step-deg", type=float, default=1.0)
    parser.add_argument("--position-deadband-m", type=float, default=5e-4)
    parser.add_argument("--rotation-deadband-deg", type=float, default=0.5)
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Execution horizon. Defaults to the sum of all phases plus 10 steps.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_points <= 0 or args.segmentation_point_count <= 0:
        raise ValueError("point counts must be positive")
    if not 0.0 <= args.segmentation_threshold <= 1.0:
        raise ValueError("--segmentation-threshold must be between 0 and 1")
    if args.source_max_depth_m <= 0.0:
        raise ValueError("--source-max-depth-m must be positive")
    hand_adapter = get_hand_adapter(args.hand_type)
    robot_uid = args.robot_uid or hand_adapter.robodex_robot_uid
    policy_camera = "side_camera"
    pointcloud_cameras = ("base_camera", "side_camera")
    robodex_root = add_robodex_to_path(args.robodex_root)
    arm_init_qpos = _resolve_arm_init_qpos(args)
    max_episode_steps = _resolve_max_episode_steps(args)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=robot_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        head_camera_eye=tuple(args.head_camera_eye),
        head_camera_target=tuple(args.head_camera_target),
        recording_camera_eye=tuple(args.recording_camera_eye),
        recording_camera_target=tuple(args.recording_camera_target),
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        dexhand_arm_init_qpos=arm_init_qpos,
        dexhand_wrist_camera_p=tuple(args.wrist_camera_p)
        if args.override_wrist_camera
        else None,
        dexhand_wrist_camera_q=tuple(args.wrist_camera_q)
        if args.override_wrist_camera
        else None,
        dexhand_wrist_camera_fov_deg=args.wrist_camera_fov_deg,
        control_mode="pd_ee_delta_pose",
        max_episode_steps=max_episode_steps,
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
            for name in pointcloud_cameras
        }
        frame = frames[policy_camera]
        video_cameras = _video_cameras(args.video_cameras, policy_camera)
        video_frames = _static_video_frames(
            obs=obs,
            camera_names=video_cameras,
            frame_count=args.video_static_frames,
        )
        world_t_policy_camera = _invert_rigid_transform(
            _as_homogeneous_extrinsic(frame.extrinsic_cv)
        )
        runtime = GeneratorRuntime(
            config=GeneratorRuntimeConfig(
                generator_checkpoint=args.generator_checkpoint,
                contact_checkpoint=args.contact_checkpoint,
                segmentation_checkpoint=args.segmentation_checkpoint,
                generator_weights=args.generator_weights,
                posterior_conditioning=args.posterior_conditioning,
                segmentation_threshold=args.segmentation_threshold,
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
        pointcloud = build_world_fused_generator_pointcloud(
            frames,
            num_points=args.num_points,
            source_min_depth_m=0.0,
            source_max_depth_m=args.source_max_depth_m,
            seed=args.seed,
        )
        generated = runtime.run(pointcloud.world_points)
        robot_spec = hand_adapter.create_spec(args.hand_assets_root)
        if args.contact_checkpoint is None:
            refined = ContactRefinementResult(
                robot_trans=generated.robot_trans,
                robot_global_orient=generated.robot_global_orient,
                robot_joints=generated.robot_joints,
                history=[],
                metadata={
                    "enabled": False,
                    "reason": "contact_checkpoint_not_provided",
                },
            )
        else:
            assert generated.contact_points is not None
            assert generated.contact_scores is not None
            refiner = ContactRefiner(
                robot_spec=robot_spec,
                config=ContactRefinementConfig(
                    steps=args.refine_steps,
                    contact_normal_weight=args.refine_contact_normal_weight,
                    device=args.device,
                ),
            )
            refined = refiner.refine(
                object_points=generated.contact_points,
                contact_scores=generated.contact_scores,
                sdf_object_points=generated.object_points,
                seed_trans=generated.robot_trans,
                seed_global_orient=generated.robot_global_orient,
                seed_joints=generated.robot_joints,
            )
        execution = None
        execution_error = None
        execution_traceback = None
        if args.execute:
            try:
                execution = execute_refined_dexhand_grasp(
                    env,
                    refined_hand_trans_world=refined.robot_trans,
                    refined_hand_global_orient_world=refined.robot_global_orient,
                    refined_hand_joints=refined.robot_joints,
                    refined_hand_joint_names=generated.robot_joint_names,
                    object_center_world=generated.object_center,
                    camera_names=video_cameras,
                    config=DexHandExecutionConfig(
                        pregrasp_distance_m=args.pregrasp_distance_m,
                        lift_height_m=args.lift_height_m,
                        preshape_fraction=args.preshape_fraction,
                        move_steps=args.move_steps,
                        preshape_steps=args.preshape_steps,
                        approach_steps=args.approach_steps,
                        close_steps=args.close_steps,
                        settle_steps=args.settle_steps,
                        contract_fraction=args.contract_fraction,
                        contract_steps=args.contract_steps,
                        lift_steps=args.lift_steps,
                        pose_position_gain=args.pose_position_gain,
                        pose_rotation_gain=args.pose_rotation_gain,
                        max_position_step_m=args.max_position_step_m,
                        max_rotation_step_rad=np.deg2rad(args.max_rotation_step_deg),
                        position_deadband_m=args.position_deadband_m,
                        rotation_deadband_rad=np.deg2rad(args.rotation_deadband_deg),
                    ),
                )
            except Exception as exc:
                execution_error = exc
                execution_traceback = sys.exc_info()[2]
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        _export_debug(
            output_dir=output_dir,
            pointcloud=pointcloud,
            world_t_policy_camera=world_t_policy_camera,
            robot_spec=robot_spec,
            generated=generated,
            refined=refined,
        )
        summary = {
            "status": _execution_status(execution, execution_error),
            "execute": bool(args.execute),
            "execution_error": (
                None
                if execution_error is None
                else {
                    "type": type(execution_error).__name__,
                    "message": str(execution_error),
                }
            ),
            "env_id": args.env_id,
            "robot_uid": robot_uid,
            "controlled_side": "right",
            "left_side_control": (
                "hold_reset_joint_positions"
                if robot_uid == "panda_dual_sharpa_hand_trapezoid_base"
                else "not_applicable"
            ),
            "hand_type": args.hand_type,
            "policy_camera": policy_camera,
            "pointcloud_cameras": list(pointcloud_cameras),
            "video_cameras": video_cameras,
            "recording_camera": {
                "policy_input": False,
                "eye": list(args.recording_camera_eye),
                "target": list(args.recording_camera_target),
            },
            "wrist_camera_override": {
                "enabled": bool(args.override_wrist_camera),
                "p": list(args.wrist_camera_p)
                if args.override_wrist_camera
                else None,
                "q_wxyz": list(args.wrist_camera_q)
                if args.override_wrist_camera
                else None,
                "fov_deg": float(args.wrist_camera_fov_deg),
            },
            "arm_init": args.arm_init,
            "arm_init_qpos": None if arm_init_qpos is None else list(arm_init_qpos),
            "obj_id": int(args.obj_id),
            "object_spawn_center_xy": list(args.object_spawn_center_xy),
            "object_spawn_range_xy": [
                [
                    float(args.object_spawn_center_xy[0] - 0.1),
                    float(args.object_spawn_center_xy[0] + 0.1),
                ],
                [
                    float(args.object_spawn_center_xy[1] - 0.1),
                    float(args.object_spawn_center_xy[1] + 0.1),
                ],
            ],
            "seed": int(args.seed),
            "robodex_root": str(robodex_root),
            "generator_frame": "robodex_world_z_up",
            "pointcloud_source_frame": "robodex_world_z_up",
            "world_T_policy_camera": world_t_policy_camera.astype(float).tolist(),
            "source_depth_filter_m": [0.0, float(args.source_max_depth_m)],
            "sampled_points_by_camera": {
                name: int(np.count_nonzero(pointcloud.source_names == name))
                for name in pointcloud_cameras
            },
            "filtered_points_by_camera": {
                name: int(pointcloud.filtered_points_by_source[name].shape[0])
                for name in pointcloud_cameras
            },
            "scene_point_stats": _pointcloud_stats(generated.scene_points),
            "segmented_object_point_stats": _pointcloud_stats(generated.object_points),
            "segmented_object_bbox_center_world": generated.object_center.astype(
                float
            ).tolist(),
            "segmentation_score_stats": _score_stats(generated.segmentation_scores),
            "contact_score_stats": (
                None
                if generated.contact_scores is None
                else _score_stats(generated.contact_scores)
            ),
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
            "refined": {
                "enabled": args.contact_checkpoint is not None,
                "robot_trans": refined.robot_trans.astype(float).tolist(),
                "robot_global_orient": refined.robot_global_orient.astype(float).tolist(),
                "robot_joints": refined.robot_joints.astype(float).tolist(),
                "history": refined.history,
                "metadata": refined.metadata,
            },
            "execution": _execution_summary(execution),
            "execution_config": {
                "max_episode_steps": max_episode_steps,
                "pregrasp_distance_m": float(args.pregrasp_distance_m),
                "lift_height_m": float(args.lift_height_m),
                "preshape_fraction": float(args.preshape_fraction),
                "move_steps": int(args.move_steps),
                "preshape_steps": int(args.preshape_steps),
                "approach_steps": int(args.approach_steps),
                "close_steps": int(args.close_steps),
                "settle_steps": int(args.settle_steps),
                "contract_fraction": float(args.contract_fraction),
                "contract_steps": int(args.contract_steps),
                "lift_steps": int(args.lift_steps),
                "pose_position_gain": float(args.pose_position_gain),
                "pose_rotation_gain": float(args.pose_rotation_gain),
                "max_position_step_m": float(args.max_position_step_m),
                "max_rotation_step_deg": float(args.max_rotation_step_deg),
                "position_deadband_m": float(args.position_deadband_m),
                "rotation_deadband_deg": float(args.rotation_deadband_deg),
            },
        }
        save_rgbd_images(frame, output_dir, summary)
        for camera_name, frames in video_frames.items():
            save_mp4(
                np.stack(frames, axis=0),
                output_dir / f"planning_{camera_name}.mp4",
                fps=args.fps,
            )
        if execution is not None:
            for camera_name, frames in execution.frames_by_camera.items():
                if frames:
                    save_mp4(
                        np.stack(frames, axis=0),
                        output_dir / f"execution_{camera_name}.mp4",
                        fps=args.fps,
                    )
        write_json(output_dir / "summary.json", summary)
        print(f"saved {output_dir}")
        if execution_error is not None:
            print(
                "execution failed; planning observations and debug outputs were saved",
                file=sys.stderr,
            )
            raise execution_error.with_traceback(execution_traceback)
    finally:
        env.close()


def _export_debug(
    *,
    output_dir: Path,
    pointcloud,
    world_t_policy_camera: np.ndarray,
    robot_spec,
    generated,
    refined,
) -> None:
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
    if generated.contact_points is not None and generated.contact_scores is not None:
        write_colored_point_cloud_ply(
            output_dir / "scene_contact_scores_world.ply",
            generated.contact_points,
            _heatmap_colors(generated.contact_scores),
        )
    mano_vertices = generated.mano_vertices
    write_colored_mesh_ply(
        output_dir / "mano_prior_world.ply",
        mano_vertices,
        generated.mano_faces,
        _solid_colors(mano_vertices.shape[0], (120, 220, 120)),
    )
    mesh_exporter = UrdfVisualMeshExporter(robot_spec.urdf_path)
    seed_vertices, seed_faces = mesh_exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=generated.robot_joints,
        trans=generated.robot_trans,
        global_orient=generated.robot_global_orient,
    )
    refined_vertices, refined_faces = mesh_exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=refined.robot_joints,
        trans=refined.robot_trans,
        global_orient=refined.robot_global_orient,
    )
    write_colored_mesh_ply(
        output_dir / "retargeted_hand_world.ply",
        seed_vertices,
        seed_faces,
        _solid_colors(seed_vertices.shape[0], (255, 130, 80)),
    )
    write_colored_mesh_ply(
        output_dir / "refined_hand_world.ply",
        refined_vertices,
        refined_faces,
        _solid_colors(refined_vertices.shape[0], (80, 170, 255)),
    )


def _as_homogeneous_extrinsic(extrinsic_cv: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :4] = np.asarray(extrinsic_cv, dtype=np.float32).reshape(3, 4)
    return transform


def _invert_rigid_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return (vector / norm).astype(np.float32)


def _pointcloud_stats(points: np.ndarray) -> dict[str, object]:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        return {
            "count": int(points.shape[0]) if points.ndim >= 1 else 0,
        }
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


def _execution_status(execution, execution_error=None) -> str:
    if execution_error is not None:
        return "execution_error_debug_saved"
    if execution is None:
        return "planned_from_rgbd_not_executed"
    return "success" if execution.is_grasping_after_lift else "failed_grasp"


def _resolve_max_episode_steps(args: argparse.Namespace) -> int | None:
    if args.max_episode_steps is not None:
        if args.max_episode_steps <= 0:
            raise ValueError("--max-episode-steps must be positive")
        return int(args.max_episode_steps)
    if not args.execute:
        return None
    phase_steps = sum(
        int(value)
        for value in (
            args.move_steps,
            args.preshape_steps,
            args.approach_steps,
            args.close_steps,
            args.settle_steps,
            args.contract_steps,
            args.lift_steps,
        )
    )
    return phase_steps + 10


def _execution_summary(execution) -> dict[str, object] | None:
    if execution is None:
        return None
    return {
        "task_success": bool(execution.is_grasping_after_lift),
        "controller": "robodex_pd_ee_delta_pose_right_arm_left_hold",
        "phase_records": execution.phase_records,
        "pregrasp_arm_qpos": execution.pregrasp_arm_qpos.astype(float).tolist(),
        "grasp_arm_qpos": execution.grasp_arm_qpos.astype(float).tolist(),
        "lift_arm_qpos": execution.lift_arm_qpos.astype(float).tolist(),
        "target_hand_qpos": execution.target_hand_qpos.astype(float).tolist(),
        "initial_object_height": execution.initial_object_height,
        "final_object_height": execution.final_object_height,
        "max_object_height": execution.max_object_height,
        "lift_delta": execution.final_object_height - execution.initial_object_height,
        "max_lift_delta": execution.max_object_height - execution.initial_object_height,
        "final_palm_world": execution.final_palm_world,
        "is_grasping_after_close": execution.is_grasping_after_close,
        "is_grasping_after_lift": execution.is_grasping_after_lift,
    }


def _video_cameras(requested: list[str], policy_camera: str) -> list[str]:
    names = list(requested)
    if policy_camera not in names:
        names.append(policy_camera)
    return names


def _resolve_arm_init_qpos(args: argparse.Namespace) -> tuple[float, ...] | None:
    if args.arm_init_qpos is not None:
        return tuple(float(value) for value in args.arm_init_qpos)
    if args.arm_init == "robot_rest":
        return None
    return anygrasp_vertical_arm_qpos()


def _static_video_frames(
    *,
    obs: dict,
    camera_names: list[str],
    frame_count: int,
) -> dict[str, list[np.ndarray]]:
    if frame_count <= 0:
        raise ValueError("--video-static-frames must be positive")
    frames: dict[str, list[np.ndarray]] = {}
    for camera_name in camera_names:
        frame = extract_base_camera_rgbd(obs, camera_name)
        rgb = np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
        frames[camera_name] = [rgb.copy() for _ in range(int(frame_count))]
    return frames


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    clipped = np.clip(values, 0.0, 1.0)
    colors = np.zeros((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.clip(255.0 * clipped, 0, 255).astype(np.uint8)
    colors[:, 1] = np.clip(
        255.0 * (1.0 - np.abs(clipped - 0.5) * 2.0),
        0,
        255,
    ).astype(np.uint8)
    colors[:, 2] = np.clip(255.0 * (1.0 - clipped), 0, 255).astype(np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)




if __name__ == "__main__":
    main()
