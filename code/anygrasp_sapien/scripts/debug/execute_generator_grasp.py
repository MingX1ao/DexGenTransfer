from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.control.free_hand_execute import (
    FreeHandExecutionConfig,
    SequentialFreeHandExecutor,
    free_hand_joint_limits,
)
from anygrasp_sapien.generator.hand_registry import get_hand_adapter, supported_hand_types
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.refinement.semantic_contact_refiner import (
    SemanticContactRefinementConfig,
    SemanticContactRefiner,
)
from anygrasp_sapien.simulation.robodex_env import (
    add_robodex_to_path,
    make_grasping_env,
)
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter
from grasp_generator.retargeting.mano_model import MANO_FINGER_NAMES


FINGER_COLORS = np.asarray(
    (
        (180, 180, 180),
        (235, 85, 85),
        (70, 150, 235),
        (70, 185, 105),
        (235, 175, 55),
        (170, 95, 220),
    ),
    dtype=np.uint8,
)
DEFAULT_SEMANTIC_REFINEMENT = SemanticContactRefinementConfig()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run generator MANO inference, geometric semantic-contact retargeting "
            "refinement, and optional execution in RoboDex/SAPIEN."
        )
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="SharpaPickSpecificSingleYCB-v1")
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="sharpa_wave_right",
    )
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--object-spawn-center-xy",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        help="Exact world-frame x and y coordinates used for the object.",
    )
    parser.add_argument(
        "--object-yaw-deg",
        type=float,
        default=0.0,
        help="Exact world-frame object yaw in degrees.",
    )
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        choices=("base_camera", "side_camera"),
        default=["base_camera", "side_camera"],
    )
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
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
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.010)
    parser.add_argument(
        "--finger-segments",
        nargs="+",
        default=("proximal", "middle", "distal", "fingertip"),
        choices=("proximal", "middle", "distal", "fingertip"),
    )
    parser.add_argument(
        "--semantic-refine-steps",
        type=int,
        default=DEFAULT_SEMANTIC_REFINEMENT.steps,
    )
    parser.add_argument(
        "--semantic-learning-rate",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.learning_rate,
    )
    parser.add_argument(
        "--semantic-top-points-per-finger",
        type=int,
        default=DEFAULT_SEMANTIC_REFINEMENT.top_contact_points_per_finger,
    )
    parser.add_argument(
        "--semantic-contact-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.contact_weight,
    )
    parser.add_argument(
        "--semantic-contact-normal-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.contact_normal_weight,
    )
    parser.add_argument(
        "--semantic-coverage-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.coverage_weight,
    )
    parser.add_argument(
        "--semantic-thumb-loss-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.thumb_loss_weight,
        help=(
            "Relative thumb weight in semantic contact, normal, and coverage losses."
        ),
    )
    parser.add_argument(
        "--semantic-pinky-loss-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.pinky_loss_weight,
        help=(
            "Relative pinky weight in semantic contact, normal, and coverage losses."
        ),
    )
    parser.add_argument(
        "--semantic-coverage-topk-fraction",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.coverage_topk_fraction,
    )
    parser.add_argument(
        "--semantic-seed-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.seed_weight,
    )
    parser.add_argument(
        "--semantic-wrist-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.wrist_weight,
    )
    parser.add_argument(
        "--semantic-penetration-weight",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.penetration_weight,
    )
    parser.add_argument(
        "--semantic-penetration-margin-m",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.penetration_margin_m,
    )
    parser.add_argument(
        "--semantic-surface-inner-max-angle-deg",
        type=float,
        default=DEFAULT_SEMANTIC_REFINEMENT.surface_inner_max_angle_deg,
    )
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--lift-height-m", type=float, default=0.10)
    parser.add_argument("--preshape-fraction", type=float, default=0.5)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument(
        "--contract-fraction",
        type=float,
        default=0.2,
        help="Move hand joints this fraction farther toward their closed (upper) limits after closing.",
    )
    parser.add_argument("--contract-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=50)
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
    if min(
        args.contact_sigma_m,
        args.contact_d_max_m,
        args.contact_binary_threshold_m,
    ) <= 0.0:
        raise ValueError("geometric contact distances must be positive")
    if args.contact_binary_threshold_m > args.contact_d_max_m:
        raise ValueError("--contact-binary-threshold-m must not exceed --contact-d-max-m")
    if args.semantic_refine_steps < 0:
        raise ValueError("--semantic-refine-steps must be positive")
    if (
        args.semantic_thumb_loss_weight <= 0
        or args.semantic_pinky_loss_weight <= 0
    ):
        raise ValueError("semantic thumb and pinky loss weights must be positive")
    if not 0.0 <= args.contract_fraction <= 1.0:
        raise ValueError("--contract-fraction must be between 0 and 1")
    if args.contract_steps <= 0:
        raise ValueError("--contract-steps must be positive")
    hand_adapter = get_hand_adapter(args.hand_type)
    robot_uid = hand_adapter.robodex_free_hand_uid
    policy_camera = "side_camera"
    pointcloud_cameras = ("base_camera", "side_camera")
    robodex_root = add_robodex_to_path(args.robodex_root)
    max_episode_steps = _resolve_max_episode_steps(args)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=robot_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        enabled_scene_cameras=tuple(pointcloud_cameras),
        enable_agent_cameras=False,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        control_mode="pd_joint_pos",
        max_episode_steps=max_episode_steps,
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        _set_object_planar_pose(
            env,
            xy=tuple(args.object_spawn_center_xy),
            yaw_deg=float(args.object_yaw_deg),
        )
        obs = env.unwrapped.get_obs()
        frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
            for name in pointcloud_cameras
        }
        frame = frames[policy_camera]
        video_cameras = _video_cameras(args.video_cameras, policy_camera)
        world_t_policy_camera = _invert_rigid_transform(
            _as_homogeneous_extrinsic(frame.extrinsic_cv)
        )
        runtime = GeneratorRuntime(
            config=GeneratorRuntimeConfig(
                generator_checkpoint=args.generator_checkpoint,
                contact_checkpoint=None,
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
        semantic_contacts = _geometric_semantic_contacts(
            object_points=generated.object_points,
            mano_vertices=generated.mano_vertices,
            finger_indices=runtime.mano_model.finger_vertex_indices(
                tuple(args.finger_segments)
            ),
            sigma_m=float(args.contact_sigma_m),
            d_max_m=float(args.contact_d_max_m),
            binary_threshold_m=float(args.contact_binary_threshold_m),
        )
        refiner = SemanticContactRefiner(
            robot_spec=robot_spec,
            config=SemanticContactRefinementConfig(
                steps=int(args.semantic_refine_steps),
                learning_rate=float(args.semantic_learning_rate),
                top_contact_points_per_finger=int(
                    args.semantic_top_points_per_finger
                ),
                contact_weight=float(args.semantic_contact_weight),
                contact_normal_weight=float(args.semantic_contact_normal_weight),
                coverage_weight=float(args.semantic_coverage_weight),
                thumb_loss_weight=float(args.semantic_thumb_loss_weight),
                pinky_loss_weight=float(args.semantic_pinky_loss_weight),
                coverage_topk_fraction=float(
                    args.semantic_coverage_topk_fraction
                ),
                seed_weight=float(args.semantic_seed_weight),
                wrist_weight=float(args.semantic_wrist_weight),
                penetration_weight=float(args.semantic_penetration_weight),
                penetration_margin_m=float(args.semantic_penetration_margin_m),
                surface_inner_max_angle_deg=float(
                    args.semantic_surface_inner_max_angle_deg
                ),
                device=args.device,
                record_history=True,
            ),
        )
        with torch.enable_grad():
            refined = refiner.refine(
                object_points=generated.object_points,
                contact_scores=semantic_contacts["scores"],
                contact_binary=semantic_contacts["binary"],
                contact_finger_labels=semantic_contacts["labels"],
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
                execution = _execute_refined_free_hand_grasp(
                    env,
                    refined_hand_trans_world=refined.robot_trans,
                    refined_hand_global_orient_world=refined.robot_global_orient,
                    refined_hand_joints=refined.robot_joints,
                    refined_hand_joint_names=generated.robot_joint_names,
                    camera_names=video_cameras,
                    config=FreeHandExecutionConfig(
                        lift_height_m=args.lift_height_m,
                        preshape_fraction=args.preshape_fraction,
                        generator_steps=args.close_steps,
                        settle_steps=args.settle_steps,
                        lift_steps=args.lift_steps,
                    ),
                    contract_fraction=float(args.contract_fraction),
                    contract_steps=int(args.contract_steps),
                )
            except Exception as exc:
                execution_error = exc
                execution_traceback = sys.exc_info()[2]
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        _remove_obsolete_debug_outputs(output_dir)
        _export_debug(
            output_dir=output_dir,
            pointcloud=pointcloud,
            robot_spec=robot_spec,
            generated=generated,
            refined=refined,
            semantic_contacts=semantic_contacts,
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
            "hand_type": args.hand_type,
            "policy_camera": policy_camera,
            "pointcloud_cameras": list(pointcloud_cameras),
            "video_cameras": video_cameras,
            "obj_id": int(args.obj_id),
            "object_spawn_center_xy": list(args.object_spawn_center_xy),
            "object_yaw_deg": float(args.object_yaw_deg),
            "object_spawn_range_xy": [
                [
                    float(args.object_spawn_center_xy[0]),
                    float(args.object_spawn_center_xy[0]),
                ],
                [
                    float(args.object_spawn_center_xy[1]),
                    float(args.object_spawn_center_xy[1]),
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
            "semantic_contact_map": {
                "finger_names": list(MANO_FINGER_NAMES),
                "finger_segments": list(args.finger_segments),
                "sigma_m": float(args.contact_sigma_m),
                "d_max_m": float(args.contact_d_max_m),
                "binary_threshold_m": float(args.contact_binary_threshold_m),
                "active_points": int(np.count_nonzero(semantic_contacts["binary"])),
                "counts_by_label": np.bincount(
                    semantic_contacts["labels"], minlength=6
                ).astype(int).tolist(),
                "channel_score_stats": {
                    finger: _score_stats(semantic_contacts["score_channels"][:, index])
                    for index, finger in enumerate(MANO_FINGER_NAMES)
                },
            },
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
                "robot_trans": refined.robot_trans.astype(float).tolist(),
                "robot_global_orient": refined.robot_global_orient.astype(float).tolist(),
                "robot_joints": refined.robot_joints.astype(float).tolist(),
                "history": refined.history,
                "metadata": refined.metadata,
            },
            "execution": _execution_summary(execution),
            "execution_config": {
                "max_episode_steps": max_episode_steps,
                "mode": "free_hand_spawn_close_contract_settle_lift",
                "lift_height_m": float(args.lift_height_m),
                "preshape_fraction": float(args.preshape_fraction),
                "close_steps": int(args.close_steps),
                "settle_steps": int(args.settle_steps),
                "contract_fraction": float(args.contract_fraction),
                "contract_steps": int(args.contract_steps),
                "lift_steps": int(args.lift_steps),
            },
        }
        save_rgbd_images(frame, output_dir, summary)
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
                "execution failed; observations and debug outputs were saved",
                file=sys.stderr,
            )
            raise execution_error.with_traceback(execution_traceback)
    finally:
        env.close()


def _export_debug(
    *,
    output_dir: Path,
    pointcloud,
    robot_spec,
    generated,
    refined,
    semantic_contacts: dict[str, np.ndarray],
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
    write_colored_point_cloud_ply(
        output_dir / "semantic_contact_labels_world.ply",
        generated.object_points,
        FINGER_COLORS[semantic_contacts["labels"]],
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


def _remove_obsolete_debug_outputs(output_dir: Path) -> None:
    obsolete = [
        output_dir / "semantic_contacts.npz",
        *(
            output_dir / f"semantic_contact_{finger}_world.ply"
            for finger in MANO_FINGER_NAMES
        ),
        *(
            output_dir / f"planning_{camera}.mp4"
            for camera in (
                "base_camera",
                "side_camera",
                "recording_camera",
                "right_wrist_camera",
            )
        ),
    ]
    for path in obsolete:
        path.unlink(missing_ok=True)


def _geometric_semantic_contacts(
    *,
    object_points: np.ndarray,
    mano_vertices: np.ndarray,
    finger_indices: dict[str, np.ndarray],
    sigma_m: float,
    d_max_m: float,
    binary_threshold_m: float,
) -> dict[str, np.ndarray]:
    points = np.asarray(object_points, dtype=np.float32)
    vertices = np.asarray(mano_vertices, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("object_points must have shape (N, 3) with N > 0")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("mano_vertices must have shape (V, 3)")

    distance_channels = np.empty(
        (points.shape[0], len(MANO_FINGER_NAMES)), dtype=np.float32
    )
    for channel, finger in enumerate(MANO_FINGER_NAMES):
        indices = np.asarray(finger_indices[finger], dtype=np.int64).reshape(-1)
        if indices.size == 0:
            raise ValueError(f"MANO finger region is empty: {finger}")
        distance_channels[:, channel] = cKDTree(vertices[indices]).query(
            points, workers=1
        )[0]

    score_channels = np.where(
        distance_channels <= d_max_m,
        np.exp(-np.square(distance_channels / sigma_m)),
        0.0,
    ).astype(np.float32)
    nearest_channels = distance_channels.argmin(axis=1)
    rows = np.arange(points.shape[0])
    nearest_distances = distance_channels[rows, nearest_channels]
    binary = nearest_distances <= binary_threshold_m
    labels = np.where(binary, nearest_channels + 1, 0).astype(np.int64)
    scores = score_channels[rows, nearest_channels].astype(np.float32)
    return {
        "score_channels": score_channels,
        "scores": scores,
        "binary": binary.astype(np.float32),
        "labels": labels,
    }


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


def _set_object_planar_pose(
    env,
    *,
    xy: tuple[float, float],
    yaw_deg: float,
) -> None:
    """Fix object x, y, and yaw while preserving RoboDex's tabletop z."""
    from mani_skill.utils.structs.pose import Pose

    base_env = env.unwrapped
    position = base_env.obj.pose.p.clone()
    position[:, 0] = float(xy[0])
    position[:, 1] = float(xy[1])

    yaw = np.deg2rad(yaw_deg)
    orientation = base_env.obj.pose.q.clone()
    orientation[:, 0] = np.cos(yaw / 2.0)
    orientation[:, 1] = 0.0
    orientation[:, 2] = 0.0
    orientation[:, 3] = np.sin(yaw / 2.0)
    base_env.obj.set_pose(Pose.create_from_pq(p=position, q=orientation))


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


def _execute_refined_free_hand_grasp(
    env,
    *,
    refined_hand_trans_world: np.ndarray,
    refined_hand_global_orient_world: np.ndarray,
    refined_hand_joints: np.ndarray,
    refined_hand_joint_names: list[str],
    camera_names: list[str],
    config: FreeHandExecutionConfig,
    contract_fraction: float,
    contract_steps: int,
):
    controller = SequentialFreeHandExecutor(
        env,
        initial_hand_trans_world=refined_hand_trans_world,
        initial_hand_global_orient_world=refined_hand_global_orient_world,
        initial_hand_joints=refined_hand_joints,
        initial_hand_joint_names=refined_hand_joint_names,
        camera_names=camera_names,
        config=config,
    )
    joint_limits = free_hand_joint_limits(env, refined_hand_joint_names)
    target_joints = np.clip(
        np.asarray(refined_hand_joints, dtype=np.float32),
        joint_limits[:, 0],
        joint_limits[:, 1],
    )
    contracted_joints = target_joints + np.float32(contract_fraction) * (
        joint_limits[:, 1] - target_joints
    )
    controller.step_target(
        root_translation=refined_hand_trans_world,
        root_orientation=refined_hand_global_orient_world,
        joints=contracted_joints,
        control_steps=contract_steps,
        phase="contract_hand",
    )
    return controller.finish_with_fixed_lift()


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
        "controller": "free_hand_pd_joint_pos_with_kinematic_root_lift",
        "phase_records": execution.phase_records,
        "target_hand_qpos": execution.target_hand_qpos.astype(float).tolist(),
        "target_hand_root_world": execution.target_hand_root_world,
        "final_hand_root_world": execution.final_hand_root_world,
        "initial_object_height": float(execution.initial_object_height),
        "final_object_height": float(execution.final_object_height),
        "max_object_height": float(execution.max_object_height),
        "lift_delta": float(
            execution.final_object_height - execution.initial_object_height
        ),
        "max_lift_delta": float(
            execution.max_object_height - execution.initial_object_height
        ),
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
        "max_finger_contact_impulse": float(execution.max_finger_contact_impulse),
        "max_palm_contact_impulse": float(execution.max_palm_contact_impulse),
        "sustained_contact_fraction": float(execution.sustained_contact_fraction),
        "mean_contact_enclosure": float(execution.mean_contact_enclosure),
        "max_contact_penetration_depth_m": float(
            execution.max_contact_penetration_depth_m
        ),
        "object_followed_hand": bool(execution.object_followed_hand),
        "execution_status": execution.execution_status,
        "failure_reason": execution.failure_reason,
        "finger_contact_links": execution.finger_contact_links,
        "is_grasping_after_close": bool(execution.is_grasping_after_close),
        "is_grasping_after_lift": bool(execution.is_grasping_after_lift),
    }


def _video_cameras(requested: list[str], policy_camera: str) -> list[str]:
    names = list(requested)
    if policy_camera not in names:
        names.append(policy_camera)
    return names


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)




if __name__ == "__main__":
    main()
