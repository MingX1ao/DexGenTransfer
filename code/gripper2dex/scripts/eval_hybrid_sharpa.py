"""Deploy a gripper PPO expert with an online-vision Sharpa IK handoff.

The PPO network remains the original 45->8 policy.  Its seven arm outputs are
applied to the Panda arm; the eighth output is used only as a close trigger.
At reset, two fixed RGB-D views are fused and filtered, then the grasp generator
and semantic-contact refiner produce the dex-hand target for that exact scene. No
offline grasp-pose summary is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import gymnasium as gym
import imageio.v2 as iio
import numpy as np
import sapien
import torch

import mani_skill.envs  # noqa: F401
import gripper2dex.task  # noqa: F401
from gripper2dex.algo.ppo import ActorCritic
from gripper2dex.task.grasping import DexPickSingleYCBEnv
from gripper2dex.utils.maniskill_patches import patch_maniskill_gpu_ik
from mani_skill.agents.controllers.utils.kinematics import Kinematics
from mani_skill.envs.utils.observations import parse_obs_mode_to_struct
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

from anygrasp_sapien.control.dexhand_execute import (
    _compose_action,
    _controller_contract,
    _invert_transform,
    _transform_pose,
)
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.refinement.semantic_contact_refiner import (
    SemanticContactRefinementConfig,
    SemanticContactRefiner,
)
from anygrasp_sapien.simulation.robodex_env import configure_ycb_object_support
from anygrasp_sapien.scripts.debug.execute_generator_grasp import (
    YCB_CLOCKWISE_90_IDS,
    _export_generator_debug,
    _export_refined_debug,
    _geometric_semantic_contacts,
)
from mani_skill.utils.structs import Pose
from mani_skill import ASSET_DIR
from scipy.spatial.transform import Rotation
from grasp_generator.datasets.ply import write_point_cloud_ply


def _args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    p.add_argument(
        "--obj-id",
        "--ids",
        dest="obj_id",
        type=int,
        default=3,
        help=(
            "Numeric YCB object ID to place in the scene (default: 3). "
            "--ids is an alias for compatibility with YCB test commands."
        ),
    )
    p.add_argument("--robot-uids", default="panda_sharpa_hand_right_angled")
    p.add_argument("--generator-checkpoint", type=Path, required=True)
    p.add_argument(
        "--segmentation-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional learned point-segmentation model. When omitted, select "
            "object points with world_z > --world-z-segmentation-min-m."
        ),
    )
    p.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    p.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    p.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    p.add_argument(
        "--hand-assets-root", type=Path,
        default=Path("data/HandsAndObejects/hands"),
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--diffusion-steps", type=int, default=100)
    p.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    p.add_argument("--semantic-refine-steps", type=int, default=40)
    p.add_argument("--num-points", type=int, default=8192)
    p.add_argument("--segmentation-threshold", type=float, default=0.5)
    p.add_argument("--segmentation-point-count", type=int, default=2048)
    p.add_argument("--world-z-segmentation-min-m", type=float, default=0.002)
    p.add_argument("--source-max-depth-m", type=float, default=1.0)
    p.add_argument("--video-fps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--steps",
        type=int,
        default=600,
        help="Number of gripper-policy steps; dex-hand steps are additional.",
    )
    p.add_argument(
        "--ppo-arm-action-scale",
        type=float,
        default=0.5,
        help=(
            "Scale applied to the PPO expert's seven arm-joint deltas. "
            "Values below 1 slow PPO-controlled arm motion (default: 0.5)."
        ),
    )
    p.add_argument(
        "--handoff-distance-m",
        type=float,
        default=0.12,
        help="Start Sharpa handoff when virtual TCP-to-object-AABB distance is at or below this value.",
    )
    p.add_argument("--close-debounce", type=int, default=3)
    p.add_argument("--ik-steps", type=int, default=50)
    p.add_argument("--close-steps", type=int, default=40)
    p.add_argument("--settle-steps", type=int, default=20)
    p.add_argument("--contract-steps", type=int, default=20)
    p.add_argument(
        "--contract-fraction",
        type=float,
        default=0.3,
        help=(
            "Fraction toward closed joint limits after the generator target. "
            "The online dex-hand target is moved this fraction farther toward the "
            "closed joint limits."
        ),
    )
    p.add_argument("--pregrasp-distance", type=float, default=0.12)
    p.add_argument(
        "--tcp-center-lower-m",
        type=float,
        default=0.04,
        help=(
            "Lower the virtual TCP center in world z by this distance. "
            "Equivalently, the physical dex hand is raised by this distance "
            "for both pregrasp and grasp IK."
        ),
    )
    p.add_argument("--output", default=None)
    p.add_argument("--no-cuda", action="store_true")
    return p.parse_args()


def _output_dir(args) -> Path:
    if args.output:
        return Path(args.output).expanduser().resolve().parent
    return Path("outputs/gripper2dex/eval_hybrid_sharpa").resolve()


def _ycb_bbox_height_m(obj_id: int) -> float:
    info_path = ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"
    info = json.loads(info_path.read_text())
    prefix = f"{int(obj_id):03d}"
    matches = [
        value
        for key, value in info.items()
        if key == prefix or key.startswith(f"{prefix}_") or key.startswith(f"{prefix}-")
    ]
    if not matches:
        raise ValueError(f"YCB object id {obj_id} is absent from {info_path}")
    bbox = matches[0]["bbox"]
    return float(bbox["max"][2] - bbox["min"][2])


def _configure_top_aligned_object_support(obj_id: int) -> dict:
    """Raise short YCB objects so their top matches tabletop YCB 003."""
    reference_height_m = _ycb_bbox_height_m(3)
    object_height_m = _ycb_bbox_height_m(obj_id)
    required_height_m = reference_height_m - object_height_m
    support_height_m = max(0.0, required_height_m)
    configure_ycb_object_support(
        DexPickSingleYCBEnv,
        height_m=support_height_m if support_height_m > 0.0 else None,
        center_xy=(0.0, 0.0),
        half_size_xy_m=(0.12, 0.12),
    )
    return {
        "reference_obj_id": 3,
        "reference_bbox_height_m": reference_height_m,
        "object_bbox_height_m": object_height_m,
        "required_support_height_m": required_height_m,
        "applied_support_height_m": support_height_m,
        "top_alignment_achieved": required_height_m >= 0.0,
    }


class _VideoWriters:
    def __init__(self, output_dir: Path, camera_names, fps: int):
        self.paths = {
            name: output_dir / f"rollout_{name}.mp4" for name in camera_names
        }
        self.writers = {
            name: iio.get_writer(
                path, fps=int(fps), codec="libx264", quality=8,
                macro_block_size=None,
            )
            for name, path in self.paths.items()
        }

    def append_frames(self, frames) -> None:
        for name, frame in frames.items():
            rgb = frame.rgb if hasattr(frame, "rgb") else frame
            if hasattr(rgb, "detach"):
                rgb = rgb.detach().cpu().numpy()
            rgb = np.asarray(rgb)
            if rgb.ndim == 4:
                rgb = rgb[0]
            if np.issubdtype(rgb.dtype, np.floating):
                rgb = rgb * 255.0 if float(rgb.max(initial=0.0)) <= 1.0 else rgb
            self.writers[name].append_data(np.clip(rgb, 0, 255).astype(np.uint8))

    def close(self) -> None:
        for writer in self.writers.values():
            writer.close()


def _capture_video_frames(raw_env, camera_names):
    sensor_data = raw_env._get_obs_sensor_data()
    return {name: sensor_data[name]["rgb"] for name in camera_names}


def _set_robot_visual_visibility(raw_env, visibility: float):
    """Set articulation render visibility without changing physics or poses."""
    changed = []
    for link in raw_env.agent.robot.get_links():
        for link_component in link._objs:
            render_body = link_component.entity.find_component_by_type(
                sapien.render.RenderBodyComponent
            )
            if render_body is None:
                continue
            previous = float(render_body.visibility)
            render_body.visibility = float(visibility)
            changed.append((render_body, previous))
    if not changed:
        raise RuntimeError("could not find robot render bodies for planning capture")
    return changed


def _restore_robot_visual_visibility(changed) -> None:
    for render_body, visibility in changed:
        render_body.visibility = visibility


def _set_actor_visual_visibility(actor, visibility: float):
    """Set an actor's render visibility without changing its physical pose."""
    changed = []
    for entity in actor._objs:
        render_body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if render_body is None:
            continue
        previous = float(render_body.visibility)
        render_body.visibility = float(visibility)
        changed.append((render_body, previous))
    return changed


def _capture_robot_free_planning_frames(raw_env, camera_names) -> dict:
    """Capture planning RGB-D without robot meshes or the visual goal marker."""
    changed_robot = _set_robot_visual_visibility(raw_env, 0.0)
    changed_goal = _set_actor_visual_visibility(raw_env.goal_site, 0.0)
    try:
        planning_obs = {
            "sensor_data": raw_env._get_obs_sensor_data(),
            "sensor_param": raw_env.get_sensor_params(),
        }
        # Rendering tensors can alias renderer-owned storage, so copy all arrays
        # before the robot is made visible again.
        return {
            name: copy_rgbd_frame(extract_base_camera_rgbd(planning_obs, name))
            for name in camera_names
        }
    finally:
        _restore_robot_visual_visibility(changed_goal)
        _restore_robot_visual_visibility(changed_robot)


def _point_stats(points: np.ndarray) -> dict:
    points = np.asarray(points, dtype=np.float32)
    return {
        "count": int(len(points)),
        "bbox_min_world": points.min(axis=0).astype(float).tolist(),
        "bbox_max_world": points.max(axis=0).astype(float).tolist(),
        "bbox_center_world": (
            0.5 * (points.min(axis=0) + points.max(axis=0))
        ).astype(float).tolist(),
    }


def _plan_online_grasp(obs, raw_env, args, output_dir: Path):
    """Observe once at reset and generate/refine the dex grasp in world frame."""
    camera_names = ("base_camera", "side_camera")
    recording_camera_names = (*camera_names, "overview_camera")
    completed_artifacts: list[str] = []
    stage = "capture_robot_free_rgbd"
    error_path = output_dir / "planning_error.json"
    error_path.unlink(missing_ok=True)
    try:
        # ``obs`` is the normal, robot-visible reset frame used as the first
        # video frame.  A second capture, at the exact same physical state, is
        # used for planning with only robot render meshes hidden.
        video_frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
            for name in recording_camera_names
        }
        frames = _capture_robot_free_planning_frames(raw_env, camera_names)
        for name, frame in frames.items():
            camera_dir = output_dir / f"planning_{name}"
            save_rgbd_images(frame, camera_dir, {"frame": "world", "camera": name})
            np.save(camera_dir / "depth_m.npy", frame.depth_m)
            completed_artifacts.extend(
                [
                    f"planning_{name}/rgb.png",
                    f"planning_{name}/depth_vis.png",
                    f"planning_{name}/depth_m.npy",
                    f"planning_{name}/camera_params.json",
                ]
            )

        stage = "build_depth_filtered_world_cloud"
        pointcloud = build_world_fused_generator_pointcloud(
            frames,
            num_points=args.num_points,
            source_min_depth_m=0.0,
            source_max_depth_m=args.source_max_depth_m,
            seed=args.seed,
        )
        write_point_cloud_ply(
            output_dir / "scene_points_world.ply",
            pointcloud.world_points,
            (180, 180, 180),
        )
        completed_artifacts.append("scene_points_world.ply")
        for name, points in pointcloud.filtered_points_by_source.items():
            filename = f"{name}_points_after_depth_filter_world.ply"
            write_point_cloud_ply(output_dir / filename, points, (180, 180, 180))
            completed_artifacts.append(filename)

        stage = "load_generator"
        adapter = get_hand_adapter("sharpa_wave_right")
        runtime = GeneratorRuntime(
            config=GeneratorRuntimeConfig(
                generator_checkpoint=args.generator_checkpoint,
                contact_checkpoint=None,
                segmentation_checkpoint=args.segmentation_checkpoint,
                generator_weights=args.generator_weights,
                posterior_conditioning=args.posterior_conditioning,
                segmentation_threshold=args.segmentation_threshold,
                segmentation_point_count=args.segmentation_point_count,
                world_z_segmentation_min_m=args.world_z_segmentation_min_m,
                mano_root=args.mano_root,
                hand_assets_root=args.hand_assets_root,
                diffusion_steps=args.diffusion_steps,
                retarget_landmark_fit_steps=args.retarget_landmark_fit_steps,
                device=args.device,
                seed=args.seed,
            ),
            hand_adapter=adapter,
        )

        generator_input_stats = None

        def save_network_input(scene_points, object_points, segmentation_scores):
            nonlocal generator_input_stats, stage
            stage = "generator_inference"
            write_point_cloud_ply(
                output_dir / "generator_input_object_points_world.ply",
                object_points,
                (80, 170, 255),
            )
            # Keep the legacy/debug-reference name too.  Both files contain the
            # exact resized world-frame cloud passed to the generator backbone.
            write_point_cloud_ply(
                output_dir / "segmented_object_points_world.ply",
                object_points,
                (80, 170, 255),
            )
            np.save(output_dir / "segmentation_scores.npy", segmentation_scores)
            generator_input_stats = _point_stats(object_points)
            write_json(
                output_dir / "generator_input_metadata.json",
                {
                    **generator_input_stats,
                    "frame": "robodex_world_z_up",
                    "segmentation_method": runtime.metadata["segmentation_method"],
                    "world_z_segmentation_min_m": float(
                        args.world_z_segmentation_min_m
                    ),
                    "scene_point_count": int(len(scene_points)),
                    "robot_visuals_hidden": True,
                },
            )
            completed_artifacts.extend(
                [
                    "generator_input_object_points_world.ply",
                    "segmented_object_points_world.ply",
                    "segmentation_scores.npy",
                    "generator_input_metadata.json",
                ]
            )

        generated = runtime.run(
            pointcloud.world_points,
            segmentation_callback=save_network_input,
        )
        assert generator_input_stats is not None

        stage = "semantic_contact_generation"
        semantic_contacts = _geometric_semantic_contacts(
            object_points=generated.object_points,
            mano_vertices=generated.mano_vertices,
            finger_indices=runtime.mano_model.finger_vertex_indices(
                ("proximal", "middle", "distal", "fingertip")
            ),
            sigma_m=0.01,
            d_max_m=0.03,
            binary_threshold_m=0.01,
        )
        robot_spec = adapter.create_spec(args.hand_assets_root)
        # Export MANO, retarget seed and semantic labels before refinement; a
        # refinement failure must not erase the evidence needed to debug it.
        _export_generator_debug(
            output_dir=output_dir,
            pointcloud=pointcloud,
            robot_spec=robot_spec,
            generated=generated,
            semantic_contacts=semantic_contacts,
        )
        completed_artifacts.extend(
            [
                "mano_prior_world.ply",
                "retargeted_hand_world.ply",
                "semantic_contact_labels_world.ply",
            ]
        )

        stage = "semantic_contact_refinement"
        refiner = SemanticContactRefiner(
            robot_spec=robot_spec,
            config=SemanticContactRefinementConfig(
                steps=args.semantic_refine_steps,
                device=args.device,
                record_history=False,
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
        _export_refined_debug(
            output_dir=output_dir,
            robot_spec=robot_spec,
            generated=generated,
            refined=refined,
        )
        completed_artifacts.append("refined_hand_world.ply")
    except Exception as error:
        write_json(
            error_path,
            {
                "stage": stage,
                "type": type(error).__name__,
                "message": str(error),
                "completed_artifacts": completed_artifacts,
            },
        )
        raise
    filtered_counts = {
        name: int(len(points))
        for name, points in pointcloud.filtered_points_by_source.items()
    }
    camera_positions = {}
    for name, frame in frames.items():
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3, :4] = frame.extrinsic_cv
        camera_positions[name] = _invert_transform(world_to_camera)[:3, 3].astype(
            float
        ).tolist()
    object_points = np.asarray(generated.object_points, dtype=np.float32)
    return (
        refined.robot_trans.astype(np.float32),
        refined.robot_global_orient.astype(np.float32),
        refined.robot_joints.astype(np.float32),
        list(generated.robot_joint_names),
        generated.object_bbox_center_world.astype(np.float32),
        {
            "cameras": list(camera_names),
            "recording_cameras": list(recording_camera_names),
            "resolution": [640, 480],
            "fov_deg": 40.0,
            "camera_positions_world": camera_positions,
            "source_depth_m": [0.0, float(args.source_max_depth_m)],
            "fused_point_count": int(len(pointcloud.world_points)),
            "filtered_points_by_camera": filtered_counts,
            "segmentation_method": generated.metadata["segmentation_method"],
            "world_z_segmentation_min_m": float(args.world_z_segmentation_min_m),
            "generator_input_object_point_count": int(len(generated.object_points)),
            "segmented_object_bbox_min_world": object_points.min(axis=0).astype(float).tolist(),
            "segmented_object_bbox_max_world": object_points.max(axis=0).astype(float).tolist(),
            "segmented_object_bbox_center_world": generated.object_bbox_center_world.astype(float).tolist(),
            "artifacts": {
                "generator_input_object_pointcloud_world": (
                    "generator_input_object_points_world.ply"
                ),
                "pre_segmentation_scene_pointcloud_world": "scene_points_world.ply",
                "mano_prediction_world": "mano_prior_world.ply",
                "refined_sharpa_hand_world": "refined_hand_world.ply",
            },
        },
        video_frames,
    )


def _map_hand_target(values, names, controller):
    canonical = {name.removeprefix("right_"): value for name, value in zip(names, values, strict=True)}
    target_names = [joint.name.removeprefix("right_") for joint in controller.joints]
    missing = [name for name in target_names if name not in canonical]
    if missing:
        raise ValueError(f"online grasp target is missing dex-hand joints: {missing}")
    target = np.asarray([canonical[name] for name in target_names], dtype=np.float32)
    return np.clip(target, controller.single_action_space.low, controller.single_action_space.high)


def _panda_finger_target(normalized_action: float) -> float:
    """Decode the PPO jaw action exactly like Panda's normalized controller.

    The checkpoint emits one normalized mimic-gripper command in ``[-1, 1]``;
    the stock Panda controller scales that to each finger's ``[-0.01, 0.04]``
    metre target.  Comparing the network output directly with a metric finger
    threshold was the reason the original hybrid handoff was never observed.
    """
    normalized = float(np.clip(normalized_action, -1.0, 1.0))
    return -0.01 + (normalized + 1.0) * 0.025


def _phase_budget(args) -> int:
    return (
        2 * max(int(args.ik_steps), 0)
        + 2 * max(int(args.close_steps), 0)
        + max(int(args.settle_steps), 0)
        + max(int(args.contract_steps), 0)
    )


def _validate_args(args) -> None:
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.close_debounce <= 0:
        raise ValueError("--close-debounce must be positive")
    if not args.generator_checkpoint.is_file():
        raise FileNotFoundError(
            f"--generator-checkpoint not found: {args.generator_checkpoint}"
        )
    if (
        args.segmentation_checkpoint is not None
        and not args.segmentation_checkpoint.is_file()
    ):
        raise FileNotFoundError(
            f"--segmentation-checkpoint not found: {args.segmentation_checkpoint}"
        )
    if args.num_points < 2:
        raise ValueError("--num-points must be at least two for the two cameras")
    if args.segmentation_point_count <= 0:
        raise ValueError("--segmentation-point-count must be positive")
    if args.source_max_depth_m <= 0.0:
        raise ValueError("--source-max-depth-m must be positive")
    if args.handoff_distance_m <= 0.0:
        raise ValueError("--handoff-distance-m must be positive")
    if not 0.0 < args.ppo_arm_action_scale <= 1.0:
        raise ValueError("--ppo-arm-action-scale must be in (0, 1]")
    if not 0.0 <= args.tcp_center_lower_m <= 0.15:
        raise ValueError("--tcp-center-lower-m must be between 0 and 0.15 m")
    for name in ("ik_steps", "close_steps", "settle_steps", "contract_steps"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.contract_fraction is not None and not 0.0 <= args.contract_fraction <= 1.0:
        raise ValueError("--contract-fraction must be between 0 and 1")


def _panda_gripper_tcp(root_pose, arm_qpos):
    """Compute the stock Panda TCP from the shared seven-arm-joint state.

    The PPO checkpoint was trained with ``panda_hand_tcp`` observations.
    The dex hand's palm is offset from that frame, so supplying it would change
    the reaching task presented to the frozen policy.
    """
    joint_origins = np.asarray(
        [
            [0.0, 0.0, 0.333], [0.0, 0.0, 0.0], [0.0, -0.316, 0.0],
            [0.0825, 0.0, 0.0], [-0.0825, 0.384, 0.0], [0.0, 0.0, 0.0],
            [0.088, 0.0, 0.0],
        ], dtype=np.float32,
    )
    joint_rpy = np.asarray(
        [
            [0.0, 0.0, 0.0], [-np.pi / 2, 0.0, 0.0], [np.pi / 2, 0.0, 0.0],
            [np.pi / 2, 0.0, 0.0], [-np.pi / 2, 0.0, 0.0], [np.pi / 2, 0.0, 0.0],
            [np.pi / 2, 0.0, 0.0],
        ], dtype=np.float32,
    )
    qpos = arm_qpos.detach().cpu().numpy()
    roots = root_pose.detach().cpu().numpy()
    matrices = np.empty((len(qpos), 4, 4), dtype=np.float32)
    for index, (root, joints) in enumerate(zip(roots, qpos, strict=True)):
        transform = root.astype(np.float32, copy=True)
        for origin, rpy, angle in zip(joint_origins, joint_rpy, joints, strict=True):
            origin_transform = np.eye(4, dtype=np.float32)
            origin_transform[:3, :3] = Rotation.from_euler("XYZ", rpy).as_matrix()
            origin_transform[:3, 3] = origin
            joint_rotation = np.eye(4, dtype=np.float32)
            joint_rotation[:3, :3] = Rotation.from_rotvec([0.0, 0.0, float(angle)]).as_matrix()
            transform = transform @ origin_transform @ joint_rotation
        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = [0.0, 0.0, 0.107]
        hand = np.eye(4, dtype=np.float32)
        hand[:3, :3] = Rotation.from_euler("Z", -np.pi / 4).as_matrix()
        tcp = np.eye(4, dtype=np.float32)
        tcp[:3, 3] = [0.0, 0.0, 0.1034]
        matrices[index] = transform @ wrist @ hand @ tcp
    positions = torch.as_tensor(matrices[:, :3, 3], device=arm_qpos.device, dtype=arm_qpos.dtype)
    quaternions_xyzw = Rotation.from_matrix(matrices[:, :3, :3]).as_quat()
    quaternions = torch.as_tensor(
        quaternions_xyzw[:, [3, 0, 1, 2]], device=arm_qpos.device, dtype=arm_qpos.dtype
    )
    return torch.cat([positions, quaternions], dim=-1)


def _policy_obs(
    state,
    virtual_gripper_qpos,
    virtual_tcp_pose,
    *,
    force_is_grasped: bool = False,
):
    agent = state["agent"]
    extra = state["extra"]
    qpos = agent["qpos"]
    qvel = agent["qvel"]
    # Preserve ManiSkill's original gripper flatten order: qpos, qvel, then
    # extra fields. Dex-hand joints are projected to the expert's two jaws.
    arm_qpos = qpos[..., :7]
    arm_qvel = qvel[..., :7]
    zeros = torch.zeros_like(virtual_gripper_qpos)
    is_grasped = extra["is_grasped"]
    if is_grasped.ndim == 1:
        is_grasped = is_grasped.unsqueeze(-1)
    if force_is_grasped:
        is_grasped = torch.ones_like(is_grasped)
    tcp_pos = virtual_tcp_pose[..., :3]
    return torch.cat(
        [arm_qpos, virtual_gripper_qpos, arm_qvel, zeros,
         virtual_tcp_pose, extra["goal_pos"], is_grasped,
         extra["goal_pos"] - tcp_pos, extra["obj_pose"], extra["obj_pose"][..., :3] - tcp_pos,
         extra["obj_to_goal_pos"]], dim=-1
    )


def _make_env(args):
    # Hand control consumes simulation steps, but should not consume the frozen
    # expert's 300-step task budget. Otherwise a normal late close request can
    # truncate the episode midway through close/contract or immediately after
    # control is returned to PPO.
    max_episode_steps = args.steps + _phase_budget(args)
    env = gym.make(
        args.env_id,
        obj_id=args.obj_id,
        robot_uids=args.robot_uids,
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        render_mode=None,
        render_backend="sapien_cuda",
        sim_backend="physx_cpu",
        max_episode_steps=max_episode_steps,
        online_grasp_planning=True,
        planning_camera_width=640,
        planning_camera_height=480,
        visible_goal_site=True,
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    return env


def _ik_target(raw_env, ik, world_pose, qpos):
    root = raw_env.agent.robot.pose.to_transformation_matrix()[0].cpu().numpy()
    target_root = _invert_transform(root) @ world_pose
    q = Rotation.from_matrix(target_root[:3, :3]).as_quat()
    q = torch.as_tensor(q[[3, 0, 1, 2]], dtype=torch.float32).unsqueeze(0)
    p = torch.as_tensor(target_root[:3, 3], dtype=torch.float32).unsqueeze(0)
    target = Pose.create_from_pq(p=p, q=q)
    # CPU Pinocchio IK can reject a reachable pose from one seed. Retry from
    # the current configuration and several deterministic Panda postures; each
    # call remains an exact full-pose solve (no ground-truth object shortcut).
    seeds = [qpos.clone()]
    arm_indices = raw_env.agent.controller.controllers["arm"].active_joint_indices
    nominal_arms = (
        [0.0, 0.0, 0.0, -2.0944, 0.0, 2.0944, 0.7854],
        [0.0, 0.35, 0.0, -1.75, 0.0, 2.10, 0.7854],
        [0.0, -0.35, 0.0, -2.35, 0.0, 2.35, 0.7854],
    )
    for arm in nominal_arms:
        seed = qpos.clone()
        seed[:, arm_indices] = torch.as_tensor(
            arm, device=seed.device, dtype=seed.dtype
        )
        seeds.append(seed)
    for seed in seeds:
        solution = ik.compute_ik(
            pose=target, q0=seed, is_delta_pose=False,
            solver_config={"type": "levenberg_marquardt", "alpha": 1.0},
        )
        if solution is not None and bool(torch.isfinite(solution).all()):
            return solution[0].detach().cpu().numpy().astype(np.float32)
    return None


def _solve_handoff_ik(raw_env, ik, target_palm, object_center, qpos, distance):
    """Find the longest reachable pregrasp and then solve the grasp pose."""
    direction = np.asarray(object_center, np.float32) - target_palm[:3, 3]
    direction /= max(float(np.linalg.norm(direction)), 1e-8)
    candidates = np.linspace(float(distance), 0.04, 5, dtype=np.float32)
    for candidate_distance in candidates:
        pregrasp = target_palm.copy()
        pregrasp[:3, 3] -= direction * candidate_distance
        pregrasp_ik = _ik_target(raw_env, ik, pregrasp, qpos)
        if pregrasp_ik is None:
            continue
        grasp_q0 = qpos.clone()
        arm_indices = raw_env.agent.controller.controllers["arm"].active_joint_indices
        grasp_q0[:, arm_indices] = torch.as_tensor(
            pregrasp_ik, device=grasp_q0.device, dtype=grasp_q0.dtype
        )
        grasp_ik = _ik_target(raw_env, ik, target_palm, grasp_q0)
        if grasp_ik is not None:
            return pregrasp_ik, grasp_ik, float(candidate_distance)
    raise RuntimeError(
        "Dex-hand Panda IK failed for the online grasp target at all pregrasp distances"
    )


def _current_arm(raw_env):
    return raw_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy().astype(np.float32)


def _point_to_aabb_distance(point: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> float:
    """Euclidean distance from a 3-D point to an axis-aligned bounding box."""
    point = np.asarray(point, dtype=np.float32).reshape(3)
    bbox_min = np.asarray(bbox_min, dtype=np.float32).reshape(3)
    bbox_max = np.asarray(bbox_max, dtype=np.float32).reshape(3)
    outside = np.maximum(np.maximum(bbox_min - point, 0.0), point - bbox_max)
    return float(np.linalg.norm(outside))


def _planned_hand_root_to_control_palm(raw_env) -> np.ndarray:
    """Return the fixed planned-root -> controller-EE transform from the URDF."""
    root_link_name = "right_hand_wrist"
    links = {link.name: link for link in raw_env.agent.robot.get_links()}
    planned_root = links[root_link_name].pose.to_transformation_matrix()[0]
    control_palm = links[raw_env.agent.ee_link_name].pose.to_transformation_matrix()[0]
    return (
        np.linalg.inv(planned_root.detach().cpu().numpy())
        @ control_palm.detach().cpu().numpy()
    ).astype(np.float32)


def _lock_hand_state(raw_env, hand_indices, target_hand) -> None:
    """Keep the dex hand passive to the gripper expert until handoff starts.

    Sending an absolute PD target is not a lock: arm motion and object contact
    can back-drive low-torque hand joints between control ticks. Besides
    making the fingers visibly move before the hand controller owns them, that
    also lets the replacement hand disturb the scene seen by the gripper
    expert.  Pin only the hand coordinates after each pre-handoff simulation
    step; arm and object state remain entirely physics-controlled.
    """
    robot = raw_env.agent.robot
    qpos = robot.get_qpos().clone()
    qvel = robot.get_qvel().clone()
    target = torch.as_tensor(target_hand, dtype=qpos.dtype, device=qpos.device)
    qpos[:, hand_indices] = target
    qvel[:, hand_indices] = 0
    robot.set_qpos(qpos)
    robot.set_qvel(qvel)
    if raw_env.scene.gpu_sim_enabled:
        raw_env.scene._gpu_apply_all()
        raw_env.scene.px.gpu_update_articulation_kinematics()
        raw_env.scene._gpu_fetch_all()


def _set_paired_ycb_scene(raw_env, *, obj_id: int, support_height_m: float) -> dict:
    """Apply the shared pose/support protocol used by paired YCB evaluation."""
    object_pose = raw_env.obj.pose
    position = object_pose.p.clone()
    position[..., :2] = 0.0
    position[..., 2] += float(support_height_m)
    yaw_deg = -90.0 if int(obj_id) in YCB_CLOCKWISE_90_IDS else 0.0
    yaw_rad = np.deg2rad(yaw_deg)
    orientation = torch.zeros_like(object_pose.q)
    orientation[..., 0] = np.cos(yaw_rad / 2.0)
    orientation[..., 3] = np.sin(yaw_rad / 2.0)
    raw_env.obj.set_pose(Pose.create_from_pq(p=position, q=orientation))
    # Preserve the environment's original goal-height distribution relative to
    # the object after raising it onto the support.
    goal_pose = raw_env.goal_site.pose
    goal_position = goal_pose.p.clone()
    goal_position[..., 2] += float(support_height_m)
    raw_env.goal_site.set_pose(
        Pose.create_from_pq(p=goal_position, q=goal_pose.q.clone())
    )
    return {
        "object_yaw_deg": yaw_deg,
        "object_pose_world": raw_env.obj.pose.raw_pose[0].detach().cpu().tolist(),
        "goal_pose_world": raw_env.goal_site.pose.raw_pose[0].detach().cpu().tolist(),
    }


def main():
    args = _args()
    _validate_args(args)
    output_dir = _output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    patch_maniskill_gpu_ik()
    object_support_info = _configure_top_aligned_object_support(args.obj_id)
    env = _make_env(args)
    raw_env = env.unwrapped
    obs, _ = env.reset(seed=args.seed)
    if not isinstance(obs, dict):
        raise RuntimeError("hybrid evaluation requires dictionary RGB-D observations")
    # The task normally randomizes object world x/y and world-z rotation. Fix
    # them before capturing any planning or video images. Short objects are
    # raised onto an invisible support so their top matches tabletop YCB 003.
    paired_scene = _set_paired_ycb_scene(
        raw_env,
        obj_id=args.obj_id,
        support_height_m=object_support_info["applied_support_height_m"],
    )
    obs = raw_env.get_obs()
    planning_start = time.perf_counter()
    print(
        json.dumps({"phase": "OBSERVE_AND_PLAN", "cameras": ["base_camera", "side_camera"]}),
        flush=True,
    )
    (
        trans,
        rotvec,
        hand_target,
        hand_names,
        planned_object_center,
        planning_info,
        planning_frames,
    ) = _plan_online_grasp(obs, raw_env, args, output_dir)
    planning_info["elapsed_seconds"] = time.perf_counter() - planning_start
    print(json.dumps({"phase": "PLAN_READY", **planning_info}), flush=True)
    # Cameras are used exactly once, before robot motion. Switch back to the
    # expert's state observation for rollout so object pose is present and no
    # RGB-D rendering is repeated on every control step.
    raw_env._obs_mode = "state_dict"
    raw_env.obs_mode_struct = parse_obs_mode_to_struct("state_dict")
    obs = raw_env.get_obs()
    camera_names = tuple(planning_info["recording_cameras"])
    video_writers = _VideoWriters(output_dir, camera_names, args.video_fps)
    video_writers.append_frames(planning_frames)
    expected_action_dim = 7 + len(raw_env.agent.hand_joint_names)
    if env.action_space.shape != (expected_action_dim,):
        raise RuntimeError(
            f"expected dex-hand action shape ({expected_action_dim},), "
            f"got {env.action_space.shape}"
        )

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy = ActorCritic(type("Spaces", (), {
        "single_observation_space": gym.spaces.Box(-np.inf, np.inf, (45,), dtype=np.float32),
        "single_action_space": gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32),
    })()).eval()
    policy.load_state_dict(ckpt, strict=True)

    contract = _controller_contract(raw_env.agent, raw_env.agent.controller)
    ik = Kinematics(
        raw_env.agent.urdf_path,
        raw_env.agent.ee_link_name,
        raw_env.agent.robot,
        contract.arm.active_joint_indices,
    )
    virtual = torch.tensor([[0.04, 0.04]], dtype=torch.float32)
    contract_fraction = float(args.contract_fraction)
    hand_target = _map_hand_target(hand_target, hand_names, contract.hand)
    phase = "GRIPPER_POLICY"
    close_count = 0
    phase_step = 0
    phase_arm_start = None
    hand_indices = contract.hand.active_joint_indices.detach().cpu().numpy()
    hand_root_t_control_palm = _planned_hand_root_to_control_palm(raw_env)
    initial_hand = (
        raw_env.agent.robot.get_qpos()[0, hand_indices]
        .detach().cpu().numpy().astype(np.float32)
    )
    current_hand = initial_hand.copy()
    contracted_hand = None
    handoff_done = False
    phases = [{"step": 0, "policy_step": 0, "phase": phase}]
    jaw_action_min = float("inf")
    jaw_action_max = float("-inf")
    jaw_target_min = float("inf")
    tcp_aabb_distance_min = float("inf")
    handoff_distance = None
    handoff_trigger_reason = None
    pre_handoff_hand_drift_max = 0.0
    pre_handoff_hand_lock_error_max = 0.0
    policy_steps = 0
    task_success_once = False
    max_total_steps = args.steps + _phase_budget(args)

    def enter(next_phase: str, step: int):
        nonlocal phase, phase_step
        phase = next_phase
        phase_step = 0
        event = {"step": step, "policy_step": policy_steps, "phase": next_phase}
        phases.append(event)
        print(json.dumps(event), flush=True)

    for step in range(max_total_steps):
        state = obs
        # This is sampled before phase transitions below.  Consequently the
        # trigger step is still locked, and the first dex-hand-owned step is the
        # following IK_PREGRASP iteration.
        lock_pre_handoff_hand = phase == "GRIPPER_POLICY" and not handoff_done
        if phase == "GRIPPER_POLICY":
            with torch.no_grad():
                virtual_tcp = _panda_gripper_tcp(
                    raw_env.agent.robot.pose.to_transformation_matrix(),
                    state["agent"]["qpos"][..., :7],
                )
                po = _policy_obs(
                    state,
                    virtual,
                    virtual_tcp,
                    force_is_grasped=handoff_done,
                )
                raw_action = policy.get_action(po, deterministic=True)[0].numpy()
            policy_steps += 1
            arm_target = (
                np.float32(args.ppo_arm_action_scale) * raw_action[:7]
                + state["agent"]["qpos"][0, :7].numpy()
            )
            arm_target = np.clip(
                arm_target,
                contract.arm.single_action_space.low,
                contract.arm.single_action_space.high,
            )
            jaw_action = float(raw_action[7])
            jaw_target = _panda_finger_target(jaw_action)
            jaw_action_min = min(jaw_action_min, jaw_action)
            jaw_action_max = max(jaw_action_max, jaw_action)
            jaw_target_min = min(jaw_target_min, jaw_target)
            bbox_min = np.asarray(planning_info["segmented_object_bbox_min_world"], dtype=np.float32)
            bbox_max = np.asarray(planning_info["segmented_object_bbox_max_world"], dtype=np.float32)
            tcp_aabb_distance = _point_to_aabb_distance(
                virtual_tcp[0, :3].detach().cpu().numpy(), bbox_min, bbox_max
            )
            tcp_aabb_distance_min = min(tcp_aabb_distance_min, tcp_aabb_distance)
            if not handoff_done and tcp_aabb_distance <= args.handoff_distance_m:
                close_count += 1
            else:
                close_count = 0
            action = _compose_action(contract, arm_target.astype(np.float32), current_hand)
            if close_count >= args.close_debounce:
                handoff_distance = tcp_aabb_distance
                handoff_trigger_reason = "tcp_to_object_aabb_distance"
                hand_root = _transform_pose(
                    np.eye(4, dtype=np.float32),
                    trans,
                    rotvec,
                )
                target_palm = (hand_root @ hand_root_t_control_palm).astype(np.float32)
                uncompensated_tcp_z = float(target_palm[2, 3])
                # Lowering the virtual TCP center means the physical hand must
                # sit higher for that virtual point to reach the planned pose.
                target_palm[2, 3] += np.float32(args.tcp_center_lower_m)
                planning_info["tcp_height_compensation"] = {
                    "tcp_center_lower_m": float(args.tcp_center_lower_m),
                    "uncompensated_control_tcp_z_world_m": uncompensated_tcp_z,
                    "compensated_control_tcp_z_world_m": float(target_palm[2, 3]),
                }
                phase_arm_start = _current_arm(raw_env)
                qpos = raw_env.agent.robot.get_qpos()
                pregrasp_ik, grasp_ik, used_pregrasp_distance = _solve_handoff_ik(
                    raw_env,
                    ik,
                    target_palm,
                    planned_object_center,
                    qpos,
                    args.pregrasp_distance,
                )
                planning_info["used_pregrasp_distance_m"] = used_pregrasp_distance
                enter("IK_PREGRASP", step)
        elif phase in {"IK_PREGRASP", "PRESHAPE", "IK_GRASP", "CLOSE", "SETTLE", "CONTRACT"}:
            if phase == "IK_PREGRASP":
                alpha = (phase_step + 1) / max(args.ik_steps, 1)
                arm = phase_arm_start + np.float32(alpha) * (pregrasp_ik - phase_arm_start)
                current_hand = initial_hand.copy()
                action = _compose_action(contract, arm, current_hand)
                phase_step += 1
                if phase_step >= args.ik_steps:
                    enter("PRESHAPE", step)
            elif phase == "PRESHAPE":
                alpha = (phase_step + 1) / max(args.close_steps, 1) * 0.5
                current_hand = initial_hand + alpha * (hand_target - initial_hand)
                action = _compose_action(contract, _current_arm(raw_env), current_hand)
                phase_step += 1
                if phase_step >= args.close_steps:
                    phase_arm_start = _current_arm(raw_env)
                    enter("IK_GRASP", step)
            elif phase == "IK_GRASP":
                alpha = (phase_step + 1) / max(args.ik_steps, 1)
                arm = phase_arm_start + np.float32(alpha) * (grasp_ik - phase_arm_start)
                action = _compose_action(contract, arm, current_hand)
                phase_step += 1
                if phase_step >= args.ik_steps:
                    enter("CLOSE", step)
            elif phase == "CLOSE":
                alpha = 0.5 + 0.5 * (phase_step + 1) / max(args.close_steps, 1)
                current_hand = initial_hand + alpha * (hand_target - initial_hand)
                action = _compose_action(contract, _current_arm(raw_env), current_hand)
                phase_step += 1
                if phase_step >= args.close_steps:
                    enter("SETTLE", step)
            elif phase == "SETTLE":
                current_hand = hand_target
                action = _compose_action(contract, _current_arm(raw_env), current_hand)
                phase_step += 1
                if phase_step >= args.settle_steps:
                    low = np.asarray(contract.hand.single_action_space.low, np.float32)
                    high = np.asarray(contract.hand.single_action_space.high, np.float32)
                    contracted_hand = np.clip(
                        hand_target + contract_fraction * (high - hand_target),
                        low,
                        high,
                    )
                    enter("CONTRACT", step)
            else:
                alpha = (phase_step + 1) / max(args.contract_steps, 1)
                current_hand = hand_target + alpha * (contracted_hand - hand_target)
                action = _compose_action(contract, _current_arm(raw_env), current_hand)
                phase_step += 1
                if phase_step >= args.contract_steps:
                    current_hand = contracted_hand
                    close_count = 0
                    handoff_done = True
                    virtual.fill_(0.0)
                    enter("GRIPPER_POLICY", step)
        else:
            raise RuntimeError(phase)
        obs, _, terminated, truncated, _ = env.step(action)
        task_success_once = task_success_once or bool(
            raw_env.evaluate()["success"][0].item()
        )
        if lock_pre_handoff_hand:
            hand_after_step = (
                raw_env.agent.robot.get_qpos()[0, hand_indices]
                .detach().cpu().numpy().astype(np.float32)
            )
            pre_handoff_hand_drift_max = max(
                pre_handoff_hand_drift_max,
                float(np.max(np.abs(hand_after_step - initial_hand))),
            )
            _lock_hand_state(raw_env, hand_indices, initial_hand)
            # env.step() built its observation before the post-step lock. Read
            # state again so qpos/qvel and derived fields such as is_grasped
            # all describe the corrected physical state seen by the PPO.
            obs = raw_env.get_obs()
            locked_hand = (
                raw_env.agent.robot.get_qpos()[0, hand_indices]
                .detach().cpu().numpy().astype(np.float32)
            )
            pre_handoff_hand_lock_error_max = max(
                pre_handoff_hand_lock_error_max,
                float(np.max(np.abs(locked_hand - initial_hand))),
            )
        video_writers.append_frames(_capture_video_frames(raw_env, camera_names))
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            break
        if policy_steps >= args.steps and phase == "GRIPPER_POLICY":
            break
    evaluation = raw_env.evaluate()
    result = {"method": "hybrid_sharpa",
              "checkpoint": args.checkpoint,
              "obj_id": int(args.obj_id),
              "seed": int(args.seed),
              "object_support": object_support_info,
              "paired_scene": paired_scene,
              "hand_type": "sharpa_wave_right",
              "robot_uids": args.robot_uids,
              "generator_checkpoint": str(args.generator_checkpoint),
              "segmentation_checkpoint": (
                  None
                  if args.segmentation_checkpoint is None
                  else str(args.segmentation_checkpoint)
              ),
              "planning": planning_info,
              "artifacts": {
                  "generator_input_object_pointcloud_world": str(
                      output_dir / "generator_input_object_points_world.ply"
                  ),
                  "pre_segmentation_scene_pointcloud_world": str(
                      output_dir / "scene_points_world.ply"
                  ),
                  "mano_prediction_world": str(output_dir / "mano_prior_world.ply"),
                  "refined_sharpa_hand_world": str(
                      output_dir / "refined_hand_world.ply"
                  ),
                  "videos": {
                      name: str(path) for name, path in video_writers.paths.items()
                  },
              },
              "steps": step + 1, "policy_steps": policy_steps,
              "policy_step_budget": int(args.steps),
              "ppo_arm_action_scale": float(args.ppo_arm_action_scale),
              "handoff_triggered": handoff_done or phase != "GRIPPER_POLICY",
              "handoff_completed": handoff_done,
              "policy_is_grasped_forced_after_contract": True,
              "final_phase": phase, "phase_events": phases,
              "jaw_action_range": [jaw_action_min, jaw_action_max],
              "minimum_decoded_finger_target_m": jaw_target_min,
              "handoff_distance_m": float(args.handoff_distance_m),
              "minimum_tcp_to_object_aabb_distance_m": tcp_aabb_distance_min,
              "handoff_trigger_distance_m": handoff_distance,
              "handoff_trigger_reason": handoff_trigger_reason,
              "pre_handoff_hand_lock": {
                  "target_qpos": initial_hand.astype(float).tolist(),
                  "maximum_pre_correction_drift_rad": pre_handoff_hand_drift_max,
                  "maximum_post_correction_error_rad": pre_handoff_hand_lock_error_max,
              },
              "contract_fraction": contract_fraction,
              "tcp_center_lower_m": float(args.tcp_center_lower_m),
              "is_grasped": bool(evaluation["is_grasped"][0].item()),
              "task_success": bool(task_success_once),
              "final_task_success": bool(evaluation["success"][0].item()),
              "object_to_goal_distance_m": float(
                  torch.linalg.norm(evaluation["obj_to_goal_pos"], dim=-1)[0].item()
              )}
    video_writers.close()
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()
