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
from anygrasp_sapien.generator.hand_registry import get_hand_adapter, supported_hand_types
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import build_generator_pointcloud
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd, to_numpy
from anygrasp_sapien.refinement.contact_refiner import ContactRefinementConfig, ContactRefiner
from anygrasp_sapien.simulation.robodex_env import (
    add_robodex_to_path,
    anygrasp_vertical_arm_qpos,
    make_grasping_env,
)
from grasp_generator.datasets.ply import write_colored_point_cloud_ply, write_point_cloud_ply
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
    parser.add_argument("--policy-camera", default="")
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        default=["base_camera", "side_camera", "wrist_camera"],
    )
    parser.add_argument(
        "--arm-init",
        choices=("anygrasp_vertical", "robot_rest"),
        default="anygrasp_vertical",
    )
    parser.add_argument("--arm-init-qpos", type=float, nargs=7, default=None)
    parser.add_argument("--video-static-frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--override-wrist-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Override the RoboDex dex-hand wrist_camera pose from this wrapper.",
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
        default=(-0.55, -0.55, 0.42),
    )
    parser.add_argument(
        "--head-camera-target",
        type=float,
        nargs=3,
        default=(-0.05, 0.00, 0.08),
    )
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--backbone-weights", choices=("ema", "model"), default="ema")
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
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=50)
    parser.add_argument("--refine-steps", type=int, default=50)
    parser.add_argument(
        "--runtime-gripper-offset-m",
        type=float,
        default=0.09,
        help=(
            "Offset from current robot wrist/palm frame origin to the generator "
            "gripper-frame origin, matching the packed-v4 sampled gripper contract."
        ),
    )
    parser.add_argument(
        "--runtime-gripper-frame-mode",
        choices=("object_camera", "wrist"),
        default="object_camera",
        help=(
            "How to construct the generator gripper frame. object_camera anchors "
            "near the observed object and points +x at the object; wrist offsets "
            "from the current robot wrist/palm frame."
        ),
    )
    parser.add_argument(
        "--runtime-gripper-approach-axis",
        choices=("+x", "-x", "+y", "-y", "+z", "-z"),
        default="+x",
        help="Current wrist/palm local axis used as the generator gripper +x approach.",
    )
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--min-depth-m", type=float, default=0.01)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--workspace-radius-m", type=float, default=0.35)
    parser.add_argument(
        "--object-crop-half-extents-m",
        type=float,
        nargs=3,
        default=(0.16, 0.16, 0.22),
    )
    parser.add_argument("--table-height-world-m", type=float, default=0.0)
    parser.add_argument("--table-clearance-m", type=float, default=0.003)
    parser.add_argument("--robot-point-exclusion-radius-m", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir",
        default="outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.execute:
        raise NotImplementedError(
            "--execute is intentionally disabled until dex-hand action layout is validated."
        )
    hand_adapter = get_hand_adapter(args.hand_type)
    robot_uid = args.robot_uid or hand_adapter.robodex_robot_uid
    policy_camera = args.policy_camera or hand_adapter.default_policy_camera
    robodex_root = add_robodex_to_path(args.robodex_root)
    arm_init_qpos = _resolve_arm_init_qpos(args)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=robot_uid,
        head_camera_eye=tuple(args.head_camera_eye),
        head_camera_target=tuple(args.head_camera_target),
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
        control_mode="pd_joint_pos",
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, policy_camera))
        video_cameras = _video_cameras(args.video_cameras, policy_camera)
        video_frames = _static_video_frames(
            obs=obs,
            camera_names=video_cameras,
            frame_count=args.video_static_frames,
        )
        object_center_world = to_numpy(env.unwrapped.obj.pose.p)[0].astype(np.float32)
        object_center_cam = _world_point_to_camera_cv(frame.extrinsic_cv, object_center_world)
        wrist_t_policy_camera = _wrist_from_camera_transform(env, frame)
        world_t_policy_camera = _invert_rigid_transform(
            _as_homogeneous_extrinsic(frame.extrinsic_cv)
        )
        if args.runtime_gripper_frame_mode == "object_camera":
            runtime_gripper_frame = _runtime_gripper_frame_from_object_camera(
                object_center_world=object_center_world,
                world_t_policy_camera=world_t_policy_camera,
                offset_m=args.runtime_gripper_offset_m,
            )
        else:
            runtime_gripper_frame = _runtime_gripper_frame_from_wrist(
                env,
                offset_m=args.runtime_gripper_offset_m,
                approach_axis=args.runtime_gripper_approach_axis,
            )
        gripper_t_policy_camera = (
            runtime_gripper_frame["gripper_T_world"] @ world_t_policy_camera
        ).astype(np.float32)
        robot_exclusion_centers = _robot_exclusion_centers_world(env)
        runtime = GeneratorRuntime(
            config=GeneratorRuntimeConfig(
                contact_checkpoint=args.contact_checkpoint,
                backbone_weights=args.backbone_weights,
                posterior_conditioning=args.posterior_conditioning,
                mano_root=args.mano_root,
                hand_assets_root=args.hand_assets_root,
                diffusion_steps=args.diffusion_steps,
                retarget_landmark_fit_steps=args.retarget_landmark_fit_steps,
                device=args.device,
                seed=args.seed,
            ),
            hand_adapter=hand_adapter,
        )
        pointcloud = build_generator_pointcloud(
            frame,
            normalizer=runtime.normalizer,
            num_points=args.num_points,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
            center=object_center_cam,
            radius_m=args.workspace_radius_m,
            world_from_source=world_t_policy_camera,
            object_center_world=object_center_world,
            object_crop_half_extents_m=tuple(args.object_crop_half_extents_m),
            table_height_world_m=args.table_height_world_m,
            table_clearance_m=args.table_clearance_m,
            exclude_centers_world=robot_exclusion_centers,
            exclude_radius_m=args.robot_point_exclusion_radius_m,
            target_from_source=gripper_t_policy_camera,
            seed=args.seed,
        )
        pointcloud_stats = _pointcloud_stats(pointcloud.raw_points)
        normalized_pointcloud_stats = _pointcloud_stats(pointcloud.normalized_points)
        generated = runtime.run(pointcloud.normalized_points)
        if generated.contact_scores is None:
            raise RuntimeError("contact checkpoint did not produce contact scores")
        robot_spec = hand_adapter.create_spec(args.hand_assets_root)
        refiner = ContactRefiner(
            robot_spec=robot_spec,
            config=ContactRefinementConfig(
                steps=args.refine_steps,
                device=args.device,
            ),
        )
        refined = refiner.refine(
            object_points=pointcloud.raw_points,
            contact_scores=generated.contact_scores,
            seed_trans=generated.robot_trans,
            seed_global_orient=generated.robot_global_orient,
            seed_joints=generated.robot_joints,
        )
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        _export_debug(
            output_dir=output_dir,
            frame=frame,
            pointcloud=pointcloud,
            contact_scores=generated.contact_scores,
            robot_spec=robot_spec,
            generated=generated,
            refined=refined,
        )
        summary = {
            "status": "planned_not_executed",
            "execute": False,
            "env_id": args.env_id,
            "robot_uid": robot_uid,
            "hand_type": args.hand_type,
            "policy_camera": policy_camera,
            "video_cameras": video_cameras,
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
            "seed": int(args.seed),
            "robodex_root": str(robodex_root),
            "object_center_world": object_center_world.astype(float).tolist(),
            "object_center_policy_camera": object_center_cam.astype(float).tolist(),
            "generator_frame": "runtime_gripper_frame",
            "pointcloud_source_frame": f"{policy_camera}_cv_frame",
            "wrist_T_policy_camera": wrist_t_policy_camera.astype(float).tolist(),
            "runtime_gripper_T_policy_camera": gripper_t_policy_camera.astype(float).tolist(),
            "world_T_runtime_gripper": runtime_gripper_frame[
                "world_T_gripper"
            ].astype(float).tolist(),
            "runtime_gripper_T_world": runtime_gripper_frame[
                "gripper_T_world"
            ].astype(float).tolist(),
            "wrist_T_runtime_gripper": runtime_gripper_frame.get(
                "wrist_T_gripper",
                np.eye(4, dtype=np.float32),
            ).astype(float).tolist(),
            "runtime_gripper_frame_mode": args.runtime_gripper_frame_mode,
            "runtime_gripper_approach_axis": args.runtime_gripper_approach_axis,
            "runtime_gripper_offset_m": float(args.runtime_gripper_offset_m),
            "world_T_policy_camera": world_t_policy_camera.astype(float).tolist(),
            "object_crop_half_extents_m": list(args.object_crop_half_extents_m),
            "table_height_world_m": float(args.table_height_world_m),
            "table_clearance_m": float(args.table_clearance_m),
            "robot_point_exclusion_radius_m": float(args.robot_point_exclusion_radius_m),
            "robot_exclusion_center_count": int(robot_exclusion_centers.shape[0]),
            "point_count": int(pointcloud.raw_points.shape[0]),
            "pointcloud_raw_stats": pointcloud_stats,
            "pointcloud_normalized_stats": normalized_pointcloud_stats,
            "runtime": generated.metadata,
            "mano": {
                "wrist_translation": generated.wrist_translation.astype(float).tolist(),
                "mano_orient": generated.mano_orient.astype(float).tolist(),
                "hand_pose": generated.mano_hand_pose.astype(float).tolist(),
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
            "execution_note": (
                "Dex-hand control is not executed by default; validate action layout "
                "before enabling --execute."
            ),
        }
        save_rgbd_images(frame, output_dir, summary)
        for camera_name, frames in video_frames.items():
            save_mp4(
                np.stack(frames, axis=0),
                output_dir / f"planning_{camera_name}.mp4",
                fps=args.fps,
            )
        write_json(output_dir / "summary.json", summary)
        print(f"saved {output_dir}")
    finally:
        env.close()


def _export_debug(
    *,
    output_dir: Path,
    frame,
    pointcloud,
    contact_scores: np.ndarray,
    robot_spec,
    generated,
    refined,
) -> None:
    del frame
    write_point_cloud_ply(
        output_dir / "generator_points_world.ply",
        pointcloud.world_points,
        (180, 180, 180),
    )
    write_colored_point_cloud_ply(
        output_dir / "contact_scores_world.ply",
        pointcloud.world_points,
        _heatmap_colors(contact_scores),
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
    from grasp_generator.datasets.ply import write_colored_mesh_ply

    write_colored_mesh_ply(
        output_dir / "robot_seed_wrist.ply",
        seed_vertices,
        seed_faces,
        _solid_colors(seed_vertices.shape[0], (255, 130, 80)),
    )
    write_colored_mesh_ply(
        output_dir / "robot_refined_wrist.ply",
        refined_vertices,
        refined_faces,
        _solid_colors(refined_vertices.shape[0], (80, 170, 255)),
    )


def _world_point_to_camera_cv(extrinsic_cv: np.ndarray, point_world: np.ndarray) -> np.ndarray:
    extrinsic_cv = np.asarray(extrinsic_cv, dtype=np.float32).reshape(3, 4)
    point_world = np.asarray(point_world, dtype=np.float32).reshape(3)
    return (extrinsic_cv[:3, :3] @ point_world + extrinsic_cv[:3, 3]).astype(np.float32)


def _wrist_from_camera_transform(env, frame) -> np.ndarray:
    camera_t_world = _invert_rigid_transform(_as_homogeneous_extrinsic(frame.extrinsic_cv))
    world_t_wrist = _invert_rigid_transform(
        to_numpy(env.unwrapped.agent.tcp.pose.to_transformation_matrix())[0]
    )
    return (world_t_wrist @ camera_t_world).astype(np.float32)


def _runtime_gripper_frame_from_wrist(
    env,
    *,
    offset_m: float,
    approach_axis: str,
) -> dict[str, np.ndarray]:
    if not np.isfinite(offset_m) or offset_m < 0.0:
        raise ValueError("--runtime-gripper-offset-m must be finite and non-negative")
    world_t_wrist = to_numpy(env.unwrapped.agent.tcp.pose.to_transformation_matrix())[0]
    world_t_wrist = np.asarray(world_t_wrist, dtype=np.float32).reshape(4, 4)
    wrist_r_gripper = _wrist_r_gripper_from_axis(approach_axis)
    wrist_t_gripper = np.eye(4, dtype=np.float32)
    wrist_t_gripper[:3, :3] = wrist_r_gripper
    wrist_t_gripper[:3, 3] = wrist_r_gripper[:, 0] * np.float32(offset_m)
    world_t_gripper = (world_t_wrist @ wrist_t_gripper).astype(np.float32)
    gripper_t_world = _invert_rigid_transform(world_t_gripper)
    return {
        "world_T_wrist": world_t_wrist.astype(np.float32),
        "wrist_T_gripper": wrist_t_gripper.astype(np.float32),
        "world_T_gripper": world_t_gripper,
        "gripper_T_world": gripper_t_world,
    }


def _runtime_gripper_frame_from_object_camera(
    *,
    object_center_world: np.ndarray,
    world_t_policy_camera: np.ndarray,
    offset_m: float,
) -> dict[str, np.ndarray]:
    if not np.isfinite(offset_m) or offset_m < 0.0:
        raise ValueError("--runtime-gripper-offset-m must be finite and non-negative")
    object_center = np.asarray(object_center_world, dtype=np.float32).reshape(3)
    world_t_policy_camera = np.asarray(world_t_policy_camera, dtype=np.float32).reshape(4, 4)
    camera_origin = world_t_policy_camera[:3, 3].astype(np.float32)
    camera_to_object = object_center - camera_origin
    approach_world = _normalize(camera_to_object)
    gripper_origin = object_center - approach_world * np.float32(offset_m)

    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(up_hint, approach_world))) > 0.95:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    z_axis = _normalize(np.cross(approach_world, up_hint))
    y_axis = _normalize(np.cross(z_axis, approach_world))

    world_t_gripper = np.eye(4, dtype=np.float32)
    world_t_gripper[:3, :3] = np.stack([approach_world, y_axis, z_axis], axis=1)
    world_t_gripper[:3, 3] = gripper_origin
    return {
        "world_T_gripper": world_t_gripper,
        "gripper_T_world": _invert_rigid_transform(world_t_gripper),
        "object_center_world": object_center,
        "policy_camera_origin_world": camera_origin,
    }


def _wrist_r_gripper_from_axis(axis: str) -> np.ndarray:
    approach = _axis_vector(axis)
    y_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(y_hint, approach))) > 0.95:
        y_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    z_axis = _normalize(np.cross(approach, y_hint))
    y_axis = _normalize(np.cross(z_axis, approach))
    return np.stack([approach, y_axis, z_axis], axis=1).astype(np.float32)


def _axis_vector(axis: str) -> np.ndarray:
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[-1]
    mapping = {
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    if name not in mapping:
        raise ValueError(f"unsupported axis: {axis}")
    return (sign * mapping[name]).astype(np.float32)


def _robot_exclusion_centers_world(env) -> np.ndarray:
    agent = env.unwrapped.agent
    links = []
    palm_link = getattr(agent, "palm_link", None)
    if palm_link is not None:
        links.append(palm_link)
    links.extend(list(getattr(agent, "tip_links", [])))
    centers = []
    for link in links:
        centers.append(to_numpy(link.pose.p)[0].astype(np.float32))
    if not centers:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(centers, axis=0).astype(np.float32)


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
