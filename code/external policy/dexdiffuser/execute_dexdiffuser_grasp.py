"""Execute DexDiffuser Allegro grasps in RoboDex/SAPIEN (Stage 2 adapter)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
DEBUG_ROOT = CODE_ROOT / "anygrasp_sapien" / "scripts" / "debug"
if str(DEBUG_ROOT) not in sys.path:
    sys.path.insert(0, str(DEBUG_ROOT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.debug.export import save_rgbd_images
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
    sample_or_interpolate_points,
)
from anygrasp_sapien.perception.rgbd import (
    copy_rgbd_frame,
    extract_base_camera_rgbd,
)
from grasp_generator.retargeting.robot_hand_model import RobotHandModel
from anygrasp_sapien.scripts.debug.execute_generator_grasp import (
    _execute_refined_free_hand_grasp,
    _raise_object_for_suspension,
    _set_object_planar_pose,
    _ycb_object_specialization,
)
from anygrasp_sapien.simulation.robodex_env import (
    add_robodex_to_path,
    make_grasping_env,
)
from anygrasp_sapien.debug.video import save_mp4
from dexdiffuser_adapter import allegro_grasp_to_robot, run_dexdiffuser


DEFAULT_DEXDIFFUSER_PYTHON = Path(
    "/data/home/wjh/miniforge3/envs/dexdiff/bin/python"
)
RECORDING_CAMERA_EYE = (0.0, -0.65, 1.10)
RECORDING_CAMERA_TARGET = (0.0, 0.0, 0.10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--hand-assets-root",
        type=Path,
        default=Path("data/HandsAndObejects/hands"),
    )
    parser.add_argument(
        "--ycb-root",
        type=Path,
        default=None,
        help="Optional legacy YCB root. By default use the ManiSkill asset selected by the environment.",
    )
    parser.add_argument(
        "--object-mesh-path",
        type=Path,
        default=None,
        help=(
            "Exact object mesh used to compute DexDiffuser's canonical scale. "
            "This is primarily used by the multi-dataset Stage-2 driver."
        ),
    )
    parser.add_argument(
        "--object-mesh-scale",
        type=float,
        default=1.0,
        help="Metric scale applied to --object-mesh-path (default: 1).",
    )
    parser.add_argument(
        "--object-pose-origin",
        choices=("canonical-center", "mesh-origin"),
        default="canonical-center",
        help=(
            "Meaning of the simulated actor pose. YCB actors use canonical-center; "
            "direct dataset meshes use mesh-origin."
        ),
    )
    parser.add_argument(
        "--dexdiffuser-python", type=Path, default=DEFAULT_DEXDIFFUSER_PYTHON
    )
    parser.add_argument(
        "--dexdiffuser-repo", type=Path, default=Path("data/githubRepo/DexDiffuser")
    )
    parser.add_argument("--dexdiffuser-checkpoint", type=Path, default=None)
    parser.add_argument("--dexdiffuser-steps", type=int, default=100)
    parser.add_argument(
        "--dexdiffuser-object-scale",
        type=float,
        default=0.10,
        choices=(0.06, 0.08, 0.10, 0.12, 0.15),
        help="Canonical DexGraspNet object scale used for policy conditioning.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--object-spawn-center-xy", type=float, nargs=2, default=(0.0, 0.0)
    )
    parser.add_argument("--object-yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--object-suspension-height-m",
        type=float,
        default=0.10,
        help="Height of the persistent object-only support used by Stage 2.",
    )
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
    if args.object_mesh_scale <= 0.0:
        raise ValueError("--object-mesh-scale must be positive")
    if args.object_suspension_height_m < 0.0:
        raise ValueError("--object-suspension-height-m must be non-negative")
    hand_adapter = get_hand_adapter("allegro_hand_right")
    hand_spec = hand_adapter.create_spec(args.hand_assets_root)
    hand_model = RobotHandModel(hand_spec)
    add_robodex_to_path(args.robodex_root)

    object_specialization = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=hand_adapter.robodex_free_hand_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_support_height_m=(
            args.object_suspension_height_m
            if object_specialization["use_suspended_support"]
            else None
        ),
        object_support_half_size_xy_m=object_specialization[
            "support_half_size_xy_m"
        ],
        enabled_scene_cameras=("base_camera", "side_camera", "recording_camera"),
        recording_camera_eye=RECORDING_CAMERA_EYE,
        recording_camera_target=RECORDING_CAMERA_TARGET,
        enable_agent_cameras=False,
        control_mode="pd_joint_pos",
        max_episode_steps=(
            args.close_steps
            + args.settle_steps
            + args.contract_steps
            + args.lift_steps
            + 10
        ),
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        pose, native_qpos, frames, input_stats = _infer_pose(
            args, env, hand_model.joint_names
        )
        execution = None
        if args.execute:
            execution = _execute_pose(
                args=args,
                env=env,
                pose=pose,
                joint_names=hand_model.joint_names,
            )
        _write_summary(
            output_dir=output_dir,
            args=args,
            pose=pose,
            native_qpos=native_qpos,
            execution=execution,
            input_stats=input_stats,
        )
        _write_media(
            output_dir=output_dir,
            frames=frames,
            execution=execution,
            fps=args.fps,
            summary={"source": "DexDiffuser", "obj_id": args.obj_id},
        )
    finally:
        env.close()


def _infer_pose(args: argparse.Namespace, env, joint_names):
    obs, _ = env.reset(seed=args.seed)
    object_specialization = _ycb_object_specialization(args.obj_id)
    _set_object_planar_pose(
        env,
        xy=tuple(args.object_spawn_center_xy),
        yaw_deg=args.object_yaw_deg + object_specialization["yaw_offset_deg"],
    )
    if object_specialization["use_suspended_support"]:
        _raise_object_for_suspension(
            env, height_m=args.object_suspension_height_m
        )

    obs = env.unwrapped.get_obs()
    # Cameras are retained for execution diagnostics and provide the partial
    # point-cloud viewpoints used by DexDiffuser.
    frames = {
        name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
        for name in ("base_camera", "side_camera", "recording_camera")
    }
    object_translation_world, object_rotation_world = _object_world_pose(env)
    # DexGraspNet normalizes every mesh to a bbox-centered unit sphere and
    # trains on one of five metric object scales. Reproduce that convention
    # for YCB geometry, then undo the scale on the predicted wrist translation.
    mesh_path = (
        args.object_mesh_path.expanduser().resolve()
        if args.object_mesh_path is not None
        else (
            _find_ycb_mesh(args.ycb_root, args.obj_id)
            if args.ycb_root
            else _find_maniskill_ycb_mesh(args.obj_id)
        )
    )
    if not mesh_path.is_file():
        raise FileNotFoundError(f"object mesh not found: {mesh_path}")
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    mesh_vertices_metric = (
        np.asarray(mesh.vertices, dtype=np.float32) * float(args.object_mesh_scale)
    )
    mesh_center_local = (
        (mesh_vertices_metric.min(0) + mesh_vertices_metric.max(0)) * 0.5
    ).astype(np.float32)
    # RoboDex loads YCB assets with ``override_com=True``; the actor pose is
    # therefore already the mesh/canonical center in the rendered world.
    object_translation_world = object_translation_world.astype(np.float32)
    if args.object_pose_origin == "mesh-origin":
        canonical_origin_world = (
            object_translation_world + object_rotation_world @ mesh_center_local
        ).astype(np.float32)
    else:
        canonical_origin_world = object_translation_world
    mesh_vertices_centered = mesh_vertices_metric - mesh_center_local
    canonical_radius = float(np.linalg.norm(mesh_vertices_centered, axis=1).max() * 1.03)
    policy_metric_scale = float(args.dexdiffuser_object_scale) / max(canonical_radius, 1e-8)
    # Match the stable generator path: fuse the two camera views at the
    # original 8192-point scene budget, then remove tabletop points by the
    # world-frame z threshold before reducing to the policy's 2048 points.
    cloud = build_world_fused_generator_pointcloud(
        {name: frames[name] for name in ("base_camera", "side_camera")},
        num_points=8192,
        source_min_depth_m=0.0,
        source_max_depth_m=1.0,
        seed=args.seed,
    )
    visible_object_points = cloud.world_points[
        cloud.world_points[:, 2] > 0.002
    ]
    if len(visible_object_points) < 8:
        raise RuntimeError(
            "camera point clouds contain too few mesh-consistent object points "
            f"({len(visible_object_points)}); check camera depth and mesh scale"
        )
    object_points_local_metric = (
        (visible_object_points - canonical_origin_world) @ object_rotation_world
    ).astype(np.float32)
    object_points_local, _, _ = sample_or_interpolate_points(
        object_points_local_metric * policy_metric_scale,
        np.zeros_like(object_points_local_metric),
        2048,
        seed=args.seed,
    )
    policy_points_world = (
        (object_points_local / policy_metric_scale) @ object_rotation_world.T
        + canonical_origin_world
    ).astype(np.float32)
    _save_policy_input(
        args.output_dir,
        object_points_local,
        policy_points_world,
    )
    input_stats = {
        "point_count": int(len(object_points_local)),
        "observed_object_point_count": int(len(visible_object_points)),
        "world_z_segmentation_min_m": 0.002,
        "local_min_m": object_points_local.min(0).astype(float).tolist(),
        "local_max_m": object_points_local.max(0).astype(float).tolist(),
        "object_origin_world_m": object_translation_world.astype(float).tolist(),
        "canonical_origin_world_m": canonical_origin_world.astype(float).tolist(),
        "object_mesh_path": mesh_path.as_posix(),
        "object_mesh_scale": float(args.object_mesh_scale),
        "object_pose_origin": args.object_pose_origin,
        "canonical_mesh_radius_m": canonical_radius,
        "policy_object_scale": float(args.dexdiffuser_object_scale),
        "policy_metric_scale": policy_metric_scale,
        "source": "camera_partial_world_z_filtered",
        "coordinate_frame": "dexdiffuser_canonical_scaled_m",
    }
    native_qpos = run_dexdiffuser(
        object_points_local,
        python=args.dexdiffuser_python,
        repo=args.dexdiffuser_repo,
        checkpoint=args.dexdiffuser_checkpoint,
        steps=args.dexdiffuser_steps,
        seed=args.seed,
    )[0]
    pose = allegro_grasp_to_robot(
        native_qpos,
        object_points_local,
        joint_names,
        object_translation_world=canonical_origin_world,
        object_rotation_world=object_rotation_world,
        local_translation_scale=policy_metric_scale,
    )
    return pose, native_qpos, frames, input_stats


def _save_policy_input(
    output_dir: Path,
    points_local: np.ndarray,
    points_world: np.ndarray,
) -> None:
    """Save the exact point clouds passed to DexDiffuser for inspection."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "policy_input_partial_points_local.npy", points_local)
    np.save(output_dir / "policy_input_partial_points_world.npy", points_world)
    trimesh.PointCloud(points_local).export(
        output_dir / "policy_input_partial_points_local.ply"
    )
    trimesh.PointCloud(points_world).export(
        output_dir / "policy_input_partial_points_world.ply"
    )


def _find_ycb_mesh(ycb_root: Path, obj_id: int) -> Path:
    """Resolve the local YCB asset corresponding to RoboDex's numeric id."""
    root = Path(ycb_root).expanduser().resolve()
    candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/nontextured.stl"))
    if not candidates:
        candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/textured.obj"))
    if not candidates:
        raise FileNotFoundError(
            f"YCB mesh for obj-id {obj_id} not found under {root}"
        )
    return candidates[0]


def _find_maniskill_ycb_mesh(obj_id: int) -> Path:
    """Resolve the exact ManiSkill YCB visual mesh used by RoboDex."""
    from mani_skill import ASSET_DIR
    from task.grasping import ycb_model_id_from_obj_id

    model_id = ycb_model_id_from_obj_id(int(obj_id))
    model_dir = Path(ASSET_DIR) / "assets" / "mani_skill2_ycb" / "models" / model_id
    candidates = [model_dir / "textured.obj", model_dir / "visual.obj"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"ManiSkill YCB visual mesh for obj-id {obj_id} ({model_id}) not found under {model_dir}"
    )


def _object_world_pose(env) -> tuple[np.ndarray, np.ndarray]:
    """Return object pose as world translation and object-to-world rotation."""
    pose = env.unwrapped.obj.pose
    translation = np.asarray(pose.p.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 3)[0]
    # ManiSkill/SAPIEN quaternions are [w, x, y, z]; scipy expects [x, y, z, w].
    quat_wxyz = np.asarray(pose.q.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 4)[0]
    rotation = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix().astype(np.float32)
    return translation, rotation


def _execute_pose(*, args, env, pose, joint_names):
    return _execute_refined_free_hand_grasp(
        env,
        refined_hand_trans_world=pose["robot_trans"],
        refined_hand_global_orient_world=pose["robot_global_orient"],
        refined_hand_joints=pose["robot_joints"],
        refined_hand_joint_names=joint_names,
        camera_names=("base_camera", "side_camera", "recording_camera"),
        config=FreeHandExecutionConfig(
            lift_height_m=args.lift_height_m,
            generator_steps=args.close_steps,
            settle_steps=args.settle_steps,
            lift_steps=args.lift_steps,
        ),
        contract_fraction=args.contract_fraction,
        four_finger_contract_fraction=None,
        contract_steps=args.contract_steps,
    )


def _write_summary(*, output_dir, args, pose, native_qpos, execution, input_stats) -> None:
    summary = {
        "source": "DexDiffuser",
        "hand": "allegro_hand_right",
        "obj_id": args.obj_id,
        "execute": args.execute,
        "native_qpos": native_qpos.tolist(),
        "robot_trans": pose["robot_trans"].tolist(),
        "robot_global_orient": pose["robot_global_orient"].tolist(),
        "robot_joints": pose["robot_joints"].tolist(),
        "task_success": (
            None if execution is None else bool(execution.is_grasping_after_lift)
        ),
        "policy_input": input_stats,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _write_media(*, output_dir, frames, execution, fps, summary) -> None:
    """Persist initial RGB-D observations and execution videos."""
    for camera_name, frame in frames.items():
        save_rgbd_images(frame, output_dir / camera_name, summary)
    if execution is None:
        return
    for camera_name, camera_frames in execution.frames_by_camera.items():
        if camera_frames:
            save_mp4(
                np.asarray(camera_frames),
                output_dir / f"execution_{camera_name}.mp4",
                fps=fps,
            )


if __name__ == "__main__":
    main()
