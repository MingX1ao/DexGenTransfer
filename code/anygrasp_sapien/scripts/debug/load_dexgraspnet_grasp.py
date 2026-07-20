from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))
VENDORED_PK_ROOT = (
    Path(__file__).resolve().parents[4]
    / "data/githubRepo/DexGraspNet/thirdparty/pytorch_kinematics"
)
if str(VENDORED_PK_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDORED_PK_ROOT))

from anygrasp_sapien.debug.export import write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.control.dexhand_execute import (
    DexHandExecutionConfig,
    execute_refined_dexhand_grasp,
)
from anygrasp_sapien.perception.generator_points import (
    build_camera_pointcloud,
    transform_points,
)
from anygrasp_sapien.perception.rgbd import (
    copy_rgbd_frame,
    extract_base_camera_rgbd,
    to_numpy,
)
from anygrasp_sapien.simulation.robodex_env import (
    add_robodex_to_path,
    make_grasping_env,
)
from grasp_generator.datasets.dexgraspnet import (
    JOINT_NAMES,
    DexGraspNetRoots,
    load_grasp_entries,
    load_obj_mesh,
    mesh_path_for_object,
    parse_grasp_entry,
)
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_point_cloud_ply,
)
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.mano_data_generation.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_landmarks import (
    MANO_LANDMARK_NAMES,
    select_mano_landmarks,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load and execute one raw DexGraspNet grasp with RoboDex Panda+Shadow."
        )
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument(
        "--filter-root",
        type=Path,
        default=Path("outputs/grasp_generator/dexgraspnet_workspace_filter"),
    )
    parser.add_argument("--filter-row", type=int, default=0)
    parser.add_argument("--object-code", default=None)
    parser.add_argument("--grasp-index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/anygrasp_sapien/load_dexgraspnet_grasp"),
    )
    parser.add_argument("--robot-uid", default="panda_dual_shadow_hand_trapezoid_base")
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--shadow-to-mano-fit-steps", type=int, default=200)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--object-spawn-center-xy", type=float, nargs=2, default=(0.0, 0.0)
    )
    parser.add_argument(
        "--object-spawn-half-extent-xy",
        type=float,
        nargs=2,
        default=(0.1, 0.1),
        help="Uniform XY spawn jitter around --object-spawn-center-xy.",
    )
    parser.add_argument("--min-depth-m", type=float, default=0.01)
    parser.add_argument("--max-depth-m", type=float, default=1.5)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--pregrasp-distance-m", type=float, default=0.10)
    parser.add_argument("--lift-height-m", type=float, default=0.20)
    parser.add_argument("--move-steps", type=int, default=120)
    parser.add_argument("--preshape-steps", type=int, default=30)
    parser.add_argument("--approach-steps", type=int, default=80)
    parser.add_argument("--close-steps", type=int, default=50)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=100)
    parser.add_argument("--max-final-position-error-m", type=float, default=0.01)
    parser.add_argument("--max-final-rotation-error-deg", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = DexGraspNetRoots(args.dexgraspnet_root.expanduser().resolve())
    object_code, grasp_index, selection = _resolve_selection(args)
    entries = load_grasp_entries(roots.grasp_root / f"{object_code}.npy")
    if grasp_index < 0 or grasp_index >= len(entries):
        raise IndexError(
            f"grasp index {grasp_index} is outside [0, {len(entries) - 1}]"
        )
    target = parse_grasp_entry(object_code, grasp_index, entries[grasp_index])
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_deprecated_outputs(output_dir)

    add_robodex_to_path(args.robodex_root)
    env = make_grasping_env(
        "AnyGraspDexGraspNetPick-v1",
        -1,
        robot_uids=args.robot_uid,
        dexgraspnet_mesh_root=roots.mesh_root,
        dexgraspnet_mesh_scale=target.scale,
        dexgraspnet_object_code=object_code,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_spawn_half_extent_xy=tuple(args.object_spawn_half_extent_xy),
        head_camera_eye=(-0.5, -0.15, 0.6),
        head_camera_target=(-0.15, -0.15, 0.10),
        recording_camera_eye=(-1.35, 0.0, 1.05),
        recording_camera_target=(-0.10, 0.0, 0.15),
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        obs_mode="rgb+depth+segmentation",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        max_episode_steps=_max_episode_steps(args),
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
            for name in ("base_camera", "side_camera")
        }
        world_t_object = to_numpy(
            env.unwrapped.obj.pose.to_transformation_matrix()
        )[0].astype(np.float32)
        world_target = _world_target(target, world_t_object)
        initial_robot_state = _robot_state(env)
        (
            mano_result,
            mano_global_orient_world,
            mano_root_translation_world,
            mano_wrist_translation_world,
            mano_translation_correction_world,
            landmark_audit,
            mano_vertices_world,
            mano_faces,
        ) = _retarget_shadow_to_mano(
            args=args,
            roots=roots,
            target=target,
            world_t_object=world_t_object,
        )
        pointcloud_audit = _export_scene(
            output_dir=output_dir,
            roots=roots,
            target=target,
            world_t_object=world_t_object,
            world_target=world_target,
            mano_vertices_world=mano_vertices_world,
            mano_faces=mano_faces,
            obs=obs,
            env=env,
            frames=frames,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
        )
        shadow_joints, shadow_joint_names = _robodex_shadow_target(env, target)
        world_t_grasp_palm = world_target["world_T_wrist"]
        execution = execute_refined_dexhand_grasp(
            env,
            world_t_policy_camera=np.eye(4, dtype=np.float32),
            refined_hand_trans=world_t_grasp_palm[:3, 3],
            refined_hand_global_orient=Rotation.from_matrix(
                world_t_grasp_palm[:3, :3]
            ).as_rotvec().astype(np.float32),
            refined_hand_joints=shadow_joints,
            refined_hand_joint_names=shadow_joint_names,
            object_center_camera=world_t_object[:3, 3],
            camera_names=["recording_camera"],
            config=DexHandExecutionConfig(
                pregrasp_distance_m=args.pregrasp_distance_m,
                lift_height_m=args.lift_height_m,
                preshape_fraction=0.5,
                move_steps=args.move_steps,
                preshape_steps=args.preshape_steps,
                approach_steps=args.approach_steps,
                close_steps=args.close_steps,
                settle_steps=args.settle_steps,
                contract_fraction=0.0,
                contract_steps=1,
                lift_steps=args.lift_steps,
                palm_offset_from_hand_root_m=0.0,
                require_pose_convergence=True,
                max_final_position_error_m=args.max_final_position_error_m,
                max_final_rotation_error_rad=np.deg2rad(
                    args.max_final_rotation_error_deg
                ),
            ),
        )
        final_robot_state = _robot_state(env)
        summary = _summary(
            args=args,
            selection=selection,
            target=target,
            world_t_object=world_t_object,
            world_target=world_target,
            mano_result=mano_result,
            mano_global_orient_world=mano_global_orient_world,
            mano_root_translation_world=mano_root_translation_world,
            mano_wrist_translation_world=mano_wrist_translation_world,
            mano_translation_correction_world=mano_translation_correction_world,
            landmark_audit=landmark_audit,
            pointcloud_audit=pointcloud_audit,
            initial_robot_state=initial_robot_state,
            final_robot_state=final_robot_state,
            execution=execution,
        )
        recording_frames = execution.frames_by_camera["recording_camera"]
        if recording_frames:
            video = np.stack(recording_frames, axis=0)
            save_mp4(video, output_dir / "execution_recording_camera.mp4", fps=args.fps)
            Image.fromarray(video[-1]).save(
                output_dir / "recording_camera_final_grasp.png"
            )
        write_json(output_dir / "summary.json", summary)
        print(f"saved {output_dir}")
    finally:
        env.close()


def _resolve_selection(args: argparse.Namespace) -> tuple[str, int, dict]:
    direct = args.object_code is not None or args.grasp_index is not None
    if direct:
        if args.object_code is None or args.grasp_index is None:
            raise ValueError("--object-code and --grasp-index must be provided together")
        return str(args.object_code), int(args.grasp_index), {"mode": "direct"}
    root = args.filter_root.expanduser().resolve()
    object_codes = json.loads((root / "object_codes.json").read_text(encoding="utf-8"))[
        "object_codes"
    ]
    object_indices = np.load(root / "kept_object_indices.npy", mmap_mode="r")
    grasp_indices = np.load(root / "kept_grasp_indices.npy", mmap_mode="r")
    if object_indices.shape != grasp_indices.shape:
        raise ValueError("filter object/grasp arrays have different shapes")
    row = int(args.filter_row)
    if row < 0 or row >= len(object_indices):
        raise IndexError(f"filter row {row} is outside [0, {len(object_indices) - 1}]")
    object_index = int(object_indices[row])
    return (
        str(object_codes[object_index]),
        int(grasp_indices[row]),
        {"mode": "workspace_filter", "filter_root": root.as_posix(), "row": row},
    )


def _world_target(target, world_t_object: np.ndarray) -> dict[str, np.ndarray]:
    object_t_wrist = np.eye(4, dtype=np.float32)
    object_t_wrist[:3, :3] = target.wrist_rotation_matrix
    object_t_wrist[:3, 3] = target.wrist_translation
    world_t_wrist = (world_t_object @ object_t_wrist).astype(np.float32)
    return {"object_T_wrist": object_t_wrist, "world_T_wrist": world_t_wrist}


def _retarget_shadow_to_mano(*, args, roots, target, world_t_object):
    vertices, faces = load_obj_mesh(mesh_path_for_object(roots.mesh_root, target.object_code))
    object_points = np.asarray(vertices, dtype=np.float32) * np.float32(target.scale)
    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root,
            dexgraspnet_root=roots.repo_root,
            device=args.device,
            landmark_fit_steps=args.shadow_to_mano_fit_steps,
            skip_force_closure=True,
        )
    )
    result_object = retargeter.retarget_sample(
        {
            "partial_points_object": object_points,
            "wrist_translation": target.wrist_translation,
            "wrist_rotation_matrix": target.wrist_rotation_matrix,
            "hand_joint_positions": target.hand_joint_positions,
            "hand_pose": target.hand_pose,
        }
    )
    mano_model = ManoModel(ManoModelConfig(mano_root=args.mano_root, device="cpu"))
    source_mano_output = mano_model.forward(
        global_orient=result_object.mano_global_orient,
        hand_pose=result_object.mano_hand_pose,
        betas=result_object.mano_betas,
        transl=result_object.mano_root_translation,
    )
    desired_mano_wrist_world = transform_points(
        world_t_object,
        np.asarray(source_mano_output["joints"][0, 0], dtype=np.float32).reshape(1, 3),
    )[0]
    world_r_mano = world_t_object[:3, :3] @ Rotation.from_rotvec(
        result_object.mano_global_orient
    ).as_matrix()
    mano_global_orient_world = Rotation.from_matrix(world_r_mano).as_rotvec().astype(
        np.float32
    )
    mano_root_translation_world = transform_points(
        world_t_object, result_object.mano_root_translation.reshape(1, 3)
    )[0]
    mano_output = mano_model.forward(
        global_orient=mano_global_orient_world,
        hand_pose=result_object.mano_hand_pose,
        betas=result_object.mano_betas,
        transl=mano_root_translation_world,
    )
    mano_translation_correction_world = (
        desired_mano_wrist_world
        - np.asarray(mano_output["joints"][0, 0], dtype=np.float32)
    ).astype(np.float32)
    mano_root_translation_world = (
        mano_root_translation_world + mano_translation_correction_world
    ).astype(np.float32)
    mano_output["vertices"] = (
        np.asarray(mano_output["vertices"], dtype=np.float32)
        + mano_translation_correction_world.reshape(1, 1, 3)
    )
    mano_output["joints"] = (
        np.asarray(mano_output["joints"], dtype=np.float32)
        + mano_translation_correction_world.reshape(1, 1, 3)
    )
    mano_wrist_translation_world = np.asarray(
        mano_output["joints"][0, 0], dtype=np.float32
    )
    shadow_landmarks_object = ShadowHandMeshBuilder(roots.repo_root).landmarks_from_hand_pose(
        target.hand_pose
    )
    shadow_landmarks_world = np.stack(
        [
            transform_points(
                world_t_object,
                shadow_landmarks_object[name].reshape(1, 3),
            )[0]
            for name in MANO_LANDMARK_NAMES
        ],
        axis=0,
    )
    mano_landmarks_world = select_mano_landmarks(
        mano_output["joints"][0], mano_output["vertices"][0]
    ).astype(np.float32)
    landmark_errors = np.linalg.norm(
        mano_landmarks_world - shadow_landmarks_world, axis=1
    )
    landmark_audit = {
        "names": list(MANO_LANDMARK_NAMES),
        "shadow_world": shadow_landmarks_world.astype(float).tolist(),
        "mano_world": mano_landmarks_world.astype(float).tolist(),
        "error_m": landmark_errors.astype(float).tolist(),
        "rmse_m": float(
            np.sqrt(np.mean((mano_landmarks_world - shadow_landmarks_world) ** 2))
        ),
        "mean_distance_m": float(landmark_errors.mean()),
        "max_distance_m": float(landmark_errors.max()),
    }
    return (
        result_object,
        mano_global_orient_world,
        mano_root_translation_world,
        mano_wrist_translation_world,
        mano_translation_correction_world,
        landmark_audit,
        mano_output["vertices"][0],
        mano_model.faces,
    )


def _export_scene(
    *, output_dir, roots, target, world_t_object, world_target,
    mano_vertices_world, mano_faces, obs, env, frames, min_depth_m, max_depth_m
):
    object_vertices, object_faces = load_obj_mesh(
        mesh_path_for_object(roots.mesh_root, target.object_code)
    )
    object_vertices_world = transform_points(
        world_t_object,
        object_vertices * np.float32(target.scale),
    )
    shadow_mesh = ShadowHandMeshBuilder(roots.repo_root).mesh_from_hand_pose(target.hand_pose)
    shadow_vertices_world = transform_points(world_t_object, shadow_mesh.vertices)
    _write_mesh(output_dir / "object_world.ply", object_vertices_world, object_faces, (170, 170, 170))
    _write_mesh(output_dir / "shadow_hand_world.ply", shadow_vertices_world, shadow_mesh.faces, (255, 140, 70))
    _write_mesh(output_dir / "mano_world.ply", mano_vertices_world, mano_faces, (100, 210, 110))
    scene_vertices, scene_faces, scene_colors = _combine_meshes(
        (
            (object_vertices_world, object_faces, (170, 170, 170)),
            (shadow_vertices_world, shadow_mesh.faces, (255, 140, 70)),
            (mano_vertices_world, mano_faces, (100, 210, 110)),
        )
    )
    write_colored_mesh_ply(
        output_dir / "grasp_scene_world.ply",
        scene_vertices,
        scene_faces,
        scene_colors,
    )
    pointcloud_audit = {}
    for camera_name, frame in frames.items():
        camera_points, audit = _camera_points_without_robot(
            obs=obs,
            env=env,
            camera_name=camera_name,
            frame=frame,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
        )
        world_t_camera = _invert_extrinsic(frame.extrinsic_cv)
        write_point_cloud_ply(
            output_dir / f"{camera_name}_points_world.ply",
            transform_points(world_t_camera, camera_points),
            (190, 190, 190),
        )
        pointcloud_audit[camera_name] = audit
    np.save(output_dir / "world_T_object.npy", world_t_object)
    np.save(output_dir / "world_T_dexgraspnet_wrist.npy", world_target["world_T_wrist"])
    return pointcloud_audit


def _write_mesh(path, vertices, faces, color):
    colors = np.repeat(np.asarray(color, dtype=np.uint8)[None, :], len(vertices), axis=0)
    write_colored_mesh_ply(path, vertices, faces, colors)


def _robot_state(env):
    agent = env.unwrapped.agent
    active_joint_names = [joint.name for joint in agent.robot.get_active_joints()]
    qpos = to_numpy(agent.robot.get_qpos())[0].astype(np.float32)
    if qpos.shape != (len(active_joint_names),):
        raise ValueError(
            "robot qpos and active joint names have different lengths: "
            f"{qpos.shape} versus {len(active_joint_names)}"
        )
    return active_joint_names, qpos


def _camera_points_without_robot(*, obs, env, camera_name, frame, min_depth_m, max_depth_m):
    points, _ = build_camera_pointcloud(frame, min_depth_m, max_depth_m)
    depth = frame.depth_m
    valid = np.isfinite(depth) & (depth > float(min_depth_m)) & (depth < float(max_depth_m))
    segmentation = to_numpy(obs["sensor_data"][camera_name]["segmentation"])[0, ..., 0]
    robot_link_names = set(env.unwrapped.robot_link_names)
    robot_ids = {
        int(segmentation_id)
        for segmentation_id, entity in env.unwrapped.segmentation_id_map.items()
        if getattr(entity, "name", None) in robot_link_names
    }
    if not robot_ids:
        raise RuntimeError("no robot link segmentation IDs were found")
    keep = ~np.isin(segmentation[valid], list(robot_ids))
    return points[keep].astype(np.float32), {
        "valid_depth_points": int(points.shape[0]),
        "removed_robot_points": int(np.count_nonzero(~keep)),
        "exported_points": int(np.count_nonzero(keep)),
        "robot_segmentation_id_count": len(robot_ids),
    }


def _remove_deprecated_outputs(output_dir: Path) -> None:
    stale_robot_mesh = output_dir / "robot_world.ply"
    if stale_robot_mesh.exists():
        stale_robot_mesh.unlink()
    for camera_name in ("base_camera", "side_camera"):
        camera_dir = output_dir / camera_name
        if camera_dir.exists():
            shutil.rmtree(camera_dir)


def _robodex_shadow_target(env, target):
    target_names = list(env.unwrapped.agent.right_hand_joint_names)
    values = {name: 0.0 for name in target_names}
    for source_name, value in zip(JOINT_NAMES, target.hand_joint_positions, strict=True):
        raw = source_name.removeprefix("robot0:")
        prefix = raw[:2]
        dex_index = int(raw[-1])
        robodex_name = f"right_{prefix}J{dex_index + 1}"
        if robodex_name not in values:
            raise KeyError(f"missing RoboDex Shadow joint for {source_name}: {robodex_name}")
        values[robodex_name] = float(value)
    return (
        np.asarray([values[name] for name in target_names], dtype=np.float32),
        target_names,
    )


def _max_episode_steps(args):
    return sum(
        int(value)
        for value in (
            args.move_steps,
            args.preshape_steps,
            args.approach_steps,
            args.close_steps,
            args.settle_steps,
            1,
            args.lift_steps,
        )
    ) + 10


def _combine_meshes(meshes):
    vertices_out = []
    faces_out = []
    colors_out = []
    vertex_offset = 0
    for vertices, faces, color in meshes:
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        vertices_out.append(vertices)
        faces_out.append(faces + vertex_offset)
        colors_out.append(
            np.repeat(np.asarray(color, dtype=np.uint8)[None, :], len(vertices), axis=0)
        )
        vertex_offset += len(vertices)
    return (
        np.concatenate(vertices_out, axis=0),
        np.concatenate(faces_out, axis=0),
        np.concatenate(colors_out, axis=0),
    )


def _invert_extrinsic(extrinsic_cv: np.ndarray) -> np.ndarray:
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :4] = np.asarray(extrinsic_cv, dtype=np.float32)
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, :3] = world_to_camera[:3, :3].T
    camera_to_world[:3, 3] = -camera_to_world[:3, :3] @ world_to_camera[:3, 3]
    return camera_to_world


def _summary(
    *, args, selection, target, world_t_object, world_target, mano_result,
    mano_global_orient_world, mano_root_translation_world,
    mano_wrist_translation_world, mano_translation_correction_world,
    landmark_audit, pointcloud_audit, initial_robot_state, final_robot_state,
    execution,
):
    robot_joint_names, robot_qpos = initial_robot_state
    final_robot_joint_names, final_robot_qpos = final_robot_state
    if final_robot_joint_names != robot_joint_names:
        raise RuntimeError("robot active joint order changed during execution")
    return {
        "status": (
            "success"
            if execution.is_grasping_after_lift
            else execution.execution_status
            if execution.execution_status != "completed"
            else "failed_grasp"
        ),
        "selection": selection,
        "object_code": target.object_code,
        "grasp_index": int(target.grasp_index),
        "object_scale": float(target.scale),
        "seed": int(args.seed),
        "robot_uid": args.robot_uid,
        "controlled_side": "right",
        "robot": {
            "active_joint_names": robot_joint_names,
            "initial_qpos": robot_qpos.astype(float).tolist(),
            "final_qpos": final_robot_qpos.astype(float).tolist(),
            "controlled_side": "right",
            "passive_side": "left_hold_reset_qpos",
        },
        "object_spawn_center_xy": list(args.object_spawn_center_xy),
        "object_spawn_half_extent_xy": list(args.object_spawn_half_extent_xy),
        "initial_pointclouds": pointcloud_audit,
        "world_T_object": world_t_object.astype(float).tolist(),
        "object_T_dexgraspnet_wrist": world_target["object_T_wrist"].astype(float).tolist(),
        "world_T_dexgraspnet_wrist": world_target["world_T_wrist"].astype(float).tolist(),
        "dexgraspnet_hand_joint_names": list(JOINT_NAMES),
        "mano": {
            "global_orient_world": mano_global_orient_world.astype(float).tolist(),
            "root_translation_world": mano_root_translation_world.astype(float).tolist(),
            "wrist_translation_world": mano_wrist_translation_world.astype(float).tolist(),
            "world_rotation_translation_correction": (
                mano_translation_correction_world.astype(float).tolist()
            ),
            "hand_pose": mano_result.mano_hand_pose.astype(float).tolist(),
            "fit_error": mano_result.fit_error,
            "world_landmark_audit": landmark_audit,
        },
        "execution": {
            "execution_status": execution.execution_status,
            "failure_reason": execution.failure_reason,
            "phase_records": execution.phase_records,
            "pregrasp_right_arm_qpos": execution.pregrasp_arm_qpos.astype(float).tolist(),
            "grasp_right_arm_qpos": execution.grasp_arm_qpos.astype(float).tolist(),
            "lift_right_arm_qpos": execution.lift_arm_qpos.astype(float).tolist(),
            "target_right_hand_qpos": execution.target_hand_qpos.astype(float).tolist(),
            "initial_object_height": float(execution.initial_object_height),
            "final_object_height": float(execution.final_object_height),
            "max_object_height": float(execution.max_object_height),
            "is_grasping_after_close": bool(execution.is_grasping_after_close),
            "is_grasping_after_lift": bool(execution.is_grasping_after_lift),
            "final_palm_world": execution.final_palm_world,
            "video": "execution_recording_camera.mp4",
            "final_image": "recording_camera_final_grasp.png",
        },
    }


if __name__ == "__main__":
    main()
