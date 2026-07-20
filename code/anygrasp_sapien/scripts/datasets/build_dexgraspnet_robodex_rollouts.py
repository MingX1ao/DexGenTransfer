from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from anygrasp_sapien.control.dexhand_execute import (
    DexHandExecutionConfig,
    execute_refined_dexhand_grasp,
)
from anygrasp_sapien.perception.rollout_points import (
    capture_initial_world_pointclouds,
    set_world_camera_pose,
)
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from grasp_generator.datasets.dexgraspnet import (
    JOINT_NAMES,
    DexGraspNetRoots,
    load_grasp_entries,
    load_obj_mesh,
    mesh_path_for_object,
    parse_grasp_entry,
    sample_surface_points,
    stable_seed,
)
from grasp_generator.mano_data_generation.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


FORMAT = "dexgraspnet_robodex_world_rollout_v2"
POINT_SEMANTIC_OBJECT = 1
POINT_VIEWS = ("top", "side", "fused")
STATUS_NAMES = (
    "completed",
    "terminated_early",
    "rejected_pregrasp_pose",
    "rejected_grasp_pose",
    "rejected_lift_pose",
    "failed_grasp",
    "exception",
)
PHASE_NAMES = (
    "reset",
    "move_to_pregrasp",
    "preshape_hand",
    "approach_grasp",
    "close_hand",
    "settle",
    "contract_hand",
    "lift",
)
FAILURE_NAMES = (
    "none",
    "pregrasp_position_not_converged",
    "pregrasp_rotation_not_converged",
    "pregrasp_position_and_rotation_not_converged",
    "grasp_position_not_converged",
    "grasp_rotation_not_converged",
    "grasp_position_and_rotation_not_converged",
    "lift_position_not_converged",
    "lift_rotation_not_converged",
    "lift_position_and_rotation_not_converged",
    "environment_terminated_or_truncated",
    "failed_grasp",
    "exception",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build world-frame DexGraspNet RoboDex rollout shards."
    )
    parser.add_argument("--filter-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet")
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument(
        "--mano-cache-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4"),
    )
    parser.add_argument(
        "--split-source-root",
        type=Path,
        default=Path(
            "/mnt/ceph3/wjh/outputs/grasp_generator/"
            "dexgraspnet_mano_world_scene_packed_v7"
        ),
    )
    parser.add_argument("--robot-uid", default="panda_dual_shadow_hand_trapezoid_base")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--object-num-points", type=int, default=2048)
    parser.add_argument("--full-num-points", type=int, default=2048)
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--camera-width", type=int, default=320)
    parser.add_argument("--camera-height", type=int, default=240)
    parser.add_argument("--min-depth-m", type=float, default=0.01)
    parser.add_argument("--max-depth-m", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--flush-every", type=int, default=32)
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
    parser.add_argument("--side-eye-x-range", type=float, nargs=2, default=(-0.25, 0.25))
    parser.add_argument("--side-eye-y-range", type=float, nargs=2, default=(-0.50, -0.25))
    parser.add_argument("--side-eye-z-range", type=float, nargs=2, default=(0.25, 0.55))
    parser.add_argument("--side-target-x-range", type=float, nargs=2, default=(-0.06, 0.06))
    parser.add_argument("--side-target-y-range", type=float, nargs=2, default=(-0.06, 0.06))
    parser.add_argument("--side-target-z-range", type=float, nargs=2, default=(0.00, 0.10))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shard_id is None:
        launch_workers(args)
    else:
        build_shard(args)


def launch_workers(args: argparse.Namespace) -> None:
    gpu_ids = [int(value) for value in args.gpu_ids.split(",") if value.strip()]
    shard_count = int(args.num_shards or len(gpu_ids))
    if shard_count != len(gpu_ids):
        raise ValueError("--num-shards must equal the number of --gpu-ids")
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    command_base = [sys.executable, str(Path(__file__).resolve())]
    forwarded = _forwarded_args(args)
    processes = []
    for shard_id, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        command = command_base + forwarded + [
            "--shard-id",
            str(shard_id),
            "--shard-count",
            str(shard_count),
        ]
        log_path = output_root / f"worker_{shard_id:03d}.log"
        log = log_path.open("w", encoding="utf-8")
        processes.append((subprocess.Popen(command, env=env, stdout=log), log))
    failed = []
    for shard_id, (process, log) in enumerate(processes):
        return_code = process.wait()
        log.close()
        if return_code:
            failed.append((shard_id, return_code))
    if failed:
        raise RuntimeError(f"rollout workers failed: {failed}")
    write_dataset_manifest(args, shard_count)


def build_shard(args: argparse.Namespace) -> None:
    if args.shard_count is None or not 0 <= args.shard_id < args.shard_count:
        raise ValueError("valid --shard-id and --shard-count are required")
    if args.flush_every <= 0:
        raise ValueError("--flush-every must be positive")
    if (
        args.contact_sigma_m <= 0.0
        or args.contact_d_max_m <= 0.0
        or args.contact_binary_threshold_m <= 0.0
    ):
        raise ValueError("contact distance parameters must be positive")
    roots = DexGraspNetRoots(args.dexgraspnet_root.expanduser().resolve())
    add_robodex_to_path(args.robodex_root)
    specs, object_codes = _load_specs(args, roots)
    specs = [spec for spec in specs if spec[1] % args.shard_count == args.shard_id]
    shard_root = args.output_root.expanduser().resolve() / "shards" / f"shard_{args.shard_id:03d}"
    complete = shard_root / "complete.json"
    if complete.is_file() and not args.overwrite:
        return
    if shard_root.exists() and not args.overwrite:
        raise FileExistsError(f"incomplete shard exists; pass --overwrite: {shard_root}")
    shard_root.mkdir(parents=True, exist_ok=True)
    arrays = _create_arrays(shard_root / "arrays", len(specs), args)
    if args.dry_run:
        _flush_arrays(arrays)
        shard_metadata = {
            "format": FORMAT,
            "shard_id": args.shard_id,
            "num_samples": len(specs),
            "num_success": 0,
            "dry_run": True,
        }
        complete.write_text(json.dumps(shard_metadata, indent=2) + "\n")
        (shard_root / "dataset.json").write_text(
            json.dumps(shard_metadata, indent=2) + "\n"
        )
        trajectory_root = shard_root / "trajectories"
        trajectory_root.mkdir(exist_ok=True)
        np.save(trajectory_root / "arm_qpos.npy", np.empty((0, 7), np.float32))
        np.save(trajectory_root / "phase_id.npy", np.empty((0,), np.uint8))
        np.save(trajectory_root / "offsets.npy", np.asarray([0], np.int64))
        np.save(trajectory_root / "dataset_indices.npy", np.empty((0,), np.int64))
        (shard_root / "metadata.jsonl").touch()
        return
    mano_cache = _open_mano_cache(args.mano_cache_root)
    split_ids = _open_split_ids(args.split_source_root)
    mano_model = ManoModel(ManoModelConfig(mano_root=args.mano_root, device="cpu"))
    retargeter = None if mano_cache is not None else ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root,
            dexgraspnet_root=roots.repo_root,
            device="auto",
            landmark_fit_steps=100,
            skip_force_closure=True,
        )
    )
    trajectory_qpos = []
    trajectory_phase = []
    trajectory_offsets = [0]
    trajectory_rows = []
    arm_joint_names = None
    env = None
    env_key = None
    entries_cache = {}
    mesh_cache = {}
    metadata_path = shard_root / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8", buffering=1) as metadata_file:
        iterator = tqdm(
            specs,
            disable=args.no_progress,
            desc=f"rollout shard {args.shard_id}",
            position=args.shard_id,
            unit="sample",
            dynamic_ncols=True,
        )
        for local_index, (filter_row, object_index, grasp_index, source_index) in enumerate(iterator):
            object_code = object_codes[object_index]
            entries = entries_cache.setdefault(
                object_code,
                load_grasp_entries(roots.grasp_root / f"{object_code}.npy"),
            )
            target = parse_grasp_entry(object_code, grasp_index, entries[grasp_index])
            key = (object_code, float(target.scale))
            try:
                if key != env_key:
                    if env is not None:
                        env.close()
                    env = _make_env(args, roots, target)
                    env_key = key
                    current_arm_joint_names = list(env.unwrapped.agent.right_arm_joint_names)
                    if arm_joint_names is None:
                        arm_joint_names = current_arm_joint_names
                    elif current_arm_joint_names != arm_joint_names:
                        raise RuntimeError("right-arm joint order changed within one shard")
                obs, _ = env.reset(seed=stable_seed(args.seed, object_code, grasp_index, "episode"))
                world_t_object = _to_numpy_matrix(env.unwrapped.obj.pose.to_transformation_matrix())
                side_eye, side_target, side_pose = _sample_side_camera(args, object_code, grasp_index)
                set_world_camera_pose(env, "side_camera", side_pose)
                clouds, object_clouds, camera_poses = capture_initial_world_pointclouds(
                    env,
                    top_camera="base_camera",
                    side_camera="side_camera",
                    num_points=args.num_points,
                    object_num_points=args.object_num_points,
                    min_depth_m=args.min_depth_m,
                    max_depth_m=args.max_depth_m,
                    seed=stable_seed(args.seed, object_code, grasp_index, "points"),
                )
                mesh = mesh_cache.setdefault(object_code, load_obj_mesh(mesh_path_for_object(roots.mesh_root, object_code)))
                full_object = sample_surface_points(
                    *mesh,
                    scale=target.scale,
                    num_points=args.full_num_points,
                    seed=stable_seed(args.seed, object_code, grasp_index, "full"),
                )
                full_world = _transform_points(world_t_object, full_object)
                mano = _mano_world(
                    target, source_index, world_t_object, mano_cache, retargeter, mano_model
                )
                mano_surface = sample_surface_points(
                    mano["vertices"],
                    mano_model.faces,
                    scale=1.0,
                    num_points=args.surface_sample_count,
                    seed=stable_seed(args.seed, object_code, grasp_index, "mano_surface"),
                )
                _write_static_arrays(arrays, local_index, filter_row, object_index, grasp_index, source_index, int(split_ids[source_index]), target, world_t_object, camera_poses, clouds, object_clouds, full_world, mano, mano_surface, args)
                arrays["static_data_valid"][local_index] = 1
                world_t_wrist = world_t_object @ _make_transform(target.wrist_rotation_matrix, target.wrist_translation)
                hand_joints, hand_names = _robodex_shadow_target(env, target)
                execution = execute_refined_dexhand_grasp(
                    env,
                    world_t_policy_camera=np.eye(4, dtype=np.float32),
                    refined_hand_trans=world_t_wrist[:3, 3],
                    refined_hand_global_orient=Rotation.from_matrix(world_t_wrist[:3, :3]).as_rotvec().astype(np.float32),
                    refined_hand_joints=hand_joints,
                    refined_hand_joint_names=hand_names,
                    object_center_camera=world_t_object[:3, 3],
                    camera_names=[],
                    config=_execution_config(args),
                )
                success = bool(execution.is_grasping_after_lift)
                status = execution.execution_status if execution.execution_status != "completed" else ("completed" if success else "failed_grasp")
                _write_rollout_arrays(arrays, local_index, execution, success, status)
                trajectory_index = -1
                if success:
                    trajectory_index = len(trajectory_rows)
                    trajectory_rows.append(local_index)
                    trajectory_qpos.append(execution.arm_qpos_trajectory)
                    trajectory_phase.append(execution.trajectory_phase_ids)
                    trajectory_offsets.append(trajectory_offsets[-1] + len(execution.arm_qpos_trajectory))
                arrays["trajectory_index"][local_index] = trajectory_index
                row = {"dataset_index": local_index, "filter_row": filter_row, "source_index": source_index, "object_code": object_code, "object_index": object_index, "grasp_index": grasp_index, "scale": float(target.scale), "side_camera_eye": side_eye.tolist(), "side_camera_target": side_target.tolist(), "static_data_valid": True, "rollout_success": success, "execution_status": status, "failure_reason": execution.failure_reason}
            except Exception as error:
                arrays["execution_status"][local_index] = STATUS_NAMES.index("exception")
                arrays["failure_reason"][local_index] = FAILURE_NAMES.index("exception")
                arrays["trajectory_index"][local_index] = -1
                row = {"dataset_index": local_index, "filter_row": filter_row, "source_index": source_index, "object_code": object_code, "object_index": object_index, "grasp_index": grasp_index, "static_data_valid": bool(arrays["static_data_valid"][local_index]), "rollout_success": False, "execution_status": "exception", "error": f"{type(error).__name__}: {error}"}
            metadata_file.write(json.dumps(row, sort_keys=True) + "\n")
            if (local_index + 1) % int(args.flush_every) == 0:
                _flush_arrays(arrays)
    if env is not None:
        env.close()
    _flush_arrays(arrays)
    trajectory_root = shard_root / "trajectories"
    trajectory_root.mkdir(exist_ok=True)
    np.save(trajectory_root / "arm_qpos.npy", np.concatenate(trajectory_qpos, axis=0) if trajectory_qpos else np.empty((0, 7), np.float32))
    np.save(trajectory_root / "phase_id.npy", np.concatenate(trajectory_phase) if trajectory_phase else np.empty((0,), np.uint8))
    np.save(trajectory_root / "offsets.npy", np.asarray(trajectory_offsets, np.int64))
    np.save(trajectory_root / "dataset_indices.npy", np.asarray(trajectory_rows, np.int64))
    shard_metadata = {
        "format": FORMAT,
        "shard_id": args.shard_id,
        "num_samples": len(specs),
        "num_static_valid": int(np.count_nonzero(arrays["static_data_valid"])),
        "num_success": len(trajectory_rows),
        "status_names": list(STATUS_NAMES),
        "failure_names": list(FAILURE_NAMES),
        "phase_names": list(PHASE_NAMES),
        "split_names": ["train", "val"],
        "split_source_root": args.split_source_root.expanduser().resolve().as_posix(),
        "world_frame": "robodex_world_z_up",
        "pointcloud_views": list(POINT_VIEWS),
        "num_points": args.num_points,
        "object_num_points": args.object_num_points,
        "full_num_points": args.full_num_points,
        "object_partial_supervision": "simulator_instance_segmentation",
        "excluded_scene_entities": ["robot_links", "goal_site"],
        "bbox_formula": "center=(min+max)/2; extent=max-min",
        "contact_schema": _contact_schema(args),
        "arm_joint_names": arm_joint_names or [],
    }
    complete.write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")
    (shard_root / "dataset.json").write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")


def _make_env(args, roots, target):
    return make_grasping_env(
        "AnyGraspDexGraspNetPick-v1", -1,
        robot_uids=args.robot_uid,
        dexgraspnet_mesh_root=roots.mesh_root,
        dexgraspnet_mesh_scale=target.scale,
        dexgraspnet_object_code=target.object_code,
        robot_init_qpos_noise=0.0,
        reconfiguration_freq=0,
        object_spawn_half_extent_xy=(0.0, 0.0),
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        max_episode_steps=sum((args.move_steps, args.preshape_steps, args.approach_steps, args.close_steps, args.settle_steps, 1, args.lift_steps)) + 10,
    )


def _sample_side_camera(args, object_code, grasp_index):
    import sapien
    from mani_skill.utils import sapien_utils
    rng = np.random.default_rng(stable_seed(args.seed, object_code, grasp_index, "side_camera"))
    eye = np.asarray([rng.uniform(*args.side_eye_x_range), rng.uniform(*args.side_eye_y_range), rng.uniform(*args.side_eye_z_range)], np.float32)
    target = np.asarray([rng.uniform(*args.side_target_x_range), rng.uniform(*args.side_target_y_range), rng.uniform(*args.side_target_z_range)], np.float32)
    if eye[1] >= -0.20:
        raise ValueError("sampled side camera is not in the world-right half-space")
    pose: sapien.Pose = sapien_utils.look_at(eye=eye, target=target)
    return eye, target, pose


def _create_arrays(root: Path, count: int, args) -> dict[str, np.memmap]:
    root.mkdir(parents=True, exist_ok=True)
    shapes = {
        "partial_points_top_world": (count, args.num_points, 3), "partial_points_side_world": (count, args.num_points, 3), "partial_points_fused_world": (count, args.num_points, 3),
        "object_partial_points_top_world": (count, args.object_num_points, 3), "object_partial_points_side_world": (count, args.object_num_points, 3), "object_partial_points_fused_world": (count, args.object_num_points, 3),
        "object_partial_bbox_min_top_world": (count, 3), "object_partial_bbox_min_side_world": (count, 3), "object_partial_bbox_min_fused_world": (count, 3),
        "object_partial_bbox_max_top_world": (count, 3), "object_partial_bbox_max_side_world": (count, 3), "object_partial_bbox_max_fused_world": (count, 3),
        "object_partial_bbox_center_top_world": (count, 3), "object_partial_bbox_center_side_world": (count, 3), "object_partial_bbox_center_fused_world": (count, 3),
        "object_partial_bbox_extent_top_world": (count, 3), "object_partial_bbox_extent_side_world": (count, 3), "object_partial_bbox_extent_fused_world": (count, 3),
        "contact_target_top": (count, args.num_points), "contact_target_side": (count, args.num_points), "contact_target_fused": (count, args.num_points),
        "contact_distance_m_top": (count, args.num_points), "contact_distance_m_side": (count, args.num_points), "contact_distance_m_fused": (count, args.num_points),
        "contact_binary_top": (count, args.num_points), "contact_binary_side": (count, args.num_points), "contact_binary_fused": (count, args.num_points),
        "full_points_world": (count, args.full_num_points, 3), "world_T_object": (count, 4, 4), "world_T_wrist": (count, 4, 4), "world_T_top_camera": (count, 4, 4), "world_T_side_camera": (count, 4, 4),
        "wrist_translation_world": (count, 3), "wrist_rotation_world": (count, 3, 3), "grasp_pose_world": (count, 6), "grasp_target_world": (count, 51), "mano_global_orient_world": (count, 3), "mano_root_translation_world": (count, 3), "mano_wrist_translation_world": (count, 3), "mano_hand_pose": (count, 45), "mano_betas": (count, 10), "hand_target": (count, 22), "hand_joint_positions": (count, 22), "scale": (count,),
        "initial_object_height_m": (count,), "final_object_height_m": (count,), "max_object_height_m": (count,), "pregrasp_position_error_m": (count,), "pregrasp_rotation_error_deg": (count,), "grasp_position_error_m": (count,), "grasp_rotation_error_deg": (count,),
    }
    int_shapes = {"point_semantic_top": (count, args.num_points), "point_semantic_side": (count, args.num_points), "point_semantic_fused": (count, args.num_points), "filter_row": (count,), "source_index": (count,), "object_index": (count,), "grasp_index": (count,), "split_id": (count,), "static_data_valid": (count,), "execution_status": (count,), "failure_reason": (count,), "trajectory_index": (count,), "rollout_success": (count,), "is_grasping_after_close": (count,), "is_grasping_after_lift": (count,)}
    arrays = {name: _create_array(root / f"{name}.npy", np.float32, shape) for name, shape in shapes.items()}
    for name, shape in int_shapes.items():
        dtype = np.int64 if name in {"filter_row", "source_index", "object_index", "grasp_index", "trajectory_index"} else np.uint8
        arrays[name] = _create_array(root / f"{name}.npy", dtype, shape)
    arrays["trajectory_index"][:] = -1
    return arrays


def _mano_world(target, source_index, world_t_object, cache, retargeter, model):
    if cache is None:
        result = retargeter.retarget_sample({"partial_points_object": np.zeros((1, 3), np.float32), "wrist_translation": target.wrist_translation, "wrist_rotation_matrix": target.wrist_rotation_matrix, "hand_joint_positions": target.hand_joint_positions, "hand_pose": target.hand_pose})
        orient, hand, betas, root = result.mano_global_orient, result.mano_hand_pose, result.mano_betas, result.mano_root_translation
    else:
        orient = cache["mano_global_orient_object"][source_index]; hand = cache["hand_pose"][source_index]; betas = cache["mano_betas"][source_index]; root = cache["mano_root_translation_object"][source_index]
    rotation = Rotation.from_matrix(world_t_object[:3, :3]) * Rotation.from_rotvec(orient)
    root_world = _transform_points(world_t_object, np.asarray(root).reshape(1, 3))[0]
    output = model.forward(global_orient=rotation.as_rotvec().astype(np.float32), hand_pose=np.asarray(hand, np.float32), betas=np.asarray(betas, np.float32), transl=root_world)
    return {"orient": rotation.as_rotvec().astype(np.float32), "root": root_world.astype(np.float32), "wrist": np.asarray(output["joints"][0, 0], np.float32), "hand": np.asarray(hand, np.float32), "betas": np.asarray(betas, np.float32), "vertices": np.asarray(output["vertices"][0], np.float32)}


def _write_static_arrays(arrays, i, filter_row, object_index, grasp_index, source_index, split_id, target, world_t_object, camera_poses, clouds, object_clouds, full_world, mano, mano_surface, args):
    world_t_wrist = world_t_object @ _make_transform(target.wrist_rotation_matrix, target.wrist_translation)
    mano_surface_tree = cKDTree(mano_surface)
    for name, cloud in clouds.items():
        arrays[f"partial_points_{name}_world"][i] = cloud.points; arrays[f"point_semantic_{name}"][i] = cloud.semantic
        contact_target, contact_distance, contact_binary = _compute_contact_maps(
            cloud.points,
            cloud.semantic,
            mano_surface_tree,
            sigma_m=args.contact_sigma_m,
            d_max_m=args.contact_d_max_m,
            binary_threshold_m=args.contact_binary_threshold_m,
        )
        arrays[f"contact_target_{name}"][i] = contact_target
        arrays[f"contact_distance_m_{name}"][i] = contact_distance
        arrays[f"contact_binary_{name}"][i] = contact_binary
        object_points = object_clouds[name]
        bbox_min = object_points.min(axis=0).astype(np.float32)
        bbox_max = object_points.max(axis=0).astype(np.float32)
        arrays[f"object_partial_points_{name}_world"][i] = object_points
        arrays[f"object_partial_bbox_min_{name}_world"][i] = bbox_min
        arrays[f"object_partial_bbox_max_{name}_world"][i] = bbox_max
        arrays[f"object_partial_bbox_center_{name}_world"][i] = (
            bbox_min + bbox_max
        ) * np.float32(0.5)
        arrays[f"object_partial_bbox_extent_{name}_world"][i] = bbox_max - bbox_min
    arrays["full_points_world"][i] = full_world; arrays["world_T_object"][i] = world_t_object; arrays["world_T_wrist"][i] = world_t_wrist; arrays["world_T_top_camera"][i] = camera_poses["base_camera"]; arrays["world_T_side_camera"][i] = camera_poses["side_camera"]
    grasp_pose = np.concatenate([mano["wrist"], mano["orient"]]).astype(np.float32)
    arrays["wrist_translation_world"][i] = mano["wrist"]; arrays["wrist_rotation_world"][i] = Rotation.from_rotvec(mano["orient"]).as_matrix().astype(np.float32); arrays["grasp_pose_world"][i] = grasp_pose; arrays["grasp_target_world"][i] = np.concatenate([grasp_pose, mano["hand"]]); arrays["mano_global_orient_world"][i] = mano["orient"]; arrays["mano_root_translation_world"][i] = mano["root"]; arrays["mano_wrist_translation_world"][i] = mano["wrist"]; arrays["mano_hand_pose"][i] = mano["hand"]; arrays["mano_betas"][i] = mano["betas"]; arrays["hand_target"][i] = target.hand_joint_positions / np.float32(np.pi); arrays["hand_joint_positions"][i] = target.hand_joint_positions; arrays["scale"][i] = target.scale
    arrays["filter_row"][i] = filter_row; arrays["object_index"][i] = object_index; arrays["grasp_index"][i] = grasp_index; arrays["source_index"][i] = source_index; arrays["split_id"][i] = split_id


def _compute_contact_maps(points, point_semantic, mano_surface_tree, *, sigma_m, d_max_m, binary_threshold_m):
    nearest = mano_surface_tree.query(points, k=1, workers=1)[0].astype(np.float32)
    object_mask = np.asarray(point_semantic) == POINT_SEMANTIC_OBJECT
    contact_target = np.exp(-np.square(nearest) / float(sigma_m * sigma_m))
    contact_target = np.where(object_mask & (nearest <= d_max_m), contact_target, 0.0)
    contact_distance = np.where(object_mask, nearest, np.float32(1.0))
    contact_binary = object_mask & (nearest <= binary_threshold_m)
    return (
        contact_target.astype(np.float32, copy=False),
        contact_distance.astype(np.float32, copy=False),
        contact_binary.astype(np.float32, copy=False),
    )


def _write_rollout_arrays(arrays, i, execution, success, status):
    failure = execution.failure_reason or (None if success else "failed_grasp")
    if failure is not None and failure not in FAILURE_NAMES:
        failure = "environment_terminated_or_truncated"
    arrays["rollout_success"][i] = success; arrays["execution_status"][i] = STATUS_NAMES.index(status); arrays["failure_reason"][i] = FAILURE_NAMES.index(failure or "none"); arrays["initial_object_height_m"][i] = execution.initial_object_height; arrays["final_object_height_m"][i] = execution.final_object_height; arrays["max_object_height_m"][i] = execution.max_object_height; arrays["is_grasping_after_close"][i] = execution.is_grasping_after_close; arrays["is_grasping_after_lift"][i] = execution.is_grasping_after_lift
    records = {record["name"]: record for record in execution.phase_records}
    for phase, prefix in (("move_to_pregrasp", "pregrasp"), ("approach_grasp", "grasp")):
        record = records.get(phase, {}); arrays[f"{prefix}_position_error_m"][i] = record.get("final_position_error_m", np.nan); arrays[f"{prefix}_rotation_error_deg"][i] = record.get("final_rotation_error_deg", np.nan)


def _execution_config(args):
    return DexHandExecutionConfig(pregrasp_distance_m=args.pregrasp_distance_m, lift_height_m=args.lift_height_m, preshape_fraction=.5, move_steps=args.move_steps, preshape_steps=args.preshape_steps, approach_steps=args.approach_steps, close_steps=args.close_steps, settle_steps=args.settle_steps, contract_fraction=0.0, contract_steps=1, lift_steps=args.lift_steps, palm_offset_from_hand_root_m=0.0, require_pose_convergence=True, max_final_position_error_m=args.max_final_position_error_m, max_final_rotation_error_rad=np.deg2rad(args.max_final_rotation_error_deg), record_arm_trajectory=True)


def _robodex_shadow_target(env, target):
    names = list(env.unwrapped.agent.right_hand_joint_names); values = {name: 0.0 for name in names}
    for source_name, value in zip(JOINT_NAMES, target.hand_joint_positions, strict=True):
        raw = source_name.removeprefix("robot0:"); name = f"right_{raw[:2]}J{int(raw[-1]) + 1}"
        values[name] = float(value)
    return np.asarray([values[name] for name in names], np.float32), names


def _load_specs(args, roots):
    root = args.filter_root.expanduser().resolve(); codes = json.loads((root / "object_codes.json").read_text())["object_codes"]; oi = np.load(root / "kept_object_indices.npy"); gi = np.load(root / "kept_grasp_indices.npy")
    lengths = [len(load_grasp_entries(roots.grasp_root / f"{code}.npy")) for code in codes]; offsets = np.cumsum([0, *lengths[:-1]], dtype=np.int64)
    count = len(oi) if args.max_samples is None else min(len(oi), int(args.max_samples))
    return [(row, int(oi[row]), int(gi[row]), int(offsets[int(oi[row])] + gi[row])) for row in range(count)], codes


def _open_mano_cache(path):
    if path is None: return None
    root = path.expanduser().resolve() / "arrays"; keys = ("mano_global_orient_object", "mano_root_translation_object", "hand_pose", "mano_betas")
    return {key: np.load(root / f"{key}.npy", mmap_mode="r") for key in keys}


def _open_split_ids(path):
    split_path = path.expanduser().resolve() / "arrays" / "split_id.npy"
    if not split_path.is_file():
        raise FileNotFoundError(f"missing v7 split array: {split_path}")
    split_ids = np.load(split_path, mmap_mode="r")
    if split_ids.ndim != 1:
        raise ValueError(f"split_id must be one-dimensional: {split_path}")
    return split_ids


def _flush_arrays(arrays):
    for array in arrays.values():
        if isinstance(array, np.memmap):
            array.flush()


def _create_array(path, dtype, shape):
    if shape[0] == 0:
        np.save(path, np.empty(shape, dtype=dtype))
        return np.load(path, mmap_mode="r+")
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _forwarded_args(args):
    skip = {"gpu_ids", "num_shards", "shard_id", "shard_count"}; output = []
    for key, value in vars(args).items():
        if key in skip or value is None or value is False: continue
        flag = "--" + key.replace("_", "-")
        if value is True: output.append(flag)
        elif isinstance(value, (tuple, list)): output.extend([flag, *map(str, value)])
        else: output.extend([flag, str(value)])
    return output


def write_dataset_manifest(args, shard_count):
    root = args.output_root.expanduser().resolve(); shards = [json.loads((root / "shards" / f"shard_{i:03d}" / "complete.json").read_text()) for i in range(shard_count)]
    payload = {
        "dataset_format": FORMAT,
        "coordinate_contract": {
            "frame": "robodex_world_z_up",
            "length_unit": "meter",
            "point_arrays_normalized": False,
            "world_frame_only": True,
        },
        "num_shards": shard_count,
        "num_samples": sum(row["num_samples"] for row in shards),
        "num_static_valid": sum(row.get("num_static_valid", 0) for row in shards),
        "num_success": sum(row["num_success"] for row in shards),
        "status_names": list(STATUS_NAMES),
        "failure_names": list(FAILURE_NAMES),
        "phase_names": list(PHASE_NAMES),
        "split_names": ["train", "val"],
        "split_source_root": args.split_source_root.expanduser().resolve().as_posix(),
        "pointcloud_views": list(POINT_VIEWS),
        "static_validity": {
            "array": "static_data_valid",
            "contract": "Only rows equal to 1 may be consumed as static training data.",
        },
        "segmentation_supervision": {
            "input": "partial_points_<view>_world",
            "label": "point_semantic_<view> == 1",
            "gt_object_only": "object_partial_points_<view>_world",
            "gt_source": "simulator_instance_segmentation_at_initial_state",
            "excluded_scene_entities": ["robot_links", "goal_site"],
        },
        "contact_schema": _contact_schema(args),
        "bbox_contract": {
            "formula": "min/max over the saved object_partial_points_<view>_world; center=(min+max)/2; extent=max-min",
            "object_mode": "use the saved GT object-only points and their saved GT bbox",
            "segmentation_mode": "compute bbox from the frozen segmentation model prediction; do not use the GT bbox",
            "segmentation_cache_mode": "cache predicted object-only points and a bbox computed from those same predicted points",
            "runtime": "compute bbox from the online segmentation prediction; simulator GT fields are unavailable and forbidden",
        },
        "trajectory_contract": {
            "saved_for": "rollout_success == 1 only",
            "joint_order": "See each shard's explicit arm_joint_names list.",
            "joint_unit": "radian",
            "arrays": ["arm_qpos", "phase_id", "offsets", "dataset_indices"],
        },
        "shards": shards,
    }
    (root / "dataset.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _contact_schema(args):
    return {
        "targets": {
            "soft": "contact_target_<view>",
            "distance_m": "contact_distance_m_<view>",
            "binary": "contact_binary_<view>",
        },
        "views": list(POINT_VIEWS),
        "input": "partial_points_<view>_world",
        "frame": "robodex_world_z_up_raw_meters",
        "target": "scene_point_to_gt_mano_surface_soft_heatmap_object_points_only",
        "background_semantics": "non-object points have zero soft/binary contact and distance 1.0 m",
        "surface": "sampled_full_mano_mesh",
        "surface_sample_count": int(args.surface_sample_count),
        "target_formula": "exp(-(distance_m**2 / sigma_m**2)); zeroed when distance_m > d_max_m or point is not object",
        "sigma_m": float(args.contact_sigma_m),
        "d_max_m": float(args.contact_d_max_m),
        "binary_threshold_m": float(args.contact_binary_threshold_m),
    }


def _to_numpy_matrix(value):
    if hasattr(value, "detach"): value = value.detach().cpu().numpy()
    return np.asarray(value, np.float32)[0]


def _make_transform(rotation, translation):
    result = np.eye(4, dtype=np.float32); result[:3, :3] = rotation; result[:3, 3] = translation; return result


def _transform_points(transform, points):
    return (np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


if __name__ == "__main__":
    main()
