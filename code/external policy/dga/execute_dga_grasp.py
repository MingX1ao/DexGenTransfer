"""Execute one or many native DexGrasp-Anything grasps in RoboDex/SAPIEN.

The DGA model is run automatically in its own environment. This adapter runs in
the local RoboDex/grasp-generator environment and uses the same free-hand
controller as ``execute_generator_grasp.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from dexgrasp_anything_adapter import infer_direct, load_policy_object_points, shadow_pose_from_q
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.debug.export import save_rgbd_images, write_json
from anygrasp_sapien.debug.video import save_mp4
from anygrasp_sapien.perception.rgbd import copy_rgbd_frame, extract_base_camera_rgbd
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from anygrasp_sapien.scripts.debug.execute_generator_grasp import (
    _execute_refined_free_hand_grasp, _set_object_planar_pose,
    _raise_object_for_suspension, _ycb_object_specialization,
)


# This is DGA's native output order expressed using RoboDex joint names. DGA's
# legacy Shadow URDF numbers each finger from 0, while RoboDex numbers the same
# joints from 1 (and therefore exposes FFJ4/MFJ4/RFJ4 and LFJ5/THJ5).
DGA_SHADOW_JOINT_NAMES = [
    "WRJ2", "WRJ1",
    "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1",
    "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
    "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dga-repo", type=Path, default=Path("data/githubRepo/DexGrasp-Anything"))
    p.add_argument("--dga-checkpoint-dir", type=Path, default=Path("data/githubRepo/DexGrasp-Anything/ckpt"))
    p.add_argument("--dga-python", type=Path, default=Path("/data/home/wjh/miniforge3/envs/dga/bin/python"))
    p.add_argument("--dga-gpu", type=int, default=0,
                   help="CUDA device index used by the DGA inference worker.")
    p.add_argument("--dga-output-dir", type=Path, default=Path("outputs/external_policy/dga/inference"))
    p.add_argument("--dga-dataset", default="DexGraspNet")
    p.add_argument("--dga-dataset-root", type=Path, default=Path("data/DGA_eval_datasets/YCB"),
                   help="DGA-compatible dataset directory containing object_pcds_nors.pkl.")
    p.add_argument("--ycb-root", type=Path, default=None,
                   help="Optional legacy YCB root; by default use the ManiSkill asset selected by RoboDex.")
    p.add_argument("--object-name", default=None,
                   help="YCB object name; defaults to the ManiSkill name selected by --obj-id.")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--dga-translation-scale", type=float, default=1.0,
                   help="Scale applied to the native translation; official dataset inputs use 1.0.")
    p.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    p.add_argument("--env-id", default="SharpaPickSpecificSingleYCB-v1")
    p.add_argument("--obj-id", type=int, required=True)
    p.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--object-spawn-center-xy", type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument("--object-yaw-deg", type=float, default=0.0)
    p.add_argument("--lift-height-m", type=float, default=0.10)
    p.add_argument("--close-steps", type=int, default=40)
    p.add_argument("--settle-steps", type=int, default=20)
    p.add_argument("--contract-fraction", type=float, default=0.3)
    p.add_argument("--contract-steps", type=int, default=20)
    p.add_argument("--lift-steps", type=int, default=50)
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()
    adapter = get_hand_adapter("shadow_hand_right")
    hand_spec = adapter.create_spec(args.hand_assets_root)
    del hand_spec
    hand_joint_names = DGA_SHADOW_JOINT_NAMES
    add_robodex_to_path(args.robodex_root)
    if args.object_name is None:
        from task.grasping import ycb_model_id_from_obj_id
        args.object_name = ycb_model_id_from_obj_id(args.obj_id)
    special = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(args.env_id, args.obj_id,
        robot_uids=adapter.robodex_free_hand_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_support_height_m=0.10 if special["use_suspended_support"] else None,
        object_support_half_size_xy_m=special["support_half_size_xy_m"],
        enabled_scene_cameras=("base_camera", "side_camera"), enable_agent_cameras=False,
        control_mode="pd_joint_pos", max_episode_steps=args.close_steps + args.settle_steps + args.contract_steps + args.lift_steps + 10)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    try:
        print(f"[dga] resetting environment for obj-id={args.obj_id}", flush=True)
        env.reset(seed=args.seed)
        _set_object_planar_pose(env, xy=tuple(args.object_spawn_center_xy),
                                yaw_deg=args.object_yaw_deg + special["yaw_offset_deg"])
        if special["use_suspended_support"]:
            _raise_object_for_suspension(env, height_m=0.10)
        object_translation_world, object_rotation_world = _object_world_pose(env)
        frames = _capture_initial_frames(env, out)
        mesh_path = _find_ycb_mesh(args.ycb_root, args.obj_id) if args.ycb_root else _find_maniskill_ycb_mesh(args.obj_id)
        print(f"[dga] sampling policy input from {mesh_path}", flush=True)
        policy_input = load_policy_object_points(args.dga_dataset_root, args.object_name,
                                                 seed=0, num_points=2048)
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        mesh_center_local = np.zeros(3, dtype=np.float32)
        canonical_radius = float(np.linalg.norm(policy_input[:, :3], axis=1).max())
        policy_scale = 1.0
        _save_policy_input(out, policy_input)
        write_json(out / "input_stats.json", {
            "mesh_path": str(mesh_path),
            "dga_dataset_root": str(args.dga_dataset_root.resolve()),
            "dga_object_name": args.object_name,
            "input_source": "official_object_pcds_nors.pkl_seed0_permutation",
            "point_count": int(len(policy_input)),
            "normal_norm_min": float(np.linalg.norm(policy_input[:, 3:], axis=1).min()),
            "normal_norm_max": float(np.linalg.norm(policy_input[:, 3:], axis=1).max()),
            "mesh_center_local": mesh_center_local.astype(float).tolist(),
            "canonical_radius": canonical_radius,
            "dga_translation_scale": float(args.dga_translation_scale),
            "policy_scale": policy_scale,
            "policy_point_min": policy_input[:, :3].min(0).astype(float).tolist(),
            "policy_point_max": policy_input[:, :3].max(0).astype(float).tolist(),
        })
        print("[dga] running native inference", flush=True)
        q = infer_direct(points_with_normals=policy_input,
            repo=args.dga_repo, checkpoint=args.dga_checkpoint_dir / "model.pth",
            python=args.dga_python, output=args.output_dir / "dga_pose.npy",
            seed=args.seed, gpu=args.dga_gpu)
        pose = shadow_pose_from_q(
            q,
            object_translation_world=object_translation_world,
            object_rotation_world=object_rotation_world,
            translation_scale=float(args.dga_translation_scale),
            object_local_offset=None,
        )
        print("[dga] inference complete", flush=True)
        execution = None
        if args.execute:
            print("[dga] executing grasp", flush=True)
            execution = _execute_refined_free_hand_grasp(env,
                refined_hand_trans_world=pose["robot_trans"],
                refined_hand_global_orient_world=pose["robot_global_orient"],
                refined_hand_joints=pose["robot_joints"],
                refined_hand_joint_names=hand_joint_names,
                camera_names=("base_camera", "side_camera"),
                config=FreeHandExecutionConfig(lift_height_m=args.lift_height_m,
                    generator_steps=args.close_steps, settle_steps=args.settle_steps,
                    lift_steps=args.lift_steps),
                contract_fraction=args.contract_fraction,
                four_finger_contract_fraction=None, contract_steps=args.contract_steps)
            print(f"[dga] execution complete: grasp_after_lift={execution.is_grasping_after_lift}", flush=True)
        summary = {"status": "success" if execution and execution.is_grasping_after_lift else ("planned" if not args.execute else "failed_grasp"),
                   "source": "DexGrasp-Anything", "object_name": args.object_name,
                   "obj_id": args.obj_id, "sample": args.sample, "execute": args.execute,
                   "mesh_path": str(mesh_path.resolve()), "native_qpos": q.tolist(),
                   "object_translation_world": object_translation_world.tolist(),
                   "robot_trans": pose["robot_trans"].tolist(), "robot_global_orient": pose["robot_global_orient"].tolist(),
                   "local_trans": pose["local_trans"].tolist(), "local_global_orient": pose["local_global_orient"].tolist(),
                   "robot_joints": pose["robot_joints"].tolist(), "policy_input": str(out / "policy_input_points.npy")}
        if execution is not None:
            summary["task_success"] = bool(execution.is_grasping_after_lift)
        write_json(out / "summary.json", summary)
        _save_execution_media(out, execution, frames, args.fps, summary)
    finally:
        env.close()


def _capture_initial_frames(env, output_dir: Path) -> dict:
    """Save the post-placement RGB-D observations used for diagnostics."""
    obs = env.unwrapped.get_obs()
    frames = {}
    for name in ("base_camera", "side_camera"):
        frame = copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
        frames[name] = frame
        save_rgbd_images(frame, output_dir / name, {"source": "DexGrasp-Anything", "phase": "initial"})
    return frames


def _save_policy_input(output_dir: Path, points_with_normals: np.ndarray) -> None:
    np.save(output_dir / "policy_input_points.npy", points_with_normals)
    trimesh.PointCloud(points_with_normals[:, :3]).export(output_dir / "policy_input_points.ply")


def _save_execution_media(output_dir: Path, execution, frames: dict, fps: int, summary: dict) -> None:
    if execution is None:
        return
    for camera_name, camera_frames in execution.frames_by_camera.items():
        if camera_frames:
            save_mp4(np.asarray(camera_frames), output_dir / f"execution_{camera_name}.mp4", fps=fps)
    write_json(output_dir / "execution_summary.json", {
        **summary,
        "initial_cameras": sorted(frames),
        "execution_cameras": sorted(execution.frames_by_camera),
    })


def _find_ycb_mesh(ycb_root: Path, obj_id: int) -> Path:
    """Resolve a legacy repository YCB mesh when explicitly requested."""
    root = Path(ycb_root).expanduser().resolve()
    candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/nontextured.stl"))
    if not candidates:
        candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/textured.obj"))
    if not candidates:
        raise FileNotFoundError(f"YCB mesh for obj-id {obj_id} not found under {root}")
    return candidates[0]


def _object_world_pose(env) -> tuple[np.ndarray, np.ndarray]:
    """Return RoboDex object's world translation and object-to-world rotation."""
    pose = env.unwrapped.obj.pose
    translation = np.asarray(pose.p.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 3)[0]
    quat_wxyz = np.asarray(pose.q.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 4)[0]
    rotation = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix().astype(np.float32)
    return translation, rotation


def _find_maniskill_ycb_mesh(obj_id: int) -> Path:
    """Resolve the exact ManiSkill YCB visual mesh used by RoboDex."""
    from mani_skill import ASSET_DIR
    from task.grasping import ycb_model_id_from_obj_id

    model_id = ycb_model_id_from_obj_id(int(obj_id))
    model_dir = Path(ASSET_DIR) / "assets" / "mani_skill2_ycb" / "models" / model_id
    for candidate in (model_dir / "textured.obj", model_dir / "visual.obj"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"ManiSkill YCB visual mesh for obj-id {obj_id} ({model_id}) not found under {model_dir}"
    )


if __name__ == "__main__":
    main()
