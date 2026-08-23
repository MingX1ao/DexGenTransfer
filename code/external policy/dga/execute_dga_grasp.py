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

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from dexgrasp_anything_adapter import infer_direct, shadow_pose_from_q
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from anygrasp_sapien.scripts.debug.execute_generator_grasp import (
    _execute_refined_free_hand_grasp, _set_object_planar_pose,
    _raise_object_for_suspension, _ycb_object_specialization,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dga-repo", type=Path, default=Path("data/githubRepo/DexGrasp-Anything"))
    p.add_argument("--dga-checkpoint-dir", type=Path, default=Path("data/githubRepo/DexGrasp-Anything/ckpt"))
    p.add_argument("--dga-python", type=Path, default=Path("/data/home/wjh/miniforge3/envs/dga/bin/python"))
    p.add_argument("--dga-output-dir", type=Path, default=Path("outputs/external_policy/dga/inference"))
    p.add_argument("--dga-dataset", default="DexGraspNet")
    p.add_argument("--dga-dataset-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    p.add_argument("--ycb-root", type=Path, default=Path("data/HandsAndObejects/object/YCB_objects"))
    p.add_argument("--object-name", required=True)
    p.add_argument("--sample", type=int, default=0)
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
    args = p.parse_args()
    pose = shadow_pose(results, args.object_name, sample=args.sample)
    adapter = get_hand_adapter("shadow_hand_right")
    add_robodex_to_path(args.robodex_root)
    special = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(args.env_id, args.obj_id,
        robot_uids=adapter.robodex_free_hand_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_support_height_m=0.10 if special["use_suspended_support"] else None,
        object_support_half_size_xy=special["support_half_size_xy_m"],
        enabled_scene_cameras=("base_camera", "side_camera"), enable_agent_cameras=False,
        control_mode="pd_joint_pos", max_episode_steps=args.close_steps + args.settle_steps + args.contract_steps + args.lift_steps + 10)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    try:
        env.reset(seed=args.seed)
        _set_object_planar_pose(env, xy=tuple(args.object_spawn_center_xy),
                                yaw_deg=args.object_yaw_deg + special["yaw_offset_deg"])
        if special["use_suspended_support"]:
            _raise_object_for_suspension(env, height_m=0.10)
        args.output_dir.resolve().mkdir(parents=True, exist_ok=True)
        mesh_candidates = [args.ycb_root / f"{args.obj_id:03d}" / "textured.obj",
                           args.ycb_root / f"{args.obj_id:03d}" / "poisson" / "nontextured.stl"]
        mesh_path = next((path for path in mesh_candidates if path.is_file()), None)
        if mesh_path is None:
            raise FileNotFoundError(f"YCB mesh for obj-id {args.obj_id} not found under {args.ycb_root}")
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        points, face_index = mesh.sample(2048, return_index=True)
        normals = np.asarray(mesh.face_normals[face_index], dtype=np.float32)
        q = infer_direct(points_with_normals=np.concatenate((points, normals), axis=1),
            repo=args.dga_repo, checkpoint=args.dga_checkpoint_dir / "model.pth",
            python=args.dga_python, output=args.output_dir / "dga_pose.npy")
        pose = shadow_pose_from_q(q)
        execution = None
        if args.execute:
            execution = _execute_refined_free_hand_grasp(env,
                refined_hand_trans_world=pose["robot_trans"],
                refined_hand_global_orient_world=pose["robot_global_orient"],
                refined_hand_joints=pose["robot_joints"],
                refined_hand_joint_names=adapter.create_spec(args.hand_assets_root).joint_names,
                camera_names=("base_camera", "side_camera"),
                config=FreeHandExecutionConfig(lift_height_m=args.lift_height_m,
                    generator_steps=args.close_steps, settle_steps=args.settle_steps,
                    lift_steps=args.lift_steps),
                contract_fraction=args.contract_fraction,
                four_finger_contract_fraction=None, contract_steps=args.contract_steps)
        summary = {"status": "success" if execution and execution.is_grasping_after_lift else ("planned" if not args.execute else "failed_grasp"),
                   "source": "DexGrasp-Anything", "object_name": args.object_name,
                   "obj_id": args.obj_id, "sample": args.sample, "execute": args.execute,
                   "robot_trans": pose["robot_trans"].tolist(), "robot_global_orient": pose["robot_global_orient"].tolist(),
                   "robot_joints": pose["robot_joints"].tolist()}
        if execution is not None:
            summary["task_success"] = bool(execution.is_grasping_after_lift)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
