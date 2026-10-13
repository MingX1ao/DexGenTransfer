"""Stage 2: infer and optionally lift one LEAP grasp in RoboDex."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from sapien_env.execution import FreeHandExecutionConfig
from sapien_env.export import save_rgbd_images, write_json
from sapien_env.export import save_mp4
from sapien_env.perception import copy_rgbd_frame, extract_base_camera_rgbd
from grasp_generator.retargeting.hand_registry import get_hand_adapter
from sapien_env.execution import (
    execute_refined_free_hand_grasp as _execute_refined_free_hand_grasp,
)
from sapien_env.simulation.object_setup import (
    set_object_planar_pose as _set_object_planar_pose,
    ycb_object_specialization as _ycb_object_specialization,
)
from sapien_env.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from dexgraspnet2_adapter import leap_pose_to_robot, run_dexgraspnet2
from dexgraspnet2_adapter import build_policy_observation as _build_policy_observation
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.retargeting.robot_hand_export import UrdfVisualMeshExporter
from grasp_generator.retargeting.robot_hand_model import RobotHandModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj-id", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--hand-assets-root", type=Path,
                        default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--dgn2-python", type=Path,
                        default=Path("/data/home/wjh/miniforge3/envs/dgn2/bin/python"))
    parser.add_argument("--dgn2-repo", type=Path, default=Path("data/githubRepo/DexGraspNet2"))
    parser.add_argument("--dgn2-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--grasp-num", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--object-spawn-center-xy", type=float, nargs=2,
                        default=(0.0, 0.0))
    parser.add_argument("--object-yaw-deg", type=float, default=0.0)
    parser.add_argument("--lift-height-m", type=float, default=0.1)
    parser.add_argument("--close-steps", type=int, default=40)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--contract-steps", type=int, default=20)
    parser.add_argument("--lift-steps", type=int, default=50)
    parser.add_argument("--fps", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter = get_hand_adapter("leap_hand_right")
    hand_spec = adapter.create_spec(args.hand_assets_root)
    hand_joint_names = RobotHandModel(hand_spec).joint_names
    add_robodex_to_path(args.robodex_root)
    special = _ycb_object_specialization(args.obj_id)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=adapter.robodex_free_hand_uid,
        object_spawn_center_xy=tuple(args.object_spawn_center_xy),
        object_support_height_m=0.1 if special["use_suspended_support"] else None,
        object_support_half_size_xy_m=special["support_half_size_xy_m"],
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        control_mode="pd_joint_pos",
        max_episode_steps=200,
    )
    try:
        env.reset(seed=args.seed)
        _set_object_planar_pose(
            env,
            xy=tuple(args.object_spawn_center_xy),
            yaw_deg=args.object_yaw_deg + special["yaw_offset_deg"],
        )
        translation, rotation = _object_world_pose(env)
        obs = env.unwrapped.get_obs()
        frames = {
            name: copy_rgbd_frame(extract_base_camera_rgbd(obs, name))
            for name in ("base_camera", "side_camera")
        }
        mesh_path = (_find_mesh(args.ycb_root, args.obj_id) if args.ycb_root
                     else _find_maniskill_mesh(args.obj_id))
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        vertices_local = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        vertices = vertices_local @ rotation.T + translation
        observation_args = argparse.Namespace(
            seed=args.seed,
            camera_eye=(-0.5, -0.15, 0.6),
            camera_target=(-0.15, -0.15, 0.1),
            side_camera_eye=(0.30, -0.30, 0.40),
            side_camera_target=(0.0, 0.0, 0.0),
            observation="partial",
            mesh_point_count=2048,
        )
        points, edge, camera_rotation, camera_origin = _build_policy_observation(
            vertices, faces, observation_args, args.seed
        )
        write_point_cloud_ply(output_dir / "policy_input_camera.ply", points, (70, 150, 235))
        checkpoint = args.dgn2_checkpoint or args.dgn2_repo / "ckpt/ckpt/ckpt_50000.pth"
        native_rotation, native_translation, joints, score = run_dexgraspnet2(
            points,
            python=args.dgn2_python,
            repo=args.dgn2_repo,
            checkpoint=checkpoint,
            device=args.device,
            grasp_num=args.grasp_num,
            seed=args.seed,
            edge=edge,
        )
        pose = leap_pose_to_robot(
            native_rotation,
            native_translation,
            joints,
            object_translation_world=camera_origin,
            object_rotation_world=camera_rotation,
        )
        execution = None
        if args.execute:
            execution = _execute_refined_free_hand_grasp(
                env,
                refined_hand_trans_world=pose["robot_trans"],
                refined_hand_global_orient_world=pose["robot_global_orient"],
                refined_hand_joints=pose["robot_joints"],
                refined_hand_joint_names=hand_joint_names,
                camera_names=("base_camera", "side_camera"),
                config=FreeHandExecutionConfig(
                    lift_height_m=args.lift_height_m,
                    generator_steps=args.close_steps,
                    settle_steps=args.settle_steps,
                    lift_steps=args.lift_steps,
                ),
                contract_fraction=0.3,
                four_finger_contract_fraction=None,
                contract_steps=args.contract_steps,
            )
        summary = {
            "source": "DexGraspNet2",
            "hand": "leap_hand_right",
            "obj_id": args.obj_id,
            "execute": args.execute,
            "native_score": score,
            "robot_trans": pose["robot_trans"].tolist(),
            "robot_global_orient": pose["robot_global_orient"].tolist(),
            "robot_joints": pose["robot_joints"].tolist(),
            "task_success": (None if execution is None
                             else bool(execution.is_grasping_after_lift)),
            "policy_input": str(output_dir / "policy_input_camera.ply"),
        }
        write_json(output_dir / "summary.json", summary)
        for name, frame in frames.items():
            save_rgbd_images(frame, output_dir / name, summary)
        exporter = UrdfVisualMeshExporter(hand_spec.urdf_path)
        hand_vertices, hand_faces = exporter.mesh_for_pose(
            joint_names=hand_joint_names,
            joints=pose["robot_joints"],
            trans=pose["robot_trans"],
            global_orient=pose["robot_global_orient"],
        )
        hand_color = np.tile((90, 170, 235), (len(hand_vertices), 1))
        write_colored_mesh_ply(output_dir / "robot_hand.ply", hand_vertices, hand_faces, hand_color)
        object_color = np.tile((180, 180, 180), (len(vertices), 1))
        write_colored_mesh_ply(output_dir / "object_mesh.ply", vertices, faces, object_color)
        if execution is not None:
            for name, video_frames in execution.frames_by_camera.items():
                if video_frames:
                    save_mp4(np.asarray(video_frames), output_dir / f"execution_{name}.mp4", fps=args.fps)
    finally:
        env.close()


def _object_world_pose(env):
    pose = env.unwrapped.obj.pose
    translation = np.asarray(pose.p.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 3)[0]
    quat = np.asarray(pose.q.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 4)[0]
    rotation = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    return translation, rotation.astype(np.float32)


def _find_mesh(root: Path, obj_id: int) -> Path:
    candidates = sorted(root.glob(f"{obj_id:03d}_*/poisson/nontextured.stl"))
    if not candidates:
        candidates = sorted(root.glob(f"{obj_id:03d}_*/poisson/textured.obj"))
    if not candidates:
        raise FileNotFoundError(f"YCB mesh for object {obj_id} was not found under {root}")
    return candidates[0]


def _find_maniskill_mesh(obj_id: int) -> Path:
    from mani_skill import ASSET_DIR
    from task.grasping import ycb_model_id_from_obj_id

    model_dir = Path(ASSET_DIR) / "assets/mani_skill2_ycb/models" / ycb_model_id_from_obj_id(obj_id)
    for candidate in (model_dir / "textured.obj", model_dir / "visual.obj"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"ManiSkill YCB mesh for object {obj_id} was not found")


if __name__ == "__main__":
    main()
