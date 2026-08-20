from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
)
from grasp_generator.retargeting.mano_landmarks import (
    MANO_LANDMARK_NAMES,
    select_mano_landmarks,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.retargeting.mano_to_robot import (
    ManoToRobotRetargetConfig,
    ManoToRobotRetargeter,
)
from grasp_generator.retargeting.robot_hand_model import RobotHandModel
from grasp_generator.retargeting.robot_hand_debug_export import (
    UrdfVisualMeshExporter,
)
from anygrasp_sapien.generator.hand_registry import get_hand_adapter, supported_hand_types


LANDMARK_COLORS = np.asarray(
    (
        (245, 245, 245),
        (230, 80, 80),
        (245, 145, 55),
        (245, 220, 65),
        (80, 170, 245),
        (70, 220, 180),
        (55, 220, 80),
        (145, 90, 235),
        (205, 80, 220),
        (235, 70, 150),
        (80, 215, 235),
        (70, 125, 235),
        (55, 70, 220),
        (235, 175, 70),
        (220, 105, 45),
        (190, 55, 45),
    ),
    dtype=np.uint8,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="sharpa_wave_right",
    )
    parser.add_argument(
        "--hand-assets-root",
        type=Path,
        default=Path("data/HandsAndObejects/hands"),
    )
    parser.add_argument(
        "--mano-root", type=Path, default=Path("data/HandsAndObejects/mano")
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--landmark-fit-steps", type=int, default=300)
    args = parser.parse_args()

    summary = json.loads((args.output_dir / "summary.json").read_text())
    mano = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_root,
            mano_side="right",
            flat_hand_mean=bool(summary["runtime"]["mano_flat_hand_mean"]),
        )
    )
    mano_data = summary["mano"]
    with torch.no_grad():
        mano_output = mano.forward(
            global_orient=np.asarray(mano_data["mano_orient"], dtype=np.float32),
            hand_pose=np.asarray(mano_data["hand_pose"], dtype=np.float32),
            betas=np.zeros(10, dtype=np.float32),
            transl=np.asarray(mano_data["translation"], dtype=np.float32),
        )
    mano_points = select_mano_landmarks(
        mano_output["joints"][0], mano_output["vertices"][0]
    )
    mano_points = np.asarray(mano_points, dtype=np.float32)

    device = _resolve_device(args.device)
    adapter = get_hand_adapter(args.hand_type)
    robot_spec = adapter.create_spec(args.hand_assets_root)
    landmark_names = robot_spec.landmark_names
    mano_name_map = robot_spec.mano_landmark_name_map or {}
    mano_landmark_names = tuple(mano_name_map.get(name, name) for name in landmark_names)
    landmark_indices = [
        MANO_LANDMARK_NAMES.index(name) for name in mano_landmark_names
    ]
    mano_points = mano_points[landmark_indices]
    colors = LANDMARK_COLORS[landmark_indices]
    retargeter = ManoToRobotRetargeter(
        robot_spec=robot_spec,
        config=ManoToRobotRetargetConfig(
            mano_root=args.mano_root,
            mano_side="right",
            device=args.device,
            landmark_fit_steps=args.landmark_fit_steps,
            flat_hand_mean=bool(summary["runtime"]["mano_flat_hand_mean"]),
        ),
    )
    init_orient = (
        None
        if adapter.orient_seed_from_mano_frame is None
        else adapter.orient_seed_from_mano_frame(
            np.asarray(mano_data["mano_orient"], dtype=np.float32)
        )
    )
    result = retargeter.retarget_sample(
        mano_global_orient=np.asarray(mano_data["mano_orient"], dtype=np.float32),
        mano_hand_pose=np.asarray(mano_data["hand_pose"], dtype=np.float32),
        mano_transl=np.asarray(mano_data["translation"], dtype=np.float32),
        init_robot_global_orient=init_orient,
    )
    robot_model = RobotHandModel(robot_spec).to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        robot_points = robot_model.landmarks(
            trans=torch.as_tensor(result.robot_trans, device=device).reshape(1, 3),
            global_orient=torch.as_tensor(
                result.robot_global_orient, device=device
            ).reshape(1, 3),
            joints=torch.as_tensor(result.robot_joints, device=device).reshape(1, -1),
        )[0].cpu().numpy()
    fit_target_points = _scaled_fit_target_points(
        mano_points=mano_points,
        mano_hand_pose=np.asarray(mano_data["hand_pose"], dtype=np.float32),
        mano_global_orient=np.asarray(mano_data["mano_orient"], dtype=np.float32),
        init_robot_global_orient=init_orient,
        robot_model=robot_model,
    )

    write_colored_point_cloud_ply(
        args.output_dir / "mano_landmarks_world.ply", mano_points, colors
    )
    write_colored_point_cloud_ply(
        args.output_dir / f"{args.hand_type}_landmarks_world.ply", robot_points, colors
    )
    write_colored_point_cloud_ply(
        args.output_dir / f"mano_{args.hand_type}_landmarks_world.ply",
        np.concatenate((mano_points, robot_points), axis=0),
        np.concatenate((colors, colors), axis=0),
    )
    fit_target_path = (
        args.output_dir / f"{args.hand_type}_fit_target_landmarks_world.ply"
    )
    write_colored_point_cloud_ply(fit_target_path, fit_target_points, colors)
    write_colored_point_cloud_ply(
        args.output_dir / f"fit_target_{args.hand_type}_landmarks_world.ply",
        np.concatenate((fit_target_points, robot_points), axis=0),
        np.concatenate((colors, colors), axis=0),
    )
    robot_vertices, robot_faces = UrdfVisualMeshExporter(
        robot_spec.urdf_path
    ).mesh_for_pose(
        joint_names=result.robot_joint_names,
        joints=result.robot_joints,
        trans=result.robot_trans,
        global_orient=result.robot_global_orient,
    )
    robot_mesh_path = args.output_dir / f"{args.hand_type}_mesh_world.ply"
    write_colored_mesh_ply(
        robot_mesh_path,
        robot_vertices,
        robot_faces,
        np.repeat(
            np.asarray((80, 170, 255), dtype=np.uint8)[None, :],
            robot_vertices.shape[0],
            axis=0,
        ),
    )
    metadata = {
        "landmark_names": list(landmark_names),
        "mano_landmark_names": list(mano_landmark_names),
        "colors_rgb_by_index": colors.tolist(),
        "mano_points_world": mano_points.tolist(),
        "fit_target_points_world": fit_target_points.tolist(),
        "fit_target_landmarks_world": fit_target_path.as_posix(),
        "hand_type": args.hand_type,
        "robot_landmark_links": dict(robot_model.spec.landmark_links),
        "robot_points_world": robot_points.tolist(),
        "robot_mesh_world": robot_mesh_path.as_posix(),
        "robot_trans": result.robot_trans.tolist(),
        "robot_global_orient": result.robot_global_orient.tolist(),
        "robot_joint_names": result.robot_joint_names,
        "robot_joints": result.robot_joints.tolist(),
        "fit_error": result.fit_error,
    }
    (args.output_dir / f"mano_{args.hand_type}_landmarks_world.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


def _scaled_fit_target_points(
    *,
    mano_points: np.ndarray,
    mano_hand_pose: np.ndarray,
    mano_global_orient: np.ndarray,
    init_robot_global_orient: np.ndarray | None,
    robot_model: RobotHandModel,
) -> np.ndarray:
    """Reproduce the finger-length scaling used by MANO-to-robot fitting."""
    joint_seed_fn = robot_model.spec.mano_to_joint_seed
    if joint_seed_fn is None:
        raise ValueError("robot hand spec does not provide a MANO joint seed")
    joint_seed = joint_seed_fn(
        mano_hand_pose.reshape(1, 45), list(robot_model.joint_names)
    )
    orient_seed = (
        mano_global_orient
        if init_robot_global_orient is None
        else init_robot_global_orient
    )
    device = robot_model.joint_limits.lower.device
    with torch.no_grad():
        seed_points = robot_model.landmarks(
            trans=torch.zeros((1, 3), dtype=torch.float32, device=device),
            global_orient=torch.as_tensor(
                orient_seed, dtype=torch.float32, device=device
            ).reshape(1, 3),
            joints=torch.as_tensor(
                joint_seed, dtype=torch.float32, device=device
            ),
        )[0].cpu().numpy()
    scaled = np.asarray(mano_points, dtype=np.float32).copy()
    index_by_name = {name: index for index, name in enumerate(robot_model.spec.landmark_names)}
    for finger in robot_model.spec.finger_names:
        middle, distal, tip = (
            index_by_name[f"{finger}_middle"],
            index_by_name[f"{finger}_distal"],
            index_by_name[f"{finger}_tip"],
        )
        mano_length = np.linalg.norm(mano_points[tip] - mano_points[middle])
        robot_length = np.linalg.norm(seed_points[tip] - seed_points[middle])
        ratio = robot_length / mano_length
        for index in (distal, tip):
            scaled[index] = mano_points[middle] + ratio * (
                mano_points[index] - mano_points[middle]
            )
    return scaled


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


if __name__ == "__main__":
    main()
