from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grasp_generator.datasets.ply import write_colored_point_cloud_ply
from grasp_generator.retargeting.mano_landmarks import (
    MANO_LANDMARK_NAMES,
    select_mano_landmarks,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.retargeting.robot_hand_model import RobotHandModel
from grasp_generator.retargeting.sharpa import create_sharpa_wave_right_spec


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
        "--mano-root", type=Path, default=Path("data/HandsAndObejects/mano")
    )
    parser.add_argument("--device", default="auto")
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

    robot_data = summary["retarget_seed"]
    device = _resolve_device(args.device)
    robot_model = RobotHandModel(create_sharpa_wave_right_spec()).to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        robot_points = robot_model.landmarks(
            trans=torch.as_tensor(robot_data["robot_trans"], device=device).reshape(1, 3),
            global_orient=torch.as_tensor(
                robot_data["robot_global_orient"], device=device
            ).reshape(1, 3),
            joints=torch.as_tensor(robot_data["robot_joints"], device=device).reshape(1, -1),
        )[0].cpu().numpy()

    colors = np.repeat(LANDMARK_COLORS, 1, axis=0)
    write_colored_point_cloud_ply(
        args.output_dir / "mano_landmarks_world.ply", mano_points, colors
    )
    write_colored_point_cloud_ply(
        args.output_dir / "sharpa_landmarks_world.ply", robot_points, colors
    )
    write_colored_point_cloud_ply(
        args.output_dir / "mano_sharpa_landmarks_world.ply",
        np.concatenate((mano_points, robot_points), axis=0),
        np.concatenate((colors, colors), axis=0),
    )
    metadata = {
        "landmark_names": list(MANO_LANDMARK_NAMES),
        "colors_rgb_by_index": colors.tolist(),
        "mano_points_world": mano_points.tolist(),
        "sharpa_points_world": robot_points.tolist(),
    }
    (args.output_dir / "mano_sharpa_landmarks_world.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


if __name__ == "__main__":
    main()
