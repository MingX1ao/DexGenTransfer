from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.models import (
    DDPMSchedule,
    GraspGeneratorModel,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.retargeting import (
    RobotHandPrediction,
    create_robot_hand_debug_exporter,
    supported_robot_hand_debug_types,
)
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    flat_hand_mean_from_contract,
)
from grasp_generator.scripts.debug.export_grasp_generator_predictions import (
    OBJECT_COLOR,
    PRED_HAND_COLOR,
    PRED_MANO_COLOR,
    _denormalized_prediction,
    _load_checkpoint,
    _mano_translation_for_wrist_camera,
    _mano_vertices,
    _resolve_device,
    _resolve_posterior_conditioning,
    _solid_colors,
    _target_normalizer_from_checkpoint,
    _training_args_from_checkpoint,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run grasp-generator prior inference on one PLY point cloud."
    )
    parser.add_argument("point_cloud", type=Path, help="Input PLY point cloud in meters.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help=(
            "Points sampled for inference. Defaults to segmentation_point_count from "
            "the checkpoint, or 2048 when that value is absent."
        ),
    )
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--weights",
        choices=("ema", "model"),
        default="ema",
        help="Use EMA checkpoint weights when available, or raw model weights.",
    )
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
        help="auto reads the architecture setting from the checkpoint.",
    )
    parser.add_argument(
        "--mano-asset-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument(
        "--mano-betas",
        type=float,
        nargs=10,
        metavar=("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"),
        default=(0.0,) * 10,
        help="MANO shape coefficients used to export the predicted mesh.",
    )
    parser.add_argument(
        "--hand-type",
        choices=("", *supported_robot_hand_debug_types()),
        default="",
        help="Optionally retarget and export the prediction for a robot hand.",
    )
    parser.add_argument("--optimization-device", type=str, default="cpu")
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    export_prediction(build_arg_parser().parse_args())


@torch.no_grad()
def export_prediction(args: argparse.Namespace) -> dict[str, Any]:
    if int(args.diffusion_steps) <= 0:
        raise ValueError("--diffusion-steps must be positive")

    input_path = args.point_cloud.resolve()
    if input_path.suffix.lower() != ".ply":
        raise ValueError(f"point cloud must be a .ply file: {input_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"point cloud does not exist: {input_path}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"output path is not a directory: {output_dir}")
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
    else:
        output_dir.mkdir(parents=True)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    device = _resolve_device(str(args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    training_args = _training_args_from_checkpoint(checkpoint)
    target_normalizer = _target_normalizer_from_checkpoint(checkpoint)
    data_normalizer = _data_normalizer_from_checkpoint(checkpoint)

    raw_points = _read_ply_points(input_path)
    num_points = _resolve_num_points(args.num_points, training_args)
    sampled_raw_points = _resample_points(raw_points, num_points, rng=rng)
    model_points = data_normalizer.normalize_points(sampled_raw_points)
    center = _prepare_model_points(
        model_points,
        point_translation_normalization=str(
            training_args.point_translation_normalization
        ),
    )

    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    model = GraspGeneratorModel(
        posterior_conditioning=posterior_conditioning,
        posterior_points_source=posterior_points_source_from_checkpoint(checkpoint),
    ).to(device)
    _load_checkpoint(model, checkpoint, weights=str(args.weights))
    model.eval()

    schedule = DDPMSchedule.create(
        num_steps=int(args.diffusion_steps),
        device=device,
    )
    prediction = model.sample(
        torch.from_numpy(model_points).unsqueeze(0).to(device),
        diffusion_schedule=schedule,
        sample_latent=False,
    )
    wrist, global_orient, hand_pose = _denormalized_prediction(
        prediction,
        target_normalizer=target_normalizer,
    )
    wrist += center

    mano_betas = np.asarray(args.mano_betas, dtype=np.float32)
    mano_flat_hand_mean = flat_hand_mean_from_contract(checkpoint)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
            flat_hand_mean=mano_flat_hand_mean,
        )
    )
    mano_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=np.eye(4, dtype=np.float32),
        wrist_translation_camera=wrist,
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=mano_betas,
    )
    mano_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=mano_betas,
        transl=mano_translation,
    )

    input_output_path = output_dir / "input_point_cloud.ply"
    model_input_path = output_dir / "model_input_point_cloud.ply"
    mano_path = output_dir / "mano_prior.ply"
    write_point_cloud_ply(input_output_path, raw_points, rgb=OBJECT_COLOR)
    write_point_cloud_ply(model_input_path, sampled_raw_points, rgb=OBJECT_COLOR)
    write_colored_mesh_ply(
        mano_path,
        mano_vertices,
        mano_model.faces,
        _solid_colors(mano_vertices.shape[0], PRED_MANO_COLOR),
    )

    hand_metadata: dict[str, Any] = {}
    hand_exporter = create_robot_hand_debug_exporter(
        hand_type=str(args.hand_type),
        mano_root=args.mano_asset_root.resolve(),
        mano_side=str(args.mano_side),
        device=str(args.optimization_device),
        landmark_fit_steps=int(args.retarget_landmark_fit_steps),
        flat_hand_mean=mano_flat_hand_mean,
    )
    if hand_exporter is not None:
        retargeted = hand_exporter.retarget_prediction(
            prediction=RobotHandPrediction(
                global_orient=global_orient,
                hand_pose=hand_pose,
                betas=mano_betas,
                transl=mano_translation,
                color=PRED_HAND_COLOR,
            ),
            gripper_t_object=np.eye(4, dtype=np.float32),
        )
        hand_metadata = hand_exporter.export_robot_pose(
            output_dir=output_dir,
            name="prior",
            joint_names=retargeted.robot_joint_names,
            joints=retargeted.robot_joints,
            trans=retargeted.robot_trans,
            global_orient=retargeted.robot_global_orient,
            color=PRED_HAND_COLOR,
            export_gripper=False,
        )
        prefix = hand_exporter.debug_spec.metadata_prefix
        hand_metadata.update(
            {
                "hand_type": hand_exporter.debug_spec.hand_type,
                f"{prefix}_prior_fit_error": dict(retargeted.fit_error),
                f"{prefix}_joint_names": retargeted.robot_joint_names,
            }
        )

    metadata = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "input_point_cloud": input_path.as_posix(),
        "input_point_count": int(raw_points.shape[0]),
        "model_point_count": int(sampled_raw_points.shape[0]),
        "input_units": "meters",
        "coordinate_frame": "input_ply",
        "point_scale_m": float(data_normalizer.point_scale_m),
        "point_translation_normalization": str(
            training_args.point_translation_normalization
        ),
        "network_bbox_center": center.tolist(),
        "partial_points_source": str(training_args.partial_points_source),
        "posterior_conditioning": posterior_conditioning,
        "weights": str(args.weights),
        "diffusion_steps": int(args.diffusion_steps),
        "seed": int(args.seed),
        "mano_flat_hand_mean": mano_flat_hand_mean,
        "mano_betas": mano_betas.tolist(),
        "wrist_translation": wrist.tolist(),
        "mano_global_orient": global_orient.tolist(),
        "mano_hand_pose": hand_pose.tolist(),
        "mano_translation": mano_translation.tolist(),
        "input_point_cloud_ply": input_output_path.as_posix(),
        "model_input_point_cloud_ply": model_input_path.as_posix(),
        "mano_prior_ply": mano_path.as_posix(),
        **hand_metadata,
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _read_ply_points(path: Path) -> np.ndarray:
    loaded = trimesh.load(path, force="pointcloud", process=False)
    points = np.asarray(loaded.vertices, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError(f"PLY must contain at least one 3D vertex, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"PLY contains non-finite vertex coordinates: {path}")
    return points


def _resolve_num_points(requested: int | None, training_args: argparse.Namespace) -> int:
    count = (
        int(requested)
        if requested is not None
        else int(getattr(training_args, "segmentation_point_count", 2048))
    )
    if count <= 0:
        raise ValueError("--num-points must be positive")
    return count


def _resample_points(
    points: np.ndarray,
    count: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    if points.shape[0] == count:
        return np.array(points, dtype=np.float32, copy=True)
    indices = rng.choice(points.shape[0], size=count, replace=points.shape[0] < count)
    return np.asarray(points[indices], dtype=np.float32)


def _prepare_model_points(
    points: np.ndarray,
    *,
    point_translation_normalization: str,
) -> np.ndarray:
    if point_translation_normalization == "none":
        return np.zeros(3, dtype=np.float32)
    if point_translation_normalization != "object_partial_bbox":
        raise ValueError(
            "unsupported checkpoint point_translation_normalization: "
            f"{point_translation_normalization}"
        )
    center = (points.min(axis=0) + points.max(axis=0)) * np.float32(0.5)
    points -= center
    return center.astype(np.float32)


def _data_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspDataNormalizer:
    config = checkpoint.get("normalization")
    if not isinstance(config, dict):
        return GraspDataNormalizer()
    allowed = {
        "point_scale_m",
        "wrist_translation_scale_m",
        "mano_pose_scale_rad",
        "hand_joint_scale_rad",
    }
    return GraspDataNormalizer(
        **{key: float(value) for key, value in config.items() if key in allowed}
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
