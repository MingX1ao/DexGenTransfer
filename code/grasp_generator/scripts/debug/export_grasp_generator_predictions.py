from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, GraspTargetNormalizer
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.models import DDPMSchedule, GraspGeneratorModel
from grasp_generator.retargeting import (
    RobotHandDebugExporter,
    RobotHandPrediction,
    create_robot_hand_debug_exporter,
    supported_robot_hand_debug_types,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.scripts.train.train_grasp_generator import (
    apply_partial_points_source,
    apply_point_translation_normalization,
)


OBJECT_COLOR = (180, 180, 180)
GT_MANO_COLOR = (80, 170, 255)
PRED_MANO_COLOR = (255, 130, 80)
POSTERIOR_MANO_COLOR = (120, 220, 120)
PRED_SHARPA_COLOR = (230, 90, 45)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export grasp-generator prediction PLYs for validation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="val",
        help="Packed dataset split to export. Defaults to val.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--hand-type",
        choices=("", *supported_robot_hand_debug_types()),
        default="",
        help="Optional robot hand retargeting export.",
    )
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
        help="Model posterior conditioning. auto reads it from the checkpoint args.",
    )
    parser.add_argument(
        "--retarget-landmark-fit-steps",
        type=int,
        default=50,
        help=(
            "Landmark fitting steps for optional robot-hand retargeting export. "
            "Use 0 only for seed-mapping diagnostics."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_predictions(build_arg_parser().parse_args())


@torch.no_grad()
def export_predictions(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    device = _resolve_device(args.device)
    dataset = PackedDexGraspNetManoDataset(
        args.packed_root,
        include_metadata=True,
        include_debug_fields=True,
        split=args.split,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    training_args = _training_args_from_checkpoint(checkpoint)
    target_normalizer = _target_normalizer_from_checkpoint(checkpoint)
    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    model = GraspGeneratorModel(
        posterior_conditioning=posterior_conditioning,
    ).to(device)
    _load_checkpoint(model, checkpoint, weights=args.weights)
    model.eval()
    diffusion_schedule = DDPMSchedule.create(num_steps=int(args.diffusion_steps), device=device)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=args.mano_side,
        )
    )
    hand_exporter = create_robot_hand_debug_exporter(
        hand_type=str(args.hand_type),
        mano_root=args.mano_asset_root.resolve(),
        mano_side=args.mano_side,
        device=args.device,
        landmark_fit_steps=int(args.retarget_landmark_fit_steps),
    )

    selected = _select_indices(
        len(dataset),
        start_index=int(args.start_index),
        max_samples=int(args.max_samples),
    )
    records = []
    iterator = tqdm(selected, desc="prediction exports", unit="sample", disable=args.no_progress)
    for index in iterator:
        sample = dataset[index]
        records.append(
            _export_one_sample(
                sample=sample,
                sample_index=index,
                model=model,
                diffusion_schedule=diffusion_schedule,
                mano_model=mano_model,
                target_normalizer=target_normalizer,
                training_args=training_args,
                output_dir=output_dir / _sample_dir_name(index, sample),
                device=device,
                hand_exporter=hand_exporter,
            )
        )

    summary = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "packed_root": args.packed_root.resolve().as_posix(),
        "split": args.split,
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": args.mano_side,
        "output_dir": output_dir.as_posix(),
        "start_index": int(args.start_index),
        "start_index_note": "Index is relative to the selected packed split.",
        "max_samples": int(args.max_samples),
        "diffusion_steps": int(args.diffusion_steps),
        "hand_type": str(args.hand_type),
        "weights": args.weights,
        "posterior_conditioning": posterior_conditioning,
        "partial_points_source": training_args.partial_points_source,
        "point_translation_normalization": training_args.point_translation_normalization,
        "retarget_landmark_fit_steps": int(args.retarget_landmark_fit_steps),
        "seed": int(args.seed),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", summary)
    return summary


def _export_one_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    model: GraspGeneratorModel,
    diffusion_schedule: DDPMSchedule,
    mano_model: ManoModel,
    target_normalizer: GraspTargetNormalizer,
    training_args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
    hand_exporter: RobotHandDebugExporter | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    batch = {
        key: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    apply_partial_points_source(batch, args=training_args)
    apply_point_translation_normalization(batch, args=training_args)
    partial_points = batch["partial_points"]
    full_points = batch["full_points"]
    grasp_target = batch["grasp_target"]
    normalized_grasp_target = target_normalizer.normalize_tensor(grasp_target)
    prior_prediction = model.sample(
        partial_points,
        diffusion_schedule=diffusion_schedule,
        sample_latent=False,
    )
    posterior_prediction = model.sample_posterior(
        partial_points,
        full_points,
        normalized_grasp_target,
        diffusion_schedule=diffusion_schedule,
        sample_latent=False,
    )
    prior_wrist_raw, prior_orient_raw, prior_hand_pose_raw = _denormalized_prediction(
        prior_prediction,
        target_normalizer=target_normalizer,
    )
    posterior_wrist_raw, posterior_orient_raw, posterior_hand_pose_raw = _denormalized_prediction(
        posterior_prediction,
        target_normalizer=target_normalizer,
    )

    object_center_camera = (
        batch.get("object_center_camera", torch.zeros_like(batch["wrist_translation"]))[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    prior_wrist_raw += object_center_camera
    posterior_wrist_raw += object_center_camera
    gt_wrist_raw = (
        batch["wrist_translation"][0].detach().cpu().numpy().astype(np.float32)
        + object_center_camera
    )
    gt_orient_raw = sample["mano_orient_raw"].detach().cpu().numpy().astype(np.float32)
    gt_hand_pose_raw = sample["hand_pose_raw"].detach().cpu().numpy().astype(np.float32)
    mano_betas = sample["mano_betas"].detach().cpu().numpy().astype(np.float32)

    object_t_camera = sample["object_T_camera"].detach().cpu().numpy().astype(np.float32)
    camera_t_object = _invert_transform(object_t_camera)
    partial_points_camera = (
        sample["object_partial_points_camera"].detach().cpu().numpy().astype(np.float32)
    )
    partial_points_object = _transform_points(object_t_camera, partial_points_camera)
    full_points_camera = sample["full_points_raw"].detach().cpu().numpy().astype(np.float32)
    full_points_object = sample["full_points_object"].detach().cpu().numpy().astype(np.float32)

    gt_global_orient = _mano_orient_camera_to_object(
        object_t_camera,
        gt_orient_raw,
    )
    prior_global_orient = _mano_orient_camera_to_object(
        object_t_camera,
        prior_orient_raw,
    )
    posterior_global_orient = _mano_orient_camera_to_object(
        object_t_camera,
        posterior_orient_raw,
    )
    gt_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=object_t_camera,
        wrist_translation_camera=gt_wrist_raw,
        global_orient=gt_global_orient,
        hand_pose=gt_hand_pose_raw,
        betas=mano_betas,
    )
    prior_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=object_t_camera,
        wrist_translation_camera=prior_wrist_raw,
        global_orient=prior_global_orient,
        hand_pose=prior_hand_pose_raw,
        betas=mano_betas,
    )
    posterior_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=object_t_camera,
        wrist_translation_camera=posterior_wrist_raw,
        global_orient=posterior_global_orient,
        hand_pose=posterior_hand_pose_raw,
        betas=mano_betas,
    )

    gt_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=gt_global_orient,
        hand_pose=gt_hand_pose_raw,
        betas=mano_betas,
        transl=gt_translation,
    )
    prior_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=prior_global_orient,
        hand_pose=prior_hand_pose_raw,
        betas=mano_betas,
        transl=prior_translation,
    )
    posterior_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=posterior_global_orient,
        hand_pose=posterior_hand_pose_raw,
        betas=mano_betas,
        transl=posterior_translation,
    )
    gt_vertices_camera = _transform_points(camera_t_object, gt_vertices)
    prior_vertices_camera = _transform_points(camera_t_object, prior_vertices)
    posterior_vertices_camera = _transform_points(camera_t_object, posterior_vertices)

    partial_camera_path = output_dir / "object_partial_points_camera.ply"
    full_camera_path = output_dir / "object_full_points_camera.ply"
    partial_object_path = output_dir / "object_partial_points_object.ply"
    full_object_path = output_dir / "object_full_points_object.ply"
    gt_camera_path = output_dir / "mano_gt_camera.ply"
    prior_camera_path = output_dir / "mano_prior_camera.ply"
    posterior_camera_path = output_dir / "mano_posterior_camera.ply"
    gt_object_path = output_dir / "mano_gt_object.ply"
    prior_object_path = output_dir / "mano_prior_object.ply"
    posterior_object_path = output_dir / "mano_posterior_object.ply"
    write_point_cloud_ply(partial_camera_path, partial_points_camera, rgb=OBJECT_COLOR)
    write_point_cloud_ply(full_camera_path, full_points_camera, rgb=OBJECT_COLOR)
    write_point_cloud_ply(partial_object_path, partial_points_object, rgb=OBJECT_COLOR)
    write_point_cloud_ply(full_object_path, full_points_object, rgb=OBJECT_COLOR)
    write_colored_mesh_ply(
        gt_camera_path,
        gt_vertices_camera,
        mano_model.faces,
        _solid_colors(gt_vertices_camera.shape[0], GT_MANO_COLOR),
    )
    write_colored_mesh_ply(
        prior_camera_path,
        prior_vertices_camera,
        mano_model.faces,
        _solid_colors(prior_vertices_camera.shape[0], PRED_MANO_COLOR),
    )
    write_colored_mesh_ply(
        posterior_camera_path,
        posterior_vertices_camera,
        mano_model.faces,
        _solid_colors(posterior_vertices_camera.shape[0], POSTERIOR_MANO_COLOR),
    )
    write_colored_mesh_ply(
        gt_object_path,
        gt_vertices,
        mano_model.faces,
        _solid_colors(gt_vertices.shape[0], GT_MANO_COLOR),
    )
    write_colored_mesh_ply(
        prior_object_path,
        prior_vertices,
        mano_model.faces,
        _solid_colors(prior_vertices.shape[0], PRED_MANO_COLOR),
    )
    write_colored_mesh_ply(
        posterior_object_path,
        posterior_vertices,
        mano_model.faces,
        _solid_colors(posterior_vertices.shape[0], POSTERIOR_MANO_COLOR),
    )
    hand_metadata: dict[str, Any] = {}
    if hand_exporter is not None:
        hand_metadata = hand_exporter.export_predictions(
            output_dir=output_dir,
            gripper_t_object=camera_t_object,
            predictions={
                "prior": RobotHandPrediction(
                    global_orient=prior_global_orient,
                    hand_pose=prior_hand_pose_raw,
                    betas=mano_betas,
                    transl=prior_translation,
                    color=PRED_SHARPA_COLOR,
                ),
            },
        )

    metadata = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample["dataset_index"]),
        "split": str(sample.get("split", "")),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "frame_contract": (
            "Training uses partial_points/full_points in the camera frame; "
            "object_partial_center_camera is subtracted before inference and restored "
            "on predicted wrist translations before export; object_T_camera then maps "
            "the camera frame into the object frame."
        ),
        "object_partial_center_camera": object_center_camera.tolist(),
        "object_partial_points_camera_ply": partial_camera_path.as_posix(),
        "object_full_points_camera_ply": full_camera_path.as_posix(),
        "mano_gt_camera_ply": gt_camera_path.as_posix(),
        "mano_prior_camera_ply": prior_camera_path.as_posix(),
        "mano_posterior_camera_ply": posterior_camera_path.as_posix(),
        "object_partial_points_object_ply": partial_object_path.as_posix(),
        "object_full_points_object_ply": full_object_path.as_posix(),
        "mano_gt_object_ply": gt_object_path.as_posix(),
        "mano_prior_object_ply": prior_object_path.as_posix(),
        "mano_posterior_object_ply": posterior_object_path.as_posix(),
        **hand_metadata,
        "gt_wrist_translation_camera_raw": gt_wrist_raw.tolist(),
        "prior_wrist_translation_camera_raw": prior_wrist_raw.tolist(),
        "posterior_wrist_translation_camera_raw": posterior_wrist_raw.tolist(),
        "gt_mano_global_orient_object": gt_global_orient.tolist(),
        "prior_mano_global_orient_object": prior_global_orient.tolist(),
        "posterior_mano_global_orient_object": posterior_global_orient.tolist(),
        "gt_mano_translation_object": gt_translation.tolist(),
        "prior_mano_translation_object": prior_translation.tolist(),
        "posterior_mano_translation_object": posterior_translation.tolist(),
        "gt_mano_translation_camera": gt_wrist_raw[:3].tolist(),
        "prior_mano_translation_camera": prior_wrist_raw[:3].tolist(),
        "posterior_mano_translation_camera": posterior_wrist_raw[:3].tolist(),
        "camera_offset_m": float(_sample_numpy(sample, "camera_offset_m")),
        "view_jitter_rotvec": _sample_numpy(sample, "view_jitter_rotvec").astype(float).tolist(),
        "prior_metrics": _prediction_metrics(
            wrist_raw=prior_wrist_raw,
            mano_orient_raw=prior_orient_raw,
            hand_pose_raw=prior_hand_pose_raw,
            gt_wrist_raw=gt_wrist_raw,
            gt_mano_orient_raw=gt_orient_raw,
            gt_hand_pose_raw=gt_hand_pose_raw,
        ),
        "posterior_metrics": _prediction_metrics(
            wrist_raw=posterior_wrist_raw,
            mano_orient_raw=posterior_orient_raw,
            hand_pose_raw=posterior_hand_pose_raw,
            gt_wrist_raw=gt_wrist_raw,
            gt_mano_orient_raw=gt_orient_raw,
            gt_hand_pose_raw=gt_hand_pose_raw,
        ),
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _load_checkpoint(
    model: GraspGeneratorModel,
    checkpoint: dict[str, Any],
    *,
    weights: str,
) -> None:
    if weights == "ema" and "ema_state_dict" in checkpoint:
        state = dict(checkpoint["model_state_dict"])
        state.update(dict(checkpoint["ema_state_dict"]["shadow"]))
        model.load_state_dict(state)
        return
    model.load_state_dict(checkpoint["model_state_dict"])


def _resolve_posterior_conditioning(
    checkpoint: dict[str, Any],
    *,
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    checkpoint_args = checkpoint.get("args", {})
    if isinstance(checkpoint_args, dict):
        value = checkpoint_args.get("posterior_conditioning", "target_film")
        if value in ("target_film", "full_feature_only"):
            return str(value)
    return "target_film"


def _training_args_from_checkpoint(checkpoint: dict[str, Any]) -> argparse.Namespace:
    checkpoint_args = checkpoint.get("args")
    if not isinstance(checkpoint_args, dict):
        raise KeyError("checkpoint does not contain training args")
    required = ("partial_points_source", "point_translation_normalization")
    missing = [key for key in required if key not in checkpoint_args]
    if missing:
        raise KeyError(f"checkpoint training args missing: {', '.join(missing)}")
    return argparse.Namespace(**checkpoint_args)


def _target_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspTargetNormalizer:
    target_config = checkpoint.get("target_normalization")
    if isinstance(target_config, dict):
        return GraspTargetNormalizer.from_config(target_config)
    data_config = checkpoint.get("normalization")
    if isinstance(data_config, dict):
        return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer(**data_config))
    return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer())


def _denormalized_prediction(
    prediction: Any,
    *,
    target_normalizer: GraspTargetNormalizer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wrist = prediction.wrist_translation[0].detach().cpu().numpy().astype(np.float32)
    mano_orient = prediction.mano_orient[0].detach().cpu().numpy().astype(np.float32)
    hand_pose = prediction.hand_pose[0].detach().cpu().numpy().astype(np.float32)
    return (
        target_normalizer.denormalize_wrist_translation(wrist),
        target_normalizer.denormalize_mano_orient(mano_orient),
        target_normalizer.denormalize_hand_pose(hand_pose),
    )


def _prediction_metrics(
    *,
    wrist_raw: np.ndarray,
    mano_orient_raw: np.ndarray,
    hand_pose_raw: np.ndarray,
    gt_wrist_raw: np.ndarray,
    gt_mano_orient_raw: np.ndarray,
    gt_hand_pose_raw: np.ndarray,
) -> dict[str, float]:
    wrist_raw = np.asarray(wrist_raw, dtype=np.float32).reshape(3)
    mano_orient_raw = np.asarray(mano_orient_raw, dtype=np.float32).reshape(3)
    hand_pose_raw = np.asarray(hand_pose_raw, dtype=np.float32).reshape(45)
    gt_wrist_raw = np.asarray(gt_wrist_raw, dtype=np.float32).reshape(3)
    gt_mano_orient_raw = np.asarray(gt_mano_orient_raw, dtype=np.float32).reshape(3)
    gt_hand_pose_raw = np.asarray(gt_hand_pose_raw, dtype=np.float32).reshape(45)
    mano_orient_error = mano_orient_raw - gt_mano_orient_raw
    hand_pose_error = hand_pose_raw - gt_hand_pose_raw
    return {
        "wrist_mse": float(np.mean(np.square(wrist_raw - gt_wrist_raw))),
        "wrist_translation_error_m": float(np.linalg.norm(wrist_raw[:3] - gt_wrist_raw[:3])),
        "mano_orient_rmse_rad": float(np.sqrt(np.mean(np.square(mano_orient_error)))),
        "mano_orient_rmse_deg": float(
            np.rad2deg(np.sqrt(np.mean(np.square(mano_orient_error))))
        ),
        "hand_pose_rmse_rad": float(np.sqrt(np.mean(np.square(hand_pose_error)))),
        "hand_pose_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(np.square(hand_pose_error))))),
    }


def _mano_translation_for_wrist_camera(
    *,
    mano_model: ManoModel,
    object_t_camera: np.ndarray,
    wrist_translation_camera: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    wrist_translation_object = _transform_points(
        object_t_camera,
        np.asarray(wrist_translation_camera, dtype=np.float32).reshape(1, 3),
    ).reshape(3)
    zero_translation = np.zeros(3, dtype=np.float32)
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=zero_translation,
    )
    wrist_at_zero = np.asarray(zero_output["joints"][0, 0], dtype=np.float32).reshape(3)
    return (wrist_translation_object - wrist_at_zero).astype(np.float32)


def _mano_orient_camera_to_object(
    object_t_camera: np.ndarray,
    mano_orient_camera: np.ndarray,
) -> np.ndarray:
    object_t_camera = np.asarray(object_t_camera, dtype=np.float32).reshape(4, 4)
    object_r_camera = object_t_camera[:3, :3]
    camera_r_mano = Rotation.from_rotvec(
        np.asarray(mano_orient_camera, dtype=np.float32).reshape(3)
    ).as_matrix()
    object_r_mano = object_r_camera @ camera_r_mano
    return Rotation.from_matrix(object_r_mano).as_rotvec().astype(np.float32)


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _mano_vertices(
    *,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
) -> np.ndarray:
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    return output["vertices"][0].astype(np.float32)


def _select_indices(
    dataset_size: int,
    *,
    start_index: int,
    max_samples: int,
) -> list[int]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if start_index >= dataset_size:
        raise IndexError(f"--start-index {start_index} out of range for {dataset_size} samples")
    end_index = min(dataset_size, start_index + max_samples)
    return list(range(start_index, end_index))


def _sample_dir_name(sample_index: int, sample: dict[str, Any]) -> str:
    object_code = str(sample["object_code"])
    grasp_index = int(sample["grasp_index"])
    return f"sample_{sample_index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _sample_numpy(sample: dict[str, Any], key: str) -> np.ndarray:
    value = sample.get(key)
    if value is None:
        value = sample.get("metadata", {}).get(key)
    if value is None:
        raise KeyError(f"packed sample does not provide required debug field: {key}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"--checkpoint does not exist: {args.checkpoint}")
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if not args.mano_asset_root.is_dir():
        raise FileNotFoundError(f"--mano-asset-root does not exist: {args.mano_asset_root}")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")
    if args.retarget_landmark_fit_steps < 0:
        raise ValueError("--retarget-landmark-fit-steps must be non-negative")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
