from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from grasp_generator.datasets import DexGraspNetManoPairedDataset
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.models import DDPMSchedule, GraspGeneratorModel
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


OBJECT_COLOR = (180, 180, 180)
GT_MANO_COLOR = (80, 170, 255)
PRED_MANO_COLOR = (255, 130, 80)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export grasp-generator prediction PLYs for validation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--partial-root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--mano-root", type=Path, required=True)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--weights",
        choices=("ema", "model"),
        default="ema",
        help="Use EMA checkpoint weights when available, or raw model weights.",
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
    dataset = DexGraspNetManoPairedDataset(
        partial_root=args.partial_root,
        full_root=args.full_root,
        mano_root=args.mano_root,
        validate_sample_paths=False,
    )
    model = GraspGeneratorModel().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    _load_checkpoint(model, checkpoint, weights=args.weights)
    model.eval()
    diffusion_schedule = DDPMSchedule.create(num_steps=int(args.diffusion_steps), device=device)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=args.mano_side,
        )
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
                normalizer=dataset.normalizer,
                output_dir=output_dir / _sample_dir_name(index, sample),
                device=device,
            )
        )

    summary = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "partial_root": args.partial_root.resolve().as_posix(),
        "full_root": args.full_root.resolve().as_posix(),
        "mano_root": args.mano_root.resolve().as_posix(),
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": args.mano_side,
        "output_dir": output_dir.as_posix(),
        "start_index": int(args.start_index),
        "max_samples": int(args.max_samples),
        "diffusion_steps": int(args.diffusion_steps),
        "weights": args.weights,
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
    normalizer: Any,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    partial_points = sample["partial_points"].unsqueeze(0).to(device)
    prediction = model.sample(partial_points, diffusion_schedule=diffusion_schedule)
    pred_wrist = prediction.wrist_se3[0].detach().cpu().numpy().astype(np.float32)
    pred_mano_pose = prediction.mano_params[0].detach().cpu().numpy().astype(np.float32)
    pred_wrist_raw = normalizer.denormalize_wrist_se3(pred_wrist)
    pred_mano_pose_raw = normalizer.denormalize_mano_pose(pred_mano_pose)

    gt_mano_pose_raw = sample["mano_params_raw"].detach().cpu().numpy().astype(np.float32)
    gt_wrist_raw = sample["wrist_se3_raw"].detach().cpu().numpy().astype(np.float32)
    mano_betas = sample["mano_betas"].detach().cpu().numpy().astype(np.float32)

    with np.load(str(sample["source_sample_path"]), allow_pickle=False) as source_sample:
        object_t_gripper = np.asarray(source_sample["object_T_gripper"], dtype=np.float32)
        partial_points_object = np.asarray(source_sample["partial_points_object"], dtype=np.float32)
    gripper_t_object = _invert_transform(object_t_gripper)
    partial_points_gripper = sample["partial_points_raw"].detach().cpu().numpy().astype(np.float32)
    full_points_gripper = sample["full_points_raw"].detach().cpu().numpy().astype(np.float32)
    full_points_object = _transform_points(object_t_gripper, full_points_gripper)

    gt_object_t_mano = object_t_gripper @ _transform_from_translation_rot6d(gt_wrist_raw)
    pred_object_t_mano = object_t_gripper @ _transform_from_translation_rot6d(pred_wrist_raw)
    gt_global_orient, gt_translation = _mano_pose_from_object_transform(gt_object_t_mano)
    pred_global_orient, pred_translation = _mano_pose_from_object_transform(pred_object_t_mano)

    gt_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=gt_global_orient,
        hand_pose=gt_mano_pose_raw[3:],
        betas=mano_betas,
        transl=gt_translation,
    )
    pred_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=pred_global_orient,
        hand_pose=pred_mano_pose_raw[3:],
        betas=mano_betas,
        transl=pred_translation,
    )
    gt_vertices_gripper = _transform_points(gripper_t_object, gt_vertices)
    pred_vertices_gripper = _transform_points(gripper_t_object, pred_vertices)

    partial_gripper_path = output_dir / "object_partial_points_gripper.ply"
    full_gripper_path = output_dir / "object_full_points_gripper.ply"
    partial_object_path = output_dir / "object_partial_points_object.ply"
    full_object_path = output_dir / "object_full_points_object.ply"
    gt_gripper_path = output_dir / "mano_gt_gripper.ply"
    pred_gripper_path = output_dir / "mano_pred_gripper.ply"
    gt_object_path = output_dir / "mano_gt_object.ply"
    pred_object_path = output_dir / "mano_pred_object.ply"
    write_point_cloud_ply(partial_gripper_path, partial_points_gripper, rgb=OBJECT_COLOR)
    write_point_cloud_ply(full_gripper_path, full_points_gripper, rgb=OBJECT_COLOR)
    write_point_cloud_ply(partial_object_path, partial_points_object, rgb=OBJECT_COLOR)
    write_point_cloud_ply(full_object_path, full_points_object, rgb=OBJECT_COLOR)
    write_colored_mesh_ply(
        gt_gripper_path,
        gt_vertices_gripper,
        mano_model.faces,
        _solid_colors(gt_vertices_gripper.shape[0], GT_MANO_COLOR),
    )
    write_colored_mesh_ply(
        pred_gripper_path,
        pred_vertices_gripper,
        mano_model.faces,
        _solid_colors(pred_vertices_gripper.shape[0], PRED_MANO_COLOR),
    )
    write_colored_mesh_ply(
        gt_object_path,
        gt_vertices,
        mano_model.faces,
        _solid_colors(gt_vertices.shape[0], GT_MANO_COLOR),
    )
    write_colored_mesh_ply(
        pred_object_path,
        pred_vertices,
        mano_model.faces,
        _solid_colors(pred_vertices.shape[0], PRED_MANO_COLOR),
    )

    metadata = {
        "sample_index": int(sample_index),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "source_sample_path": str(sample["source_sample_path"]),
        "full_sample_path": str(sample["full_sample_path"]),
        "mano_sample_path": str(sample["mano_sample_path"]),
        "frame_contract": (
            "Training uses partial_points/full_points in the gripper frame. "
            "MANO samples are stored in the object frame; wrist_se3 is the "
            "gripper_T_mano_root target."
        ),
        "object_partial_points_gripper_ply": partial_gripper_path.as_posix(),
        "object_full_points_gripper_ply": full_gripper_path.as_posix(),
        "mano_gt_gripper_ply": gt_gripper_path.as_posix(),
        "mano_pred_gripper_ply": pred_gripper_path.as_posix(),
        "object_partial_points_object_ply": partial_object_path.as_posix(),
        "object_full_points_object_ply": full_object_path.as_posix(),
        "mano_gt_object_ply": gt_object_path.as_posix(),
        "mano_pred_object_ply": pred_object_path.as_posix(),
        "gt_wrist_se3_gripper_raw": gt_wrist_raw.tolist(),
        "pred_wrist_se3_gripper_raw": pred_wrist_raw.tolist(),
        "gt_mano_global_orient_object": gt_global_orient.tolist(),
        "pred_mano_global_orient_object": pred_global_orient.tolist(),
        "gt_mano_translation_object": gt_translation.tolist(),
        "pred_mano_translation_object": pred_translation.tolist(),
        "gt_mano_translation_gripper": gt_wrist_raw[:3].tolist(),
        "pred_mano_translation_gripper": pred_wrist_raw[:3].tolist(),
        "pred_wrist_translation_error_m": float(
            np.linalg.norm(pred_wrist_raw[:3] - gt_wrist_raw[:3])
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


def _transform_from_translation_rot6d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(9)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = values[:3]
    transform[:3, :3] = _rotation_from_rot6d(values[3:])
    return transform


def _rotation_from_rot6d(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32).reshape(6)
    a1 = rot6d[:3]
    a2 = rot6d[3:]
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1).astype(np.float32)


def _mano_pose_from_object_transform(transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    global_orient = Rotation.from_matrix(transform[:3, :3]).as_rotvec().astype(np.float32)
    translation = transform[:3, 3].astype(np.float32)
    return global_orient, translation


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


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"--checkpoint does not exist: {args.checkpoint}")
    if not args.partial_root.is_dir():
        raise FileNotFoundError(f"--partial-root does not exist: {args.partial_root}")
    if not args.full_root.is_dir():
        raise FileNotFoundError(f"--full-root does not exist: {args.full_root}")
    if not args.mano_root.is_dir():
        raise FileNotFoundError(f"--mano-root does not exist: {args.mano_root}")
    if not args.mano_asset_root.is_dir():
        raise FileNotFoundError(f"--mano-asset-root does not exist: {args.mano_asset_root}")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
