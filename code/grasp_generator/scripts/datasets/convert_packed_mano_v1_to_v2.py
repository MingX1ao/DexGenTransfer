from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial.transform import Rotation
import torch
from tqdm import tqdm

from grasp_generator.datasets.paired_mano_dataset import GraspDataNormalizer
from grasp_generator.retargeting.mano_model import create_mano_model_quietly


UNCHANGED_FLOAT_KEYS = (
    "partial_points",
    "full_points",
    "mano_betas",
    "hand_target",
    "scale",
)
UNCHANGED_INT_KEYS = ("grasp_index",)
V3_FLOAT_KEYS = (
    "partial_points",
    "full_points",
    "wrist_translation",
    "mano_orient",
    "grasp_pose",
    "hand_pose",
    "mano_betas",
    "grasp_target",
    "hand_target",
    "scale",
)
V3_INT_KEYS = ("grasp_index",)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert packed MANO v1 arrays to v3 by reusing large arrays and "
            "recomputing wrist-joint translation plus gripper-frame MANO orient targets."
        )
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--copy-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="How to reuse unchanged .npy arrays. hardlink is fastest and uses no extra space.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    convert_dataset(build_arg_parser().parse_args())


def convert_dataset(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    arrays_in = input_root / "arrays"
    arrays_out = output_root / "arrays"
    arrays_out.mkdir(parents=True)

    metadata = _read_json(input_root / "dataset.json")
    if str(metadata.get("dataset_format")) != "grasp_generator_paired_mano_packed_v1":
        raise ValueError(f"expected packed v1 input, got {metadata.get('dataset_format')!r}")
    normalizer = GraspDataNormalizer(
        **{key: float(value) for key, value in dict(metadata["normalization"]).items()}
    )
    input_num_samples = int(metadata["num_samples"])
    num_samples = input_num_samples
    if args.max_samples is not None:
        num_samples = min(num_samples, int(args.max_samples))
    if num_samples <= 0:
        raise ValueError(f"input dataset has no samples: {input_root}")

    _reuse_unchanged_arrays(
        arrays_in=arrays_in,
        arrays_out=arrays_out,
        copy_mode=str(args.copy_mode),
    )
    old_wrist = np.load(arrays_in / "wrist_se3.npy", mmap_mode="r")
    mano_params_in = np.load(arrays_in / "mano_params.npy", mmap_mode="r")
    mano_betas = np.load(arrays_in / "mano_betas.npy", mmap_mode="r")
    if old_wrist.shape != (input_num_samples, 9):
        raise ValueError(f"expected wrist_se3 shape {(input_num_samples, 9)}, got {old_wrist.shape}")
    if mano_params_in.shape != (input_num_samples, 48):
        raise ValueError(
            f"expected mano_params shape {(input_num_samples, 48)}, got {mano_params_in.shape}"
        )

    wrist_translation = open_memmap(
        arrays_out / "wrist_translation.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, 3),
    )
    mano_orient = open_memmap(
        arrays_out / "mano_orient.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, 3),
    )
    grasp_pose = open_memmap(
        arrays_out / "grasp_pose.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, 6),
    )
    hand_pose = open_memmap(
        arrays_out / "hand_pose.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, 45),
    )
    grasp_target = open_memmap(
        arrays_out / "grasp_target.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, 51),
    )

    device = _resolve_device(str(args.device))
    mano_model = create_mano_model_quietly(
        model_path=(args.mano_asset_root.resolve() / "models").as_posix(),
        is_rhand=str(args.mano_side) == "right",
        use_pca=False,
        flat_hand_mean=False,
        batch_size=int(args.batch_size),
    ).to(device)
    mano_model.eval()

    iterator = range(0, num_samples, int(args.batch_size))
    for start in tqdm(iterator, desc="convert wrist targets", disable=bool(args.no_progress)):
        end = min(num_samples, start + int(args.batch_size))
        old_wrist_raw = np.asarray(old_wrist[start:end], dtype=np.float32).copy()
        old_wrist_raw[:, :3] *= np.float32(normalizer.wrist_translation_scale_m)
        mano_pose_raw = normalizer.denormalize_mano_pose(
            np.asarray(mano_params_in[start:end], dtype=np.float32)
        ).copy()
        betas = np.asarray(mano_betas[start:end], dtype=np.float32).copy()
        offset_object = _mano_wrist_offset_object(
            mano_model=mano_model,
            global_orient=mano_pose_raw[:, :3],
            hand_pose=mano_pose_raw[:, 3:],
            betas=betas,
            device=device,
        )
        gripper_r_mano = _rotation_from_rot6d_batch(old_wrist_raw[:, 3:])
        object_r_mano = _rotation_from_rotvec_batch(mano_pose_raw[:, :3])
        gripper_r_object = np.matmul(gripper_r_mano, np.swapaxes(object_r_mano, 1, 2))
        wrist_raw = old_wrist_raw[:, :3] + np.einsum(
            "bij,bj->bi",
            gripper_r_object,
            offset_object,
        ).astype(np.float32)
        wrist_norm = (wrist_raw / np.float32(normalizer.wrist_translation_scale_m)).astype(
            np.float32
        )
        mano_orient_raw = Rotation.from_matrix(gripper_r_mano).as_rotvec().astype(np.float32)
        mano_orient_norm = normalizer.normalize_mano_pose(mano_orient_raw).astype(np.float32)
        hand_pose_norm = np.asarray(mano_params_in[start:end, 3:], dtype=np.float32)
        wrist_translation[start:end] = wrist_norm
        mano_orient[start:end] = mano_orient_norm
        grasp_pose[start:end, :3] = wrist_norm
        grasp_pose[start:end, 3:] = mano_orient_norm
        hand_pose[start:end] = hand_pose_norm
        grasp_target[start:end, :6] = grasp_pose[start:end]
        grasp_target[start:end, 6:] = hand_pose_norm

    wrist_translation.flush()
    mano_orient.flush()
    grasp_pose.flush()
    hand_pose.flush()
    grasp_target.flush()
    _reuse_metadata(input_root=input_root, output_root=output_root, copy_mode=str(args.copy_mode))
    output_metadata = {
        **metadata,
        "dataset_format": "grasp_generator_paired_mano_packed_v3",
        "target_schema": "grasp_pose_6d_gripper_wrist_translation_plus_mano_orient_and_hand_pose_45d",
        "converted_from": input_root.as_posix(),
        "num_samples": num_samples,
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": str(args.mano_side),
        "float_keys": list(V3_FLOAT_KEYS),
        "int_keys": list(V3_INT_KEYS),
    }
    _write_json(output_root / "dataset.json", output_metadata)
    return output_metadata


@torch.no_grad()
def _mano_wrist_offset_object(
    *,
    mano_model: Any,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    batch_size = int(global_orient.shape[0])
    output = mano_model(
        global_orient=torch.as_tensor(global_orient, dtype=torch.float32, device=device),
        hand_pose=torch.as_tensor(hand_pose, dtype=torch.float32, device=device),
        betas=torch.as_tensor(betas, dtype=torch.float32, device=device),
        transl=torch.zeros((batch_size, 3), dtype=torch.float32, device=device),
    )
    return output.joints[:, 0].detach().cpu().numpy().astype(np.float32)


def _reuse_unchanged_arrays(*, arrays_in: Path, arrays_out: Path, copy_mode: str) -> None:
    for key in UNCHANGED_FLOAT_KEYS + UNCHANGED_INT_KEYS:
        _reuse_file(
            arrays_in / f"{key}.npy",
            arrays_out / f"{key}.npy",
            copy_mode=copy_mode,
        )


def _reuse_metadata(*, input_root: Path, output_root: Path, copy_mode: str) -> None:
    metadata_path = input_root / "metadata.jsonl"
    if metadata_path.is_file():
        _reuse_file(metadata_path, output_root / "metadata.jsonl", copy_mode=copy_mode)


def _reuse_file(src: Path, dst: Path, *, copy_mode: str) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    if copy_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _rotation_from_rot6d_batch(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32).reshape(-1, 6)
    a1 = rot6d[:, :3]
    a2 = rot6d[:, 3:]
    b1 = _normalize(a1)
    b2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = _normalize(b2)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=2).astype(np.float32)


def _rotation_from_rotvec_batch(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float32).reshape(-1, 3)
    angles = np.linalg.norm(rotvec, axis=1, keepdims=True)
    axes = rotvec / np.maximum(angles, 1e-8)
    x = axes[:, 0]
    y = axes[:, 1]
    z = axes[:, 2]
    zeros = np.zeros_like(x)
    k = np.stack(
        [
            np.stack([zeros, -z, y], axis=1),
            np.stack([z, zeros, -x], axis=1),
            np.stack([-y, x, zeros], axis=1),
        ],
        axis=1,
    )
    eye = np.eye(3, dtype=np.float32)[None, :, :]
    sin = np.sin(angles).reshape(-1, 1, 1)
    cos = np.cos(angles).reshape(-1, 1, 1)
    return (eye + sin * k + (1.0 - cos) * np.matmul(k, k)).astype(np.float32)


def _normalize(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if not args.input_root.is_dir():
        raise FileNotFoundError(f"input root does not exist: {args.input_root}")
    mano_model = args.mano_asset_root / "models" / f"MANO_{str(args.mano_side).upper()}.pkl"
    if not mano_model.is_file():
        raise FileNotFoundError(f"missing MANO model: {mano_model}")


if __name__ == "__main__":
    main()
