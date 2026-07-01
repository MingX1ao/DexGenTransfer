from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.utils.data import Dataset

from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


@dataclass(frozen=True)
class PairedManoSampleSpec:
    mano_sample_path: Path
    source_sample_path: Path
    full_sample_path: Path
    object_code: str
    grasp_index: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GraspDataNormalizer:
    """Fixed unit normalization used by the first grasp-generator baseline."""

    point_scale_m: float = 0.2
    wrist_translation_scale_m: float = 0.2
    mano_pose_scale_rad: float = float(np.pi)
    hand_joint_scale_rad: float = float(np.pi)

    def normalize_points(self, points: np.ndarray) -> np.ndarray:
        return _scale_array(points, self.point_scale_m)

    def denormalize_points(self, points: np.ndarray) -> np.ndarray:
        return _unscale_array(points, self.point_scale_m)

    def normalize_wrist_translation(self, wrist_translation: np.ndarray) -> np.ndarray:
        wrist_translation = np.asarray(wrist_translation, dtype=np.float32).reshape(3)
        return _scale_array(wrist_translation, self.wrist_translation_scale_m)

    def denormalize_wrist_translation(self, wrist_translation: np.ndarray) -> np.ndarray:
        wrist_translation = np.asarray(wrist_translation, dtype=np.float32).reshape(3)
        return _unscale_array(wrist_translation, self.wrist_translation_scale_m)

    def normalize_mano_pose(self, mano_pose: np.ndarray) -> np.ndarray:
        return _scale_array(mano_pose, self.mano_pose_scale_rad)

    def denormalize_mano_pose(self, mano_pose: np.ndarray) -> np.ndarray:
        return _unscale_array(mano_pose, self.mano_pose_scale_rad)

    def normalize_hand_target(self, hand_target: np.ndarray) -> np.ndarray:
        return _scale_array(hand_target, self.hand_joint_scale_rad)

    def denormalize_hand_target(self, hand_target: np.ndarray) -> np.ndarray:
        return _unscale_array(hand_target, self.hand_joint_scale_rad)

    def config(self) -> dict[str, float]:
        return {
            "point_scale_m": float(self.point_scale_m),
            "wrist_translation_scale_m": float(self.wrist_translation_scale_m),
            "mano_pose_scale_rad": float(self.mano_pose_scale_rad),
            "hand_joint_scale_rad": float(self.hand_joint_scale_rad),
        }


class DexGraspNetManoPairedDataset(Dataset[dict[str, Any]]):
    """Pairs DexGraspNet partial-view inputs with retargeted MANO targets."""

    def __init__(
        self,
        *,
        partial_root: str | Path,
        full_root: str | Path,
        mano_root: str | Path,
        mano_asset_root: str | Path = "data/HandsAndObejects/mano",
        mano_side: str = "right",
        max_samples: int | None = None,
        manifest_start_index: int = 0,
        manifest_rows: list[dict[str, Any]] | None = None,
        normalizer: GraspDataNormalizer | None = None,
        validate_sample_paths: bool = False,
    ) -> None:
        self.partial_root = Path(partial_root)
        self.full_root = Path(full_root)
        self.mano_root = Path(mano_root)
        self.mano_asset_root = Path(mano_asset_root)
        self.mano_side = str(mano_side)
        self.normalizer = normalizer if normalizer is not None else GraspDataNormalizer()
        self.validate_sample_paths = bool(validate_sample_paths)
        self._mano_model: ManoModel | None = None
        self._validate_roots()
        if manifest_start_index < 0:
            raise ValueError("manifest_start_index must be non-negative")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive")
        if manifest_rows is None:
            rows = _read_jsonl(
                self.mano_root / "manifest.jsonl",
                max_rows=max_samples,
                skip_rows=manifest_start_index,
            )
        else:
            if manifest_start_index != 0:
                raise ValueError("manifest_start_index cannot be combined with manifest_rows")
            rows = list(manifest_rows)
            if max_samples is not None:
                rows = rows[:max_samples]
        self.samples = [self._sample_spec_from_row(row) for row in rows]
        if not self.samples:
            raise ValueError(f"dataset has no samples: {self.mano_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.samples[index]
        if self.validate_sample_paths:
            self._validate_sample_spec(spec)
        with np.load(spec.source_sample_path, allow_pickle=False) as source_sample:
            partial_points = np.asarray(
                source_sample["partial_points_gripper"],
                dtype=np.float32,
            )
            object_t_gripper = np.asarray(source_sample["object_T_gripper"], dtype=np.float32)
            hand_target = np.asarray(source_sample["hand_joint_positions"], dtype=np.float32)
            scale = np.asarray(source_sample["scale"], dtype=np.float32)

        with np.load(spec.full_sample_path, allow_pickle=False) as full_sample:
            full_points_object = np.asarray(full_sample["object_points"], dtype=np.float32)

        with np.load(spec.mano_sample_path, allow_pickle=True) as mano_sample:
            mano_global_orient = np.asarray(
                mano_sample["mano_global_orient"],
                dtype=np.float32,
            ).reshape(3)
            mano_root_translation = np.asarray(
                mano_sample["mano_root_translation"],
                dtype=np.float32,
            ).reshape(3)
            mano_pose = np.asarray(mano_sample["mano_pose"], dtype=np.float32).reshape(48)
            mano_betas = np.asarray(mano_sample["mano_betas"], dtype=np.float32).reshape(10)
        mano_global_orient_gripper = _mano_global_orient_in_gripper_frame(
            object_t_gripper=object_t_gripper,
            mano_global_orient_object=mano_global_orient,
        )
        mano_hand_pose = mano_pose[3:].astype(np.float32)

        mano_wrist_translation_object = self._mano_wrist_translation_object(
            mano_global_orient=mano_global_orient,
            mano_hand_pose=mano_hand_pose,
            mano_betas=mano_betas,
            mano_root_translation=mano_root_translation,
        )
        wrist_translation_raw = _transform_points(
            _invert_transform(object_t_gripper),
            mano_wrist_translation_object.reshape(1, 3),
        ).reshape(3)
        full_points = _transform_points(_invert_transform(object_t_gripper), full_points_object)
        partial_points_raw = partial_points
        full_points_raw = full_points
        grasp_pose_raw = np.concatenate(
            [wrist_translation_raw, mano_global_orient_gripper],
            axis=0,
        ).astype(np.float32)
        hand_pose_raw = mano_hand_pose
        hand_target_raw = hand_target

        partial_points = self.normalizer.normalize_points(partial_points_raw)
        full_points = self.normalizer.normalize_points(full_points_raw)
        wrist_translation = self.normalizer.normalize_wrist_translation(wrist_translation_raw)
        mano_orient = self.normalizer.normalize_mano_pose(mano_global_orient_gripper)
        grasp_pose = np.concatenate([wrist_translation, mano_orient], axis=0).astype(np.float32)
        hand_pose = self.normalizer.normalize_mano_pose(hand_pose_raw)
        hand_target = self.normalizer.normalize_hand_target(hand_target_raw)
        grasp_target = np.concatenate([grasp_pose, hand_pose], axis=0).astype(np.float32)
        return {
            "partial_points": _float_tensor(partial_points),
            "full_points": _float_tensor(full_points),
            "wrist_translation": _float_tensor(wrist_translation),
            "mano_orient": _float_tensor(mano_orient),
            "grasp_pose": _float_tensor(grasp_pose),
            "hand_pose": _float_tensor(hand_pose),
            "mano_betas": _float_tensor(mano_betas),
            "grasp_target": _float_tensor(grasp_target),
            "hand_target": _float_tensor(hand_target),
            "partial_points_raw": _float_tensor(partial_points_raw),
            "full_points_raw": _float_tensor(full_points_raw),
            "wrist_translation_raw": _float_tensor(wrist_translation_raw),
            "mano_orient_raw": _float_tensor(mano_global_orient_gripper),
            "grasp_pose_raw": _float_tensor(grasp_pose_raw),
            "hand_pose_raw": _float_tensor(hand_pose_raw),
            "hand_target_raw": _float_tensor(hand_target_raw),
            "scale": _float_tensor(scale),
            "object_code": spec.object_code,
            "grasp_index": spec.grasp_index,
            "source_sample_path": spec.source_sample_path.as_posix(),
            "full_sample_path": spec.full_sample_path.as_posix(),
            "mano_sample_path": spec.mano_sample_path.as_posix(),
        }

    def _mano_wrist_translation_object(
        self,
        *,
        mano_global_orient: np.ndarray,
        mano_hand_pose: np.ndarray,
        mano_betas: np.ndarray,
        mano_root_translation: np.ndarray,
    ) -> np.ndarray:
        output = self._load_mano_model().forward(
            global_orient=mano_global_orient,
            hand_pose=mano_hand_pose,
            betas=mano_betas,
            transl=mano_root_translation,
        )
        return np.asarray(output["joints"][0, 0], dtype=np.float32).reshape(3)

    def _load_mano_model(self) -> ManoModel:
        if self._mano_model is None:
            self._mano_model = ManoModel(
                ManoModelConfig(
                    mano_root=self.mano_asset_root,
                    mano_side=self.mano_side,
                )
            )
        return self._mano_model

    def _validate_roots(self) -> None:
        if not self.partial_root.is_dir():
            raise FileNotFoundError(f"partial_root does not exist: {self.partial_root}")
        if not self.full_root.is_dir():
            raise FileNotFoundError(f"full_root does not exist: {self.full_root}")
        if not self.mano_root.is_dir():
            raise FileNotFoundError(f"mano_root does not exist: {self.mano_root}")
        partial_metadata = _read_json(self.partial_root / "dataset.json")
        if str(partial_metadata["dataset_format"]) != "grasp_generator_dexgraspnet_partial_v1":
            raise ValueError(f"unsupported partial dataset: {partial_metadata['dataset_format']}")
        full_metadata = _read_json(self.full_root / "dataset.json")
        if str(full_metadata["dataset_format"]) != "grasp_generator_dexgraspnet_v0":
            raise ValueError(f"unsupported full dataset: {full_metadata['dataset_format']}")
        mano_metadata = _read_json(self.mano_root / "dataset.json")
        if str(mano_metadata["dataset_format"]) != "grasp_generator_shadow_to_mano_v1":
            raise ValueError(f"unsupported MANO dataset: {mano_metadata['dataset_format']}")

    def _sample_spec_from_row(self, row: dict[str, Any]) -> PairedManoSampleSpec:
        object_code = str(row["source_object_code"])
        grasp_index = int(row["source_grasp_index"])
        mano_sample_path = self.mano_root / str(row["sample_path"])
        source_sample_path = self._resolve_source_sample_path(row, object_code, grasp_index)
        full_sample_path = self.full_root / "samples" / object_code / f"grasp_{grasp_index:06d}.npz"
        return PairedManoSampleSpec(
            mano_sample_path=mano_sample_path,
            source_sample_path=source_sample_path,
            full_sample_path=full_sample_path,
            object_code=object_code,
            grasp_index=grasp_index,
            metadata=row,
        )

    def _resolve_source_sample_path(
        self,
        row: dict[str, Any],
        object_code: str,
        grasp_index: int,
    ) -> Path:
        source_sample_path = Path(str(row["source_sample_path"]))
        if source_sample_path.is_absolute():
            return source_sample_path
        return self.partial_root / "samples" / object_code / f"grasp_{grasp_index:06d}.npz"

    def _validate_sample_spec(self, spec: PairedManoSampleSpec) -> None:
        if not spec.mano_sample_path.is_file():
            raise FileNotFoundError(f"missing MANO sample: {spec.mano_sample_path}")
        if not spec.source_sample_path.is_file():
            raise FileNotFoundError(f"missing source sample: {spec.source_sample_path}")
        if not spec.full_sample_path.is_file():
            raise FileNotFoundError(f"missing full object sample: {spec.full_sample_path}")


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _mano_global_orient_in_gripper_frame(
    *,
    object_t_gripper: np.ndarray,
    mano_global_orient_object: np.ndarray,
) -> np.ndarray:
    object_t_gripper = np.asarray(object_t_gripper, dtype=np.float32).reshape(4, 4)
    object_r_gripper = object_t_gripper[:3, :3]
    gripper_r_object = object_r_gripper.T
    object_r_mano = Rotation.from_rotvec(
        np.asarray(mano_global_orient_object, dtype=np.float32).reshape(3)
    ).as_matrix().astype(np.float32)
    gripper_r_mano = gripper_r_object @ object_r_mano
    return Rotation.from_matrix(gripper_r_mano).as_rotvec().astype(np.float32)


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _float_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), dtype=torch.float32)


def _scale_array(array: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"normalization scale must be positive, got {scale}")
    return (np.asarray(array, dtype=np.float32) / np.float32(scale)).astype(np.float32)


def _unscale_array(array: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"normalization scale must be positive, got {scale}")
    return (np.asarray(array, dtype=np.float32) * np.float32(scale)).astype(np.float32)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _read_jsonl(
    path: Path,
    *,
    max_rows: int | None = None,
    skip_rows: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line_number <= skip_rows:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows
