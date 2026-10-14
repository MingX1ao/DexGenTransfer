from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


FLOAT_KEYS = (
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
INT_KEYS = ("grasp_index",)
SPLIT_NAMES = ("train", "val")
SEMANTIC_INT_KEYS = ("point_semantic",)
CONTACT_FLOAT_KEYS = (
    "contact_target",
    "contact_distance_m",
    "contact_binary",
)
GEOMETRY_FLOAT_KEYS = (
    "partial_points_object",
    "object_partial_points_camera",
    "full_points_object",
    "object_T_gripper",
    "gripper_T_wrist",
    "object_T_wrist",
    "object_T_camera",
    "camera_T_object",
    "wrist_T_camera",
    "object_partial_center_camera",
    "full_object_center_camera",
    "view_origin_object",
    "camera_origin_object",
    "approach_direction_object",
    "camera_forward_object",
    "plane_center_object",
    "plane_normal_object",
    "camera_offset_m",
    "view_jitter_rotvec",
    "mano_global_orient_object",
    "mano_root_translation_object",
    "mano_wrist_translation_object",
    "mano_pose_object",
)


class GraspDataNormalizer:
    """Fixed unit normalization for gripper-frame grasp generator arrays."""

    def __init__(
        self,
        *,
        point_scale_m: float = 0.2,
        wrist_translation_scale_m: float = 0.2,
        mano_pose_scale_rad: float = float(np.pi),
        hand_joint_scale_rad: float = float(np.pi),
    ) -> None:
        self.point_scale_m = float(point_scale_m)
        self.wrist_translation_scale_m = float(wrist_translation_scale_m)
        self.mano_pose_scale_rad = float(mano_pose_scale_rad)
        self.hand_joint_scale_rad = float(hand_joint_scale_rad)

    def normalize_points(self, points: np.ndarray) -> np.ndarray:
        return _scale_array(points, self.point_scale_m)

    def denormalize_points(self, points: np.ndarray) -> np.ndarray:
        return _unscale_array(points, self.point_scale_m)

    def normalize_wrist_translation(self, wrist_translation: np.ndarray) -> np.ndarray:
        return _scale_array(np.asarray(wrist_translation, dtype=np.float32).reshape(3), self.wrist_translation_scale_m)

    def denormalize_wrist_translation(self, wrist_translation: np.ndarray) -> np.ndarray:
        return _unscale_array(np.asarray(wrist_translation, dtype=np.float32).reshape(3), self.wrist_translation_scale_m)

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


class GraspTargetNormalizer:
    """Normalization contract for the 51D diffusion target space."""

    def __init__(
        self,
        *,
        wrist_translation_scale_m: float = 1.0,
        mano_pose_scale_rad: float = 1.0,
        hand_pose_scale_rad: float = 1.0,
    ) -> None:
        self.wrist_translation_scale_m = float(wrist_translation_scale_m)
        self.mano_pose_scale_rad = float(mano_pose_scale_rad)
        self.hand_pose_scale_rad = float(hand_pose_scale_rad)

    @classmethod
    def from_data_normalizer(cls, normalizer: GraspDataNormalizer) -> "GraspTargetNormalizer":
        return cls(
            wrist_translation_scale_m=normalizer.wrist_translation_scale_m,
            mano_pose_scale_rad=normalizer.mano_pose_scale_rad,
            hand_pose_scale_rad=normalizer.mano_pose_scale_rad,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "GraspTargetNormalizer":
        if not config:
            return cls()
        return cls(
            wrist_translation_scale_m=float(config.get("wrist_translation_scale_m", 1.0)),
            mano_pose_scale_rad=float(config.get("mano_pose_scale_rad", 1.0)),
            hand_pose_scale_rad=float(
                config.get(
                    "hand_pose_scale_rad",
                    config.get("mano_pose_scale_rad", 1.0),
                )
            ),
        )

    def normalize_tensor(self, target: torch.Tensor) -> torch.Tensor:
        wrist, orient, hand_pose = _split_target_tensor(target)
        return torch.cat(
            [
                wrist / self._tensor_scale(self.wrist_translation_scale_m, target),
                orient / self._tensor_scale(self.mano_pose_scale_rad, target),
                hand_pose / self._tensor_scale(self.hand_pose_scale_rad, target),
            ],
            dim=-1,
        )

    def denormalize_tensor(self, target: torch.Tensor) -> torch.Tensor:
        wrist, orient, hand_pose = _split_target_tensor(target)
        return torch.cat(
            [
                wrist * self._tensor_scale(self.wrist_translation_scale_m, target),
                orient * self._tensor_scale(self.mano_pose_scale_rad, target),
                hand_pose * self._tensor_scale(self.hand_pose_scale_rad, target),
            ],
            dim=-1,
        )

    def denormalize_wrist_translation(self, wrist_translation: np.ndarray) -> np.ndarray:
        return _unscale_array(
            np.asarray(wrist_translation, dtype=np.float32).reshape(3),
            self.wrist_translation_scale_m,
        )

    def denormalize_mano_orient(self, mano_orient: np.ndarray) -> np.ndarray:
        return _unscale_array(mano_orient, self.mano_pose_scale_rad)

    def denormalize_hand_pose(self, hand_pose: np.ndarray) -> np.ndarray:
        return _unscale_array(hand_pose, self.hand_pose_scale_rad)

    def config(self) -> dict[str, float | str]:
        return {
            "schema": "wrist_meters_mano_rad_scales",
            "wrist_translation_scale_m": float(self.wrist_translation_scale_m),
            "mano_pose_scale_rad": float(self.mano_pose_scale_rad),
            "hand_pose_scale_rad": float(self.hand_pose_scale_rad),
        }

    @staticmethod
    def _tensor_scale(scale: float, reference: torch.Tensor) -> torch.Tensor:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"target normalization scale must be positive, got {scale}")
        return torch.as_tensor(scale, dtype=reference.dtype, device=reference.device)


class PackedDexGraspNetManoDataset(Dataset[dict[str, Any]]):
    """Memmap-backed training cache for paired partial/full/MANO samples."""

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        max_samples: int | None = None,
        include_metadata: bool = False,
        include_geometry_fields: bool = False,
        include_contact_fields: bool = False,
        include_semantic_fields: bool = False,
        segmentation_cache_root: str | Path | None = None,
        split: str | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.metadata = _read_json(self.dataset_root / "dataset.json")
        supported_formats = {
            "grasp_generator_paired_mano_packed_v4",
            "grasp_generator_paired_mano_contact_packed_v4",
            "grasp_generator_paired_mano_wrist_scene_contact_packed_v5",
            "grasp_generator_paired_mano_wrist_scene_contact_packed_v6",
            "grasp_generator_paired_mano_world_scene_contact_packed_v7",
        }
        if str(self.metadata["dataset_format"]) not in supported_formats:
            raise ValueError(f"unsupported packed dataset: {self.metadata['dataset_format']}")
        self.normalizer = GraspDataNormalizer(
            **{
                key: float(value)
                for key, value in dict(self.metadata["normalization"]).items()
            }
        )
        self.split = _normalize_split(split)
        total_rows = int(self.metadata["num_samples"])
        if total_rows <= 0:
            raise ValueError(f"dataset has no samples: {self.dataset_root}")
        self._indices = self._resolve_indices(total_rows)
        total = len(self._indices)
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive")
            self._indices = self._indices[: int(max_samples)]
            total = len(self._indices)
        if total <= 0:
            raise ValueError(
                f"dataset split has no samples: root={self.dataset_root}, split={self.split}"
            )
        self._length = total
        self.include_metadata = bool(include_metadata)
        self.include_geometry_fields = bool(include_geometry_fields)
        self.include_contact_fields = bool(include_contact_fields)
        self.include_semantic_fields = bool(include_semantic_fields)
        self.segmentation_cache_root = (
            Path(segmentation_cache_root) if segmentation_cache_root is not None else None
        )
        self._segmentation_cache_metadata = self._validate_segmentation_cache(total_rows)
        self._arrays: dict[str, np.ndarray] | None = None
        self._segmentation_cache_arrays: dict[str, np.ndarray] | None = None
        self._rows: list[dict[str, Any]] | None = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        row_index = int(self._indices[index])
        arrays = self._load_arrays()
        if self.segmentation_cache_root is None:
            partial_points = _float_tensor(arrays["partial_points"][row_index])
            segmentation_object_center = None
        else:
            cache_arrays = self._load_segmentation_cache_arrays()
            partial_points = _float_tensor(cache_arrays["object_points"][row_index])
            segmentation_object_center = _float_tensor(
                cache_arrays["object_center"][row_index]
            )
        sample = {
            "dataset_index": row_index,
            "partial_points": partial_points,
            "full_points": _float_tensor(arrays["full_points"][row_index]),
            "wrist_translation": _float_tensor(arrays["wrist_translation"][row_index]),
            "mano_orient": _float_tensor(arrays["mano_orient"][row_index]),
            "grasp_pose": _float_tensor(arrays["grasp_pose"][row_index]),
            "hand_pose": _float_tensor(arrays["hand_pose"][row_index]),
            "mano_betas": _float_tensor(arrays["mano_betas"][row_index]),
            "grasp_target": _float_tensor(arrays["grasp_target"][row_index]),
            "hand_target": _float_tensor(arrays["hand_target"][row_index]),
            "scale": _float_tensor(arrays["scale"][row_index]),
            "grasp_index": int(arrays["grasp_index"][row_index]),
        }
        if segmentation_object_center is not None:
            sample["segmentation_object_center"] = segmentation_object_center
        if "split_id" in arrays:
            split_id = int(arrays["split_id"][row_index])
            sample["split"] = SPLIT_NAMES[split_id]
            sample["split_id"] = split_id
        if self.include_contact_fields:
            for key in CONTACT_FLOAT_KEYS:
                if key in arrays:
                    values = arrays[key][row_index]
                    if self.segmentation_cache_root is not None:
                        values = values[cache_arrays["source_indices"][row_index]]
                    sample[key] = _float_tensor(values)
        if self.include_semantic_fields:
            for key in SEMANTIC_INT_KEYS:
                if key in arrays:
                    sample[key] = torch.as_tensor(
                        np.array(arrays[key][row_index], dtype=np.int64, copy=True),
                        dtype=torch.long,
                    )
        if self.include_metadata:
            row = self._load_metadata_rows()[row_index]
            sample.update(
                {
                    "object_code": str(row["object_code"]),
                    "grasp_index": int(row["grasp_index"]),
                    "metadata": row,
                }
            )
        if self.include_geometry_fields:
            wrist_translation_raw = self.normalizer.denormalize_wrist_translation(
                arrays["wrist_translation"][row_index]
            )
            mano_orient_raw = self.normalizer.denormalize_mano_pose(
                arrays["mano_orient"][row_index]
            )
            sample.update(
                {
                    "partial_points_raw": _float_tensor(
                        self.normalizer.denormalize_points(arrays["partial_points"][row_index])
                    ),
                    "full_points_raw": _float_tensor(
                        self.normalizer.denormalize_points(arrays["full_points"][row_index])
                    ),
                    "wrist_translation_raw": _float_tensor(wrist_translation_raw),
                    "mano_orient_raw": _float_tensor(mano_orient_raw),
                    "grasp_pose_raw": _float_tensor(
                        np.concatenate([wrist_translation_raw, mano_orient_raw], axis=0)
                    ),
                    "hand_pose_raw": _float_tensor(
                        self.normalizer.denormalize_mano_pose(arrays["hand_pose"][row_index])
                    ),
                    "hand_target_raw": _float_tensor(
                        self.normalizer.denormalize_hand_target(arrays["hand_target"][row_index])
                    ),
                }
            )
            for key in GEOMETRY_FLOAT_KEYS:
                if key in arrays:
                    sample[key] = _float_tensor(arrays[key][row_index])
        return sample

    @property
    def row_indices(self) -> np.ndarray:
        return np.array(self._indices, dtype=np.int64, copy=True)

    def _load_arrays(self) -> dict[str, np.ndarray]:
        if self._arrays is not None:
            return self._arrays
        arrays_root = self.dataset_root / "arrays"
        arrays: dict[str, np.ndarray] = {}
        for key in FLOAT_KEYS + INT_KEYS:
            path = arrays_root / f"{key}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"missing packed array: {path}")
            arrays[key] = np.load(path, mmap_mode="r")
        split_path = arrays_root / "split_id.npy"
        if split_path.is_file():
            arrays["split_id"] = np.load(split_path, mmap_mode="r")
        if self.include_contact_fields:
            for key in CONTACT_FLOAT_KEYS:
                path = arrays_root / f"{key}.npy"
                if path.is_file():
                    arrays[key] = np.load(path, mmap_mode="r")
                elif key == "contact_target":
                    raise FileNotFoundError(f"missing contact packed array: {path}")
        if self.include_semantic_fields:
            for key in SEMANTIC_INT_KEYS:
                path = arrays_root / f"{key}.npy"
                if path.is_file():
                    arrays[key] = np.load(path, mmap_mode="r")
                else:
                    raise FileNotFoundError(f"missing semantic packed array: {path}")
        if self.include_geometry_fields:
            for key in GEOMETRY_FLOAT_KEYS:
                path = arrays_root / f"{key}.npy"
                if path.is_file():
                    arrays[key] = np.load(path, mmap_mode="r")
        self._arrays = arrays
        return arrays

    def _resolve_indices(self, total_rows: int) -> list[int]:
        if self.split is None:
            return list(range(total_rows))
        split_path = self.dataset_root / "arrays" / "split_id.npy"
        if not split_path.is_file():
            raise FileNotFoundError(
                f"split filtering requires packed split array: {split_path}"
            )
        split_id = SPLIT_NAMES.index(self.split)
        split_values = np.load(split_path, mmap_mode="r")
        if split_values.shape[0] < total_rows:
            raise ValueError(f"split_id has fewer rows than dataset metadata: {split_path}")
        return np.flatnonzero(np.asarray(split_values[:total_rows]) == split_id).astype(np.int64).tolist()

    def _load_metadata_rows(self) -> list[dict[str, Any]]:
        if self._rows is not None:
            return self._rows
        path = self.dataset_root / "metadata.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing packed metadata: {path}")
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"expected JSON object at {path}:{line_number}")
                rows.append(row)
                if len(rows) >= int(self.metadata["num_samples"]):
                    break
        if len(rows) < int(self.metadata["num_samples"]):
            raise ValueError(
                f"packed metadata has {len(rows)} rows, expected {self.metadata['num_samples']}: {path}"
            )
        self._rows = rows
        return rows

    def _validate_segmentation_cache(self, total_rows: int) -> dict[str, Any] | None:
        if self.segmentation_cache_root is None:
            return None
        metadata = _read_json(self.segmentation_cache_root / "cache.json")
        if metadata.get("cache_format") != "grasp_generator_point_segmentation_cache_v1":
            raise ValueError(f"unsupported segmentation cache: {self.segmentation_cache_root}")
        if metadata.get("status") != "complete":
            raise ValueError(f"segmentation cache is not complete: {self.segmentation_cache_root}")
        cached_packed_root = Path(str(metadata.get("packed_root", "")))
        if cached_packed_root.resolve() != self.dataset_root.resolve():
            raise ValueError(
                "segmentation cache was generated for a different packed dataset: "
                f"{cached_packed_root} != {self.dataset_root.resolve()}"
            )
        if int(metadata.get("num_samples", -1)) != total_rows:
            raise ValueError("segmentation cache sample count does not match packed dataset")
        cache_scale = float(metadata.get("point_scale_m", float("nan")))
        if not np.isclose(cache_scale, self.normalizer.point_scale_m):
            raise ValueError(
                "segmentation cache point_scale_m does not match packed dataset: "
                f"{cache_scale} != {self.normalizer.point_scale_m}"
            )
        return metadata

    def _load_segmentation_cache_arrays(self) -> dict[str, np.ndarray]:
        if self._segmentation_cache_arrays is not None:
            return self._segmentation_cache_arrays
        if self.segmentation_cache_root is None or self._segmentation_cache_metadata is None:
            raise RuntimeError("segmentation cache is not configured")
        point_count = int(self._segmentation_cache_metadata["point_count"])
        num_samples = int(self._segmentation_cache_metadata["num_samples"])
        object_points = np.load(
            self.segmentation_cache_root / "object_points.npy", mmap_mode="r"
        )
        object_center = np.load(
            self.segmentation_cache_root / "object_center.npy", mmap_mode="r"
        )
        source_indices = None
        source_indices_path = self.segmentation_cache_root / "source_indices.npy"
        if source_indices_path.is_file():
            source_indices = np.load(source_indices_path, mmap_mode="r")
        elif self.include_contact_fields:
            raise FileNotFoundError(
                "segmentation cache has no source_indices.npy; source indices are "
                "required to align cached points with contact fields"
            )
        if object_points.shape != (num_samples, point_count, 3):
            raise ValueError(f"invalid cached object_points shape: {object_points.shape}")
        if object_center.shape != (num_samples, 3):
            raise ValueError(f"invalid cached object_center shape: {object_center.shape}")
        self._segmentation_cache_arrays = {
            "object_points": object_points,
            "object_center": object_center,
        }
        if source_indices is not None:
            if source_indices.shape != (num_samples, point_count):
                raise ValueError(
                    f"invalid cached source_indices shape: {source_indices.shape}"
                )
            self._segmentation_cache_arrays["source_indices"] = source_indices
        return self._segmentation_cache_arrays


def _normalize_split(split: str | None) -> str | None:
    if split is None:
        return None
    value = str(split).strip().lower()
    if value in ("", "all", "none"):
        return None
    if value not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES} or None, got {split!r}")
    return value


def _float_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.array(array, dtype=np.float32, copy=True), dtype=torch.float32)


def _split_target_tensor(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if target.shape[-1] != 51:
        raise ValueError(f"grasp target must have 51 dims, got {tuple(target.shape)}")
    wrist, orient, hand_pose = torch.split(target, [3, 3, 45], dim=-1)
    return wrist, orient, hand_pose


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
