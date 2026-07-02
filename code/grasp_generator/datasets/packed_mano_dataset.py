from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .paired_mano_dataset import GraspDataNormalizer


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


class PackedDexGraspNetManoDataset(Dataset[dict[str, Any]]):
    """Memmap-backed training cache for paired partial/full/MANO samples."""

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        max_samples: int | None = None,
        include_metadata: bool = False,
        include_debug_fields: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.metadata = _read_json(self.dataset_root / "dataset.json")
        if str(self.metadata["dataset_format"]) != "grasp_generator_paired_mano_packed_v3":
            raise ValueError(f"unsupported packed dataset: {self.metadata['dataset_format']}")
        self.normalizer = GraspDataNormalizer(
            **{
                key: float(value)
                for key, value in dict(self.metadata["normalization"]).items()
            }
        )
        total = int(self.metadata["num_samples"])
        if total <= 0:
            raise ValueError(f"dataset has no samples: {self.dataset_root}")
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive")
            total = min(total, int(max_samples))
        self._length = total
        self.include_metadata = bool(include_metadata or include_debug_fields)
        self.include_debug_fields = bool(include_debug_fields)
        self._arrays: dict[str, np.ndarray] | None = None
        self._rows: list[dict[str, Any]] | None = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        arrays = self._load_arrays()
        sample = {
            "partial_points": _float_tensor(arrays["partial_points"][index]),
            "full_points": _float_tensor(arrays["full_points"][index]),
            "wrist_translation": _float_tensor(arrays["wrist_translation"][index]),
            "mano_orient": _float_tensor(arrays["mano_orient"][index]),
            "grasp_pose": _float_tensor(arrays["grasp_pose"][index]),
            "hand_pose": _float_tensor(arrays["hand_pose"][index]),
            "mano_betas": _float_tensor(arrays["mano_betas"][index]),
            "grasp_target": _float_tensor(arrays["grasp_target"][index]),
            "hand_target": _float_tensor(arrays["hand_target"][index]),
            "scale": _float_tensor(arrays["scale"][index]),
            "grasp_index": int(arrays["grasp_index"][index]),
        }
        if self.include_metadata:
            row = self._load_metadata_rows()[index]
            sample.update(
                {
                    "object_code": str(row["object_code"]),
                    "grasp_index": int(row["grasp_index"]),
                    "source_sample_path": str(row["source_sample_path"]),
                    "full_sample_path": str(row["full_sample_path"]),
                    "mano_sample_path": str(row["mano_sample_path"]),
                }
            )
        if self.include_debug_fields:
            wrist_translation_raw = self.normalizer.denormalize_wrist_translation(
                arrays["wrist_translation"][index]
            )
            mano_orient_raw = self.normalizer.denormalize_mano_pose(
                arrays["mano_orient"][index]
            )
            sample.update(
                {
                    "partial_points_raw": _float_tensor(
                        self.normalizer.denormalize_points(arrays["partial_points"][index])
                    ),
                    "full_points_raw": _float_tensor(
                        self.normalizer.denormalize_points(arrays["full_points"][index])
                    ),
                    "wrist_translation_raw": _float_tensor(wrist_translation_raw),
                    "mano_orient_raw": _float_tensor(mano_orient_raw),
                    "grasp_pose_raw": _float_tensor(
                        np.concatenate([wrist_translation_raw, mano_orient_raw], axis=0)
                    ),
                    "hand_pose_raw": _float_tensor(
                        self.normalizer.denormalize_mano_pose(arrays["hand_pose"][index])
                    ),
                    "hand_target_raw": _float_tensor(
                        self.normalizer.denormalize_hand_target(arrays["hand_target"][index])
                    ),
                }
            )
        return sample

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
        self._arrays = arrays
        return arrays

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
                if len(rows) >= self._length:
                    break
        if len(rows) < self._length:
            raise ValueError(
                f"packed metadata has {len(rows)} rows, expected at least {self._length}: {path}"
            )
        self._rows = rows
        return rows


def _float_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.array(array, dtype=np.float32, copy=True), dtype=torch.float32)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data
