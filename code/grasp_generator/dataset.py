from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class GraspGeneratorSample:
    sample_path: Path
    object_code: str
    grasp_index: int
    scale: float
    metadata: dict[str, Any]


class DexGraspNetGraspDataset(Dataset[dict[str, Any]]):
    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root)
        self.metadata = _read_json(self.dataset_root / "dataset.json")
        rows = _read_jsonl(self.dataset_root / "manifest.jsonl")
        self.samples = [
            GraspGeneratorSample(
                sample_path=self.dataset_root / row["sample_path"],
                object_code=str(row["object_code"]),
                grasp_index=int(row["grasp_index"]),
                scale=float(row["scale"]),
                metadata=row,
            )
            for row in rows
        ]
        if not self.samples:
            raise ValueError(f"dataset has no samples: {self.dataset_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.samples[index]
        with np.load(spec.sample_path, allow_pickle=False) as sample:
            return {
                "object_points": _float_tensor(sample["object_points"]),
                "wrist_translation": _float_tensor(sample["wrist_translation"]),
                "wrist_rotation_matrix": _float_tensor(sample["wrist_rotation_matrix"]),
                "wrist_rot6d": _float_tensor(sample["wrist_rot6d"]),
                "hand_joint_positions": _float_tensor(sample["hand_joint_positions"]),
                "hand_pose": _float_tensor(sample["hand_pose"]),
                "scale": _float_tensor(sample["scale"]),
                "grasp_index": int(sample["grasp_index"]),
                "object_code": spec.object_code,
                "sample_path": spec.sample_path.as_posix(),
            }


def _float_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), dtype=torch.float32)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows
