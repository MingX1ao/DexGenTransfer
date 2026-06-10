from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


LabelKind = Literal["heatmap", "binary", "both"]


@dataclass(frozen=True)
class ContactAdapterSampleSpec:
    sample_path: Path
    split: str
    object_id: str
    source_episode: str
    success: bool
    metadata: Mapping[str, Any]


class ContactAdapterTrainingDataset(Dataset[dict[str, Any]]):
    """PyTorch dataset for derived local-contact training samples."""

    def __init__(
        self,
        dataset_root: Path | str,
        *,
        split: str | Sequence[str] | None = "train",
        label_kind: LabelKind = "both",
        include_world_points: bool = False,
        include_input_features: bool = True,
        dtype: torch.dtype = torch.float32,
        max_samples: int | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.label_kind = label_kind
        self.include_world_points = bool(include_world_points)
        self.include_input_features = bool(include_input_features)
        self.dtype = dtype
        self.dataset_metadata = _read_json(self.dataset_root / "dataset.json")
        rows = _load_manifest(self.dataset_root / "manifest.jsonl")
        split_set = _normalize_split(split)
        if split_set is not None:
            rows = [row for row in rows if str(row["split"]) in split_set]
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive when set")
            rows = rows[: int(max_samples)]
        self.samples = [
            ContactAdapterSampleSpec(
                sample_path=self.dataset_root / str(row["sample_path"]),
                split=str(row["split"]),
                object_id=str(row["object_id"]),
                source_episode=str(row["source_episode"]),
                success=bool(row.get("success", True)),
                metadata=row,
            )
            for row in rows
        ]
        if label_kind not in ("heatmap", "binary", "both"):
            raise ValueError(f"unsupported label_kind: {label_kind}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.samples[index]
        with np.load(spec.sample_path, allow_pickle=False) as sample:
            points = _float_tensor(sample["partial_points_gripper"], self.dtype)
            point_features = _float_tensor(sample["point_features"], self.dtype)
            gripper_state = _float_tensor(sample["gripper_state"], self.dtype)
            output: dict[str, Any] = {
                "points": points,
                "point_features": point_features,
                "gripper_state": gripper_state,
                "success": torch.as_tensor(bool(sample["success"]), dtype=torch.bool),
                "candidate_score": _float_tensor(sample["candidate_score"], self.dtype),
                "candidate_rank": _float_tensor(sample["candidate_rank"], self.dtype),
                "object_id": spec.object_id,
                "split": spec.split,
                "sample_path": spec.sample_path.as_posix(),
                "source_episode": spec.source_episode,
            }
            if self.include_input_features:
                output["input_features"] = torch.cat([points, point_features], dim=-1)
            if self.include_world_points:
                output["points_world"] = _float_tensor(
                    sample["partial_points_world"],
                    self.dtype,
                )
            if self.label_kind in ("heatmap", "both"):
                output["target_heatmap"] = _float_tensor(
                    sample["contact_label_heatmap"],
                    self.dtype,
                )
            if self.label_kind in ("binary", "both"):
                output["target_binary"] = _float_tensor(
                    sample["contact_label_binary"],
                    self.dtype,
                )
        return output

    @property
    def object_ids(self) -> list[str]:
        return sorted({sample.object_id for sample in self.samples})

    @property
    def num_points(self) -> int | None:
        value = self.dataset_metadata.get("num_points")
        return int(value) if value is not None else None


def build_dataloader(
    dataset_root: Path | str,
    *,
    split: str | Sequence[str] | None = "train",
    batch_size: int = 32,
    shuffle: bool | None = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    label_kind: LabelKind = "both",
    max_samples: int | None = None,
) -> DataLoader[dict[str, Any]]:
    dataset = ContactAdapterTrainingDataset(
        dataset_root,
        split=split,
        label_kind=label_kind,
        max_samples=max_samples,
    )
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=bool(shuffle),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def _normalize_split(split: str | Sequence[str] | None) -> set[str] | None:
    if split is None:
        return None
    if isinstance(split, str):
        return {split}
    return {str(value) for value in split}


def _float_tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), dtype=dtype)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload
