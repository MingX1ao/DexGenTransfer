from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


def audit_dataset(
    *,
    dataset_root: Path,
    max_samples: int | None,
    show_progress: bool,
) -> dict[str, Any]:
    rows = load_manifest(dataset_root / "manifest.jsonl")
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive when set")
        rows = rows[: int(max_samples)]
    dataset_metadata = read_json(dataset_root / "dataset.json")

    totals = StatsAccumulator()
    by_split: dict[str, StatsAccumulator] = defaultdict(StatsAccumulator)
    by_object: dict[str, StatsAccumulator] = defaultdict(StatsAccumulator)
    bad_samples: list[dict[str, Any]] = []

    iterator = tqdm(rows, desc="audit samples", unit="sample") if show_progress else rows
    for row in iterator:
        sample_path = dataset_root / row["sample_path"]
        try:
            sample_stats = audit_sample(sample_path)
        except (OSError, KeyError, ValueError) as exc:
            bad_samples.append(
                {
                    "sample_path": row["sample_path"],
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
            continue
        split = str(row["split"])
        object_id = str(row["object_id"])
        totals.add(sample_stats)
        by_split[split].add(sample_stats)
        by_object[object_id].add(sample_stats)

    return {
        "dataset_root": dataset_root.as_posix(),
        "schema_version": "contact_adapter_derived_audit_v0",
        "source_schema_version": dataset_metadata.get("schema_version"),
        "num_samples": totals.num_samples,
        "num_objects": len(by_object),
        "num_bad_samples": len(bad_samples),
        "bad_samples": bad_samples[:100],
        "overall": totals.to_summary(),
        "by_split": {
            split: stats.to_summary()
            for split, stats in sorted(by_split.items())
        },
        "by_object": {
            object_id: stats.to_summary()
            for object_id, stats in sorted(by_object.items())
        },
    }


def audit_sample(sample_path: Path) -> dict[str, float]:
    with np.load(sample_path, allow_pickle=False) as sample:
        points = np.asarray(sample["partial_points_gripper"])
        heatmap = np.asarray(sample["contact_label_heatmap"], dtype=np.float32)
        binary = np.asarray(sample["contact_label_binary"], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"partial_points_gripper has invalid shape {points.shape}")
    if heatmap.shape != (points.shape[0],):
        raise ValueError(f"heatmap shape {heatmap.shape} does not match points")
    if binary.shape != (points.shape[0],):
        raise ValueError(f"binary shape {binary.shape} does not match points")
    finite = bool(
        np.all(np.isfinite(points))
        and np.all(np.isfinite(heatmap))
        and np.all(np.isfinite(binary))
    )
    if not finite:
        raise ValueError("sample contains non-finite values")
    return {
        "num_points": float(points.shape[0]),
        "binary_positive_count": float(np.count_nonzero(binary > 0.5)),
        "heatmap_positive_count": float(np.count_nonzero(heatmap > 1.0e-4)),
        "heatmap_sum": float(np.sum(heatmap)),
        "heatmap_max": float(np.max(heatmap)) if heatmap.size else 0.0,
    }


class StatsAccumulator:
    def __init__(self) -> None:
        self.num_samples = 0
        self.num_points = 0.0
        self.binary_positive_count = 0.0
        self.heatmap_positive_count = 0.0
        self.heatmap_sum = 0.0
        self.heatmap_max_values: list[float] = []
        self.samples_with_binary_contact = 0
        self.samples_with_heatmap_contact = 0

    def add(self, stats: dict[str, float]) -> None:
        self.num_samples += 1
        self.num_points += stats["num_points"]
        self.binary_positive_count += stats["binary_positive_count"]
        self.heatmap_positive_count += stats["heatmap_positive_count"]
        self.heatmap_sum += stats["heatmap_sum"]
        self.heatmap_max_values.append(stats["heatmap_max"])
        if stats["binary_positive_count"] > 0:
            self.samples_with_binary_contact += 1
        if stats["heatmap_positive_count"] > 0:
            self.samples_with_heatmap_contact += 1

    def to_summary(self) -> dict[str, Any]:
        if self.num_samples == 0 or self.num_points == 0:
            return {
                "num_samples": self.num_samples,
                "binary_positive_rate": 0.0,
                "heatmap_positive_rate": 0.0,
                "mean_heatmap": 0.0,
                "mean_heatmap_max": 0.0,
                "samples_with_binary_contact_rate": 0.0,
                "samples_with_heatmap_contact_rate": 0.0,
            }
        return {
            "num_samples": self.num_samples,
            "mean_num_points": self.num_points / self.num_samples,
            "binary_positive_rate": self.binary_positive_count / self.num_points,
            "heatmap_positive_rate": self.heatmap_positive_count / self.num_points,
            "mean_heatmap": self.heatmap_sum / self.num_points,
            "mean_heatmap_max": float(np.mean(self.heatmap_max_values)),
            "min_heatmap_max": float(np.min(self.heatmap_max_values)),
            "samples_with_binary_contact_rate": (
                self.samples_with_binary_contact / self.num_samples
            ),
            "samples_with_heatmap_contact_rate": (
                self.samples_with_heatmap_contact / self.num_samples
            ),
        }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
