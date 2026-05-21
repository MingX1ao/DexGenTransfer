from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .datasets import DexGraspNetContactDistanceDataset, GrabContactMapDataset


@dataclass(frozen=True)
class GrabAuditRecord:
    object_id: str
    sample_id: str
    num_vertices: int
    num_frames: int
    vertices_with_contact: int
    frames_with_contact: int
    max_contact_frequency: float
    mean_contact_frequency_all_vertices: float
    mean_contact_frequency_touched_vertices: float


@dataclass(frozen=True)
class DexAuditRecord:
    object_id: str
    sample_id: str
    num_points: int
    min_distance: float
    mean_distance: float
    max_distance: float
    contact_rate_5mm: float
    contact_rate_10mm: float
    contact_rate_20mm: float


@dataclass(frozen=True)
class AuditSummary:
    dataset_name: str
    sample_count: int
    records: list[dict[str, Any]]
    aggregate: dict[str, Any]


def aggregate_grab_audit(dataset_root: str | Path, *, limit: int | None = None) -> AuditSummary:
    dataset = GrabContactMapDataset(dataset_root)
    indices = range(len(dataset)) if limit is None else range(min(limit, len(dataset)))
    records: list[dict[str, Any]] = []
    for index in indices:
        sample = dataset[index]
        summary = sample.metadata["summary"]
        target = sample.target_heatmap
        touched = target > 0.0
        records.append(
            GrabAuditRecord(
                object_id=sample.object_id,
                sample_id=sample.sample_id,
                num_vertices=int(target.shape[0]),
                num_frames=int(summary.get("n_frames", 0)),
                vertices_with_contact=int(np.count_nonzero(touched)),
                frames_with_contact=int(summary.get("frames_with_contact", 0)),
                max_contact_frequency=float(np.max(target)),
                mean_contact_frequency_all_vertices=float(np.mean(target)),
                mean_contact_frequency_touched_vertices=float(np.mean(target[touched]))
                if np.any(touched)
                else 0.0,
            ).__dict__
        )
    return AuditSummary(
        dataset_name="grab",
        sample_count=len(records),
        records=records,
        aggregate=_aggregate_grab(records),
    )


def aggregate_dex_audit(
    dataset_root: str | Path,
    *,
    limit: int | None = None,
    thresholds: tuple[float, ...] = (0.005, 0.01, 0.02),
) -> AuditSummary:
    dataset = DexGraspNetContactDistanceDataset(dataset_root)
    indices = range(len(dataset)) if limit is None else range(min(limit, len(dataset)))
    records: list[dict[str, Any]] = []
    for index in indices:
        sample = dataset[index]
        distances = np.asarray(sample.metadata["contact_distances"], dtype=np.float32)
        record = DexAuditRecord(
            object_id=sample.object_id,
            sample_id=sample.sample_id,
            num_points=int(distances.shape[0]),
            min_distance=float(np.min(distances)),
            mean_distance=float(np.mean(distances)),
            max_distance=float(np.max(distances)),
            contact_rate_5mm=float(np.mean(distances <= thresholds[0])),
            contact_rate_10mm=float(np.mean(distances <= thresholds[1])),
            contact_rate_20mm=float(np.mean(distances <= thresholds[2])),
        )
        records.append(record.__dict__)
    return AuditSummary(
        dataset_name="dexgraspnet",
        sample_count=len(records),
        records=records,
        aggregate=_aggregate_dex(records),
    )


def _aggregate_grab(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    return {
        "mean_vertices_with_contact": float(mean(record["vertices_with_contact"] for record in records)),
        "mean_frames_with_contact": float(mean(record["frames_with_contact"] for record in records)),
        "mean_max_contact_frequency": float(mean(record["max_contact_frequency"] for record in records)),
        "mean_contact_frequency_all_vertices": float(
            mean(record["mean_contact_frequency_all_vertices"] for record in records)
        ),
        "mean_contact_frequency_touched_vertices": float(
            mean(record["mean_contact_frequency_touched_vertices"] for record in records)
        ),
    }


def _aggregate_dex(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    return {
        "mean_num_points": float(mean(record["num_points"] for record in records)),
        "mean_min_distance": float(mean(record["min_distance"] for record in records)),
        "mean_distance": float(mean(record["mean_distance"] for record in records)),
        "mean_max_distance": float(mean(record["max_distance"] for record in records)),
        "mean_contact_rate_5mm": float(mean(record["contact_rate_5mm"] for record in records)),
        "mean_contact_rate_10mm": float(mean(record["contact_rate_10mm"] for record in records)),
        "mean_contact_rate_20mm": float(mean(record["contact_rate_20mm"] for record in records)),
    }

