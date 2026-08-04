from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from typing import Any


def load_object_list(path: str | Path) -> tuple[str, ...]:
    objects = tuple(
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    if not objects:
        raise ValueError(f"object list is empty: {path}")
    if len(set(objects)) != len(objects):
        raise ValueError(f"object list contains duplicates: {path}")
    return objects


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in attempts if row.get("status") == "completed"]
    successes = [row for row in completed if row["summary"]["success"]]
    failures = Counter(
        row["summary"].get("failure") or "unclassified"
        for row in completed
        if not row["summary"]["success"]
    )
    process_failures = sum(row.get("status") == "process_error" for row in attempts)
    per_object: dict[str, dict[str, Any]] = {}
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in completed:
        grouped[row["object_code"]].append(row)
    for object_code, rows in sorted(grouped.items()):
        success_count = sum(row["summary"]["success"] for row in rows)
        per_object[object_code] = {
            "attempt_count": len(rows),
            "success_count": success_count,
            "success_rate": success_count / len(rows),
        }

    return {
        "attempt_count": len(attempts),
        "completed_count": len(completed),
        "process_failure_count": process_failures,
        "success_count": len(successes),
        "success_rate": len(successes) / len(completed) if completed else None,
        "grasp_after_close_rate": _mean_bool(completed, "grasping_after_close"),
        "mean_final_height_delta_m": _mean_delta(completed, "final_object_height"),
        "mean_max_height_delta_m": _mean_delta(completed, "max_object_height"),
        "mean_placement_object_displacement_m": _mean_optional(
            completed, "placement_object_displacement_m"
        ),
        "mean_elapsed_s": _mean(completed, "elapsed_s"),
        "failure_counts": dict(sorted(failures.items())),
        "per_object": per_object,
    }


def _mean_bool(rows: list[dict[str, Any]], field: str) -> float | None:
    if not rows:
        return None
    return sum(bool(row["summary"][field]) for row in rows) / len(rows)


def _mean_delta(rows: list[dict[str, Any]], field: str) -> float | None:
    if not rows:
        return None
    return sum(
        float(row["summary"][field])
        - float(row["summary"]["initial_object_height"])
        for row in rows
    ) / len(rows)


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    if not rows:
        return None
    return sum(float(row["summary"][field]) for row in rows) / len(rows)


def _mean_optional(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row["summary"][field]) for row in rows if field in row["summary"]]
    return sum(values) / len(values) if values else None
