from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def read_metadata_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def select_object_grasps(
    metadata_rows: Sequence[dict[str, Any]],
    candidate_row_indices: Sequence[int],
    *,
    num_objects: int,
    grasps_per_object: int,
    seed: int,
) -> list[int]:
    """Randomly select objects and grasps, returning candidate-list positions."""
    if num_objects <= 0:
        raise ValueError("--num-objects must be positive")
    if grasps_per_object <= 0:
        raise ValueError("--grasps-per-object must be positive")

    positions_by_object: dict[str, list[int]] = defaultdict(list)
    for position, row_index in enumerate(candidate_row_indices):
        if row_index < 0 or row_index >= len(metadata_rows):
            raise IndexError(
                f"metadata row index {row_index} out of range for {len(metadata_rows)} rows"
            )
        metadata_row = metadata_rows[row_index]
        object_code = str(
            metadata_row.get("object_code") or metadata_row.get("object_name") or ""
        )
        if not object_code:
            raise ValueError(
                f"metadata row {row_index} has neither object_code nor object_name"
            )
        positions_by_object[object_code].append(position)

    eligible_objects = sorted(
        object_code
        for object_code, positions in positions_by_object.items()
        if len(positions) >= grasps_per_object
    )
    if len(eligible_objects) < num_objects:
        raise ValueError(
            f"requested {num_objects} objects with {grasps_per_object} grasps each, but only "
            f"{len(eligible_objects)} of {len(positions_by_object)} objects have enough grasps"
        )

    rng = np.random.default_rng(seed)
    selected_objects = rng.choice(eligible_objects, size=num_objects, replace=False).tolist()
    selected_positions: list[int] = []
    for object_code in selected_objects:
        positions = positions_by_object[str(object_code)]
        chosen = rng.choice(positions, size=grasps_per_object, replace=False).tolist()
        selected_positions.extend(int(position) for position in chosen)
    return selected_positions


def dataset_row_indices(dataset: Any) -> list[int]:
    """Return packed row indices in the dataset's current split order."""
    row_indices = getattr(dataset, "row_indices", None)
    if row_indices is not None:
        values = row_indices
        return [int(index) for index in values]
    indices = getattr(dataset, "_indices", None)
    if indices is None or len(indices) != len(dataset):
        raise ValueError("dataset does not expose a valid packed-row index mapping")
    return [int(index) for index in indices]
