from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


OBJECT_ELIGIBILITY_FILENAME = "object_eligibility.json"
OBJECT_ELIGIBILITY_SCHEMA_VERSION = "contact_adapter_object_eligibility_v0"


@dataclass(frozen=True)
class ObjectEligibilityConfig:
    raw_root: Path
    output_path: Path | None = None
    min_success_episodes: int = 50
    target_success_episodes: int | None = None

    @property
    def resolved_output_path(self) -> Path:
        return self.output_path or self.raw_root / OBJECT_ELIGIBILITY_FILENAME


def build_object_eligibility(config: ObjectEligibilityConfig) -> dict[str, Any]:
    if config.min_success_episodes <= 0:
        raise ValueError("min_success_episodes must be positive")

    counts = count_successful_episodes(config.raw_root)
    eligible = sorted(
        object_id
        for object_id, count in counts.items()
        if count >= config.min_success_episodes
    )
    excluded = sorted(
        object_id
        for object_id, count in counts.items()
        if count < config.min_success_episodes
    )
    payload = {
        "schema_version": OBJECT_ELIGIBILITY_SCHEMA_VERSION,
        "raw_root": config.raw_root.as_posix(),
        "min_success_episodes": int(config.min_success_episodes),
        "target_success_episodes": (
            int(config.target_success_episodes)
            if config.target_success_episodes is not None
            else None
        ),
        "num_objects": len(counts),
        "num_eligible_objects": len(eligible),
        "num_excluded_objects": len(excluded),
        "eligible_object_ids": eligible,
        "excluded_object_ids": excluded,
        "success_counts": {
            object_id: int(counts[object_id])
            for object_id in sorted(counts)
        },
        "reason": (
            "Objects with fewer than min_success_episodes successful rollouts "
            "are treated as unsuitable for the current gripper policy."
        ),
    }
    _write_json(config.resolved_output_path, payload)
    return payload


def count_successful_episodes(raw_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for manifest_path in sorted(raw_root.glob("*/episodes.jsonl")):
        object_id = manifest_path.parent.name
        count = 0
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if bool(row.get("success", row.get("next.success", True))):
                    count += 1
        counts[object_id] = count
    return counts


def load_eligible_object_ids(path: Path) -> set[str]:
    payload = _read_json(path)
    object_ids = payload.get("eligible_object_ids")
    if not isinstance(object_ids, list) or not all(
        isinstance(object_id, str) for object_id in object_ids
    ):
        raise ValueError(f"invalid eligible_object_ids in {path}")
    return set(object_ids)


def filter_rows_by_eligible_objects(
    rows: Iterable[dict[str, Any]],
    eligible_object_ids: set[str] | None,
) -> list[dict[str, Any]]:
    if eligible_object_ids is None:
        return list(rows)
    return [
        row
        for row in rows
        if str(row.get("object_id", "")) in eligible_object_ids
    ]


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
