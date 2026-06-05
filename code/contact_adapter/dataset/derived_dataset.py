from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from contact_adapter.interfaces.policy import invert_transform, transform_points


DERIVED_SCHEMA_VERSION = "contact_adapter_local_contact_v0"


@dataclass(frozen=True)
class DerivedDatasetConfig:
    raw_root: Path
    output_root: Path
    num_points: int = 2048
    crop_radius_m: float | None = 0.20
    heatmap_sigma_m: float = 0.01
    binary_contact_threshold_m: float = 0.005
    seed: int = 0
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    overwrite: bool = False


def build_derived_dataset(config: DerivedDatasetConfig) -> dict[str, Any]:
    rows = list(iter_raw_episode_rows(config.raw_root))
    split_by_object = make_object_splits(
        [str(row["object_id"]) for row in rows],
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
    )

    config.output_root.mkdir(parents=True, exist_ok=True)
    samples_dir = config.output_root / "samples"
    manifest_path = config.output_root / "manifest.jsonl"
    if manifest_path.exists() and config.overwrite:
        manifest_path.unlink()
    elif manifest_path.exists() and not config.overwrite:
        raise FileExistsError(f"manifest already exists: {manifest_path}")

    written = 0
    skipped = 0
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for index, row in enumerate(rows):
            rng = np.random.default_rng(config.seed + index)
            try:
                sample = build_derived_sample(row, config=config, rng=rng)
            except ValueError:
                skipped += 1
                continue

            object_id = str(row["object_id"])
            sample_rel_path = (
                Path("samples")
                / _safe_name(object_id)
                / f"{_safe_name(str(row['episode_id']))}.npz"
            )
            sample_path = config.output_root / sample_rel_path
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            if sample_path.exists() and not config.overwrite:
                raise FileExistsError(f"sample already exists: {sample_path}")
            np.savez_compressed(sample_path, **sample.arrays)

            manifest.write(
                json.dumps(
                    {
                        "sample_path": sample_rel_path.as_posix(),
                        "split": split_by_object[object_id],
                        "object_id": object_id,
                        "source_collection": row["_collection_root"].name,
                        "source_episode": row["episode_path"],
                        "source_manifest_row": int(row["_row_index"]),
                        "num_points": int(config.num_points),
                        "num_raw_points": int(sample.metadata["num_raw_points"]),
                        "num_cropped_points": int(sample.metadata["num_cropped_points"]),
                        "num_contacts": int(sample.metadata["num_contacts"]),
                        "success": bool(row.get("success", True)),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            written += 1

    dataset_metadata = {
        "schema_version": DERIVED_SCHEMA_VERSION,
        "raw_root": config.raw_root.as_posix(),
        "num_samples": written,
        "num_skipped": skipped,
        "num_points": int(config.num_points),
        "crop_radius_m": config.crop_radius_m,
        "heatmap_sigma_m": float(config.heatmap_sigma_m),
        "binary_contact_threshold_m": float(config.binary_contact_threshold_m),
        "splits": _split_counts(split_by_object),
        "split_by_object": split_by_object,
    }
    _write_json(config.output_root / "dataset.json", dataset_metadata)
    return dataset_metadata


@dataclass(frozen=True)
class DerivedSample:
    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any]


def build_derived_sample(
    row: Mapping[str, Any],
    *,
    config: DerivedDatasetConfig,
    rng: np.random.Generator,
) -> DerivedSample:
    world_T_gripper = np.asarray(row["world_T_gripper"], dtype=np.float32)
    gripper_T_world = invert_transform(world_T_gripper).astype(np.float32)
    points_world, colors, source_ids = load_partial_points(row)
    contacts_world = load_contact_points(row)
    num_raw_points = int(points_world.shape[0])

    points_gripper = transform_points(gripper_T_world, points_world).astype(np.float32)
    keep = np.ones((points_world.shape[0],), dtype=bool)
    if config.crop_radius_m is not None:
        keep &= np.linalg.norm(points_gripper, axis=1) <= float(config.crop_radius_m)
    if not np.any(keep):
        raise ValueError("no partial points remain after crop")

    points_world = points_world[keep]
    points_gripper = points_gripper[keep]
    colors = colors[keep]
    source_ids = source_ids[keep]

    indices = sample_indices(points_world.shape[0], config.num_points, rng)
    points_world = points_world[indices]
    points_gripper = points_gripper[indices]
    colors = colors[indices]
    source_ids = source_ids[indices]

    heatmap, binary = contact_labels(
        points_world,
        contacts_world,
        sigma_m=config.heatmap_sigma_m,
        binary_threshold_m=config.binary_contact_threshold_m,
    )
    distance = np.linalg.norm(points_gripper, axis=1, keepdims=True).astype(np.float32)
    point_features = np.concatenate(
        [
            colors.astype(np.float32) / 255.0,
            source_ids[:, None].astype(np.float32),
            distance,
        ],
        axis=1,
    ).astype(np.float32)

    candidate_score, candidate_rank = _selected_candidate_fields(row)
    gripper_state = make_gripper_state(row, candidate_score, candidate_rank)
    metadata = {
        "num_raw_points": num_raw_points,
        "num_cropped_points": int(np.sum(keep)),
        "num_contacts": int(contacts_world.shape[0]),
    }
    return DerivedSample(
        arrays={
            "partial_points_world": points_world.astype(np.float32),
            "partial_points_gripper": points_gripper.astype(np.float32),
            "point_colors": colors.astype(np.uint8),
            "point_source_id": source_ids.astype(np.int32),
            "point_features": point_features,
            "contact_label_heatmap": heatmap.astype(np.float32),
            "contact_label_binary": binary.astype(np.float32),
            "gripper_state": gripper_state.astype(np.float32),
            "world_T_gripper": world_T_gripper.astype(np.float32),
            "candidate_score": np.asarray(candidate_score, dtype=np.float32),
            "candidate_rank": np.asarray(candidate_rank, dtype=np.float32),
            "success": np.asarray(bool(row.get("success", True))),
        },
        metadata=metadata,
    )


def iter_raw_episode_rows(raw_root: Path) -> Iterable[dict[str, Any]]:
    for manifest_path in sorted(raw_root.glob("*/episodes.jsonl")):
        collection_root = manifest_path.parent
        with manifest_path.open("r", encoding="utf-8") as handle:
            for row_index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_collection_root"] = collection_root
                row["_row_index"] = row_index
                yield row


def load_partial_points(row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(_npz_path(row, "cameras"), allow_pickle=False) as cameras:
        points: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        source_ids: list[np.ndarray] = []
        for source_id, camera_id in enumerate(("top", "wrist")):
            point_key = f"camera_{camera_id}_partial_points_world"
            color_key = f"camera_{camera_id}_partial_colors"
            if point_key not in cameras:
                continue
            camera_points = np.asarray(cameras[point_key], dtype=np.float32)
            camera_colors = np.asarray(
                cameras[color_key]
                if color_key in cameras
                else np.zeros((camera_points.shape[0], 3), dtype=np.uint8),
                dtype=np.uint8,
            )
            points.append(camera_points)
            colors.append(camera_colors)
            source_ids.append(np.full((camera_points.shape[0],), source_id, dtype=np.int32))
    if not points:
        raise ValueError("episode has no camera partial points")
    return (
        np.concatenate(points, axis=0),
        np.concatenate(colors, axis=0),
        np.concatenate(source_ids, axis=0),
    )


def load_contact_points(row: Mapping[str, Any]) -> np.ndarray:
    with np.load(_npz_path(row, "contacts"), allow_pickle=False) as contacts:
        if "gripper_object_contact_points_world" not in contacts:
            return np.empty((0, 3), dtype=np.float32)
        points = np.asarray(
            contacts["gripper_object_contact_points_world"],
            dtype=np.float32,
        )
    if points.ndim != 2 or points.shape[1] != 3:
        return np.empty((0, 3), dtype=np.float32)
    return points[np.all(np.isfinite(points), axis=1)]


def contact_labels(
    points_world: np.ndarray,
    contacts_world: np.ndarray,
    *,
    sigma_m: float,
    binary_threshold_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    if contacts_world.shape[0] == 0:
        zeros = np.zeros((points_world.shape[0],), dtype=np.float32)
        return zeros, zeros
    nearest_sq = np.full((points_world.shape[0],), np.inf, dtype=np.float32)
    for start in range(0, points_world.shape[0], 8192):
        stop = min(start + 8192, points_world.shape[0])
        diff = points_world[start:stop, None, :] - contacts_world[None, :, :]
        nearest_sq[start:stop] = np.min(np.sum(diff * diff, axis=2), axis=1)
    nearest = np.sqrt(nearest_sq)
    heatmap = np.exp(-(nearest_sq / float(sigma_m * sigma_m))).astype(np.float32)
    binary = (nearest <= float(binary_threshold_m)).astype(np.float32)
    return heatmap, binary


def sample_indices(
    num_available: int,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if num_available <= 0:
        raise ValueError("cannot sample from an empty point cloud")
    replace = num_available < num_points
    return rng.choice(num_available, size=num_points, replace=replace)


def make_gripper_state(
    row: Mapping[str, Any],
    candidate_score: float,
    candidate_rank: float,
) -> np.ndarray:
    world_T_gripper = np.asarray(row["world_T_gripper"], dtype=np.float32)
    approach = world_T_gripper[:3, 0]
    closing = world_T_gripper[:3, 1]
    width = -1.0 if row.get("gripper_width_m") is None else float(row["gripper_width_m"])
    return np.concatenate(
        [
            world_T_gripper.reshape(-1),
            np.asarray([width], dtype=np.float32),
            approach.astype(np.float32),
            closing.astype(np.float32),
            np.asarray([candidate_score, candidate_rank], dtype=np.float32),
        ]
    )


def make_object_splits(
    object_ids: Iterable[str],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    ids = sorted(set(object_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test : n_test + n_val])
    return {
        object_id: (
            "test"
            if object_id in test_ids
            else "val"
            if object_id in val_ids
            else "train"
        )
        for object_id in sorted(ids)
    }


def _selected_candidate_fields(row: Mapping[str, Any]) -> tuple[float, float]:
    rank = -1.0 if row.get("selected_candidate_rank") is None else float(row["selected_candidate_rank"])
    try:
        with np.load(_npz_path(row, "candidates"), allow_pickle=False) as candidates:
            scores = np.asarray(candidates["candidate_score"], dtype=np.float32)
        if rank >= 0 and int(rank) < scores.shape[0]:
            return float(scores[int(rank)]), rank
        if scores.shape[0] > 0:
            return float(scores[0]), rank
    except (KeyError, FileNotFoundError):
        pass
    return -1.0, rank


def _npz_path(row: Mapping[str, Any], shard: str) -> Path:
    collection_root = Path(row["_collection_root"])
    rel_path = Path(row["arrays"][shard])
    return collection_root / rel_path


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _split_counts(split_by_object: Mapping[str, str]) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0}
    for split in split_by_object.values():
        counts[split] = counts.get(split, 0) + 1
    return counts


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
