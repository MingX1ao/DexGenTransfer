from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm
import transforms3d.euler

from grasp_generator.datasets.dexgraspnet import (
    ROTATION_NAMES,
    TRANSLATION_NAMES,
    list_grasp_files,
    load_grasp_entries,
)


CRITERION_NAMES = (
    "finite",
    "approach_azimuth",
    "approach_elevation",
    "palm_down",
    "wrist_height",
    "wrist_base_distance",
    "pregrasp_height",
    "pregrasp_base_distance",
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Filter raw DexGraspNet free-hand poses using cheap orientation and "
            "workspace constraints. This script does not run IK or simulation."
        )
    )
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--max-grasps-per-object", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--robot-base-position",
        type=float,
        nargs=3,
        default=(-0.615, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="Robot-base position in the raw DexGraspNet object/world frame.",
    )
    parser.add_argument("--pregrasp-distance-m", type=float, default=0.10)
    parser.add_argument("--min-wrist-height-m", type=float, default=0.05)
    parser.add_argument("--max-wrist-height-m", type=float, default=0.45)
    parser.add_argument("--min-base-distance-m", type=float, default=0.25)
    parser.add_argument("--max-base-distance-m", type=float, default=0.85)
    parser.add_argument("--approach-azimuth-min-deg", type=float, default=-60.0)
    parser.add_argument("--approach-azimuth-max-deg", type=float, default=60.0)
    parser.add_argument("--approach-elevation-min-deg", type=float, default=-20.0)
    parser.add_argument("--approach-elevation-max-deg", type=float, default=35.0)
    parser.add_argument(
        "--max-palm-down-angle-deg",
        type=float,
        default=55.0,
        help="Maximum angle between the Shadow palm direction (local -Y) and world -Z.",
    )
    return parser


def main() -> None:
    filter_dexgraspnet_grasps(build_arg_parser().parse_args())


def filter_dexgraspnet_grasps(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    dexgraspnet_root = args.dexgraspnet_root.expanduser().resolve()
    grasp_files = list_grasp_files(dexgraspnet_root / "dexgraspnet")
    if args.max_objects is not None:
        grasp_files = grasp_files[: int(args.max_objects)]

    output_root = args.output_root.expanduser().resolve()
    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    object_codes = [path.stem for path in grasp_files]
    kept_object_parts: list[np.ndarray] = []
    kept_grasp_parts: list[np.ndarray] = []
    per_object: list[dict[str, Any]] = []
    pass_counts = {name: 0 for name in CRITERION_NAMES}
    sequential_counts = {"input": 0, **{name: 0 for name in CRITERION_NAMES}}
    angle_parts: dict[str, list[np.ndarray]] = {
        "approach_azimuth_deg": [],
        "approach_elevation_deg": [],
        "palm_down_angle_deg": [],
    }
    total_count = 0
    kept_count = 0
    robot_base = np.asarray(args.robot_base_position, dtype=np.float32)
    iterator = tqdm(
        enumerate(grasp_files),
        total=len(grasp_files),
        desc="DexGraspNet workspace filter",
        unit="object",
        disable=bool(args.no_progress),
    )
    for object_index, grasp_path in iterator:
        entries = load_grasp_entries(grasp_path)
        count = len(entries)
        if args.max_grasps_per_object is not None:
            count = min(count, int(args.max_grasps_per_object))
        wrist, rotation = _extract_wrist_poses(entries[:count], grasp_path.stem)
        keep, criteria, angles = _evaluate(
            wrist=wrist,
            rotation=rotation,
            robot_base=robot_base,
            args=args,
        )
        grasp_indices = np.flatnonzero(keep).astype(np.int64)
        kept_object_parts.append(
            np.full(grasp_indices.size, object_index, dtype=np.int32)
        )
        kept_grasp_parts.append(grasp_indices)
        total_count += count
        kept_count += int(grasp_indices.size)
        sequential_counts["input"] += count
        running = np.ones(count, dtype=np.bool_)
        for name in CRITERION_NAMES:
            passed = criteria[name]
            pass_counts[name] += int(np.count_nonzero(passed))
            running &= passed
            sequential_counts[name] += int(np.count_nonzero(running))
        for name, values in angles.items():
            angle_parts[name].append(values.astype(np.float32))
        per_object.append(
            {
                "object_code": grasp_path.stem,
                "input_grasps": count,
                "kept_grasps": int(grasp_indices.size),
                "kept_fraction": float(grasp_indices.size / max(count, 1)),
            }
        )

    kept_object_indices = _concatenate_or_empty(kept_object_parts, np.int32)
    kept_grasp_indices = _concatenate_or_empty(kept_grasp_parts, np.int64)
    np.save(output_root / "kept_object_indices.npy", kept_object_indices)
    np.save(output_root / "kept_grasp_indices.npy", kept_grasp_indices)
    _write_json(output_root / "object_codes.json", {"object_codes": object_codes})
    with (output_root / "per_object.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_object:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    report = {
        "format": "dexgraspnet_geometric_workspace_filter_v1",
        "dexgraspnet_root": dexgraspnet_root.as_posix(),
        "object_count": len(grasp_files),
        "input_grasps": total_count,
        "kept_grasps": kept_count,
        "kept_fraction": float(kept_count / max(total_count, 1)),
        "criteria": _criteria_config(args),
        "independent_pass_counts": pass_counts,
        "independent_pass_fractions": {
            name: float(count / max(total_count, 1))
            for name, count in pass_counts.items()
        },
        "sequential_pass_counts": sequential_counts,
        "angle_quantiles_deg": {
            name: _quantiles(np.concatenate(parts))
            for name, parts in angle_parts.items()
            if parts
        },
        "outputs": {
            "object_codes": (output_root / "object_codes.json").as_posix(),
            "kept_object_indices": (
                output_root / "kept_object_indices.npy"
            ).as_posix(),
            "kept_grasp_indices": (
                output_root / "kept_grasp_indices.npy"
            ).as_posix(),
            "per_object": (output_root / "per_object.jsonl").as_posix(),
        },
        "index_contract": (
            "For row i, object_codes[kept_object_indices[i]] and "
            "kept_grasp_indices[i] identify one raw DexGraspNet grasp."
        ),
    }
    _write_json(output_root / "filter.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def _extract_wrist_poses(
    entries: np.ndarray, object_code: str
) -> tuple[np.ndarray, np.ndarray]:
    count = len(entries)
    wrist = np.empty((count, 3), dtype=np.float32)
    rotation = np.empty((count, 3, 3), dtype=np.float32)
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("qpos"), dict):
            raise TypeError(f"{object_code}[{index}] is not a DexGraspNet grasp dict")
        qpos = entry["qpos"]
        wrist[index] = [float(qpos[name]) for name in TRANSLATION_NAMES]
        euler = [float(qpos[name]) for name in ROTATION_NAMES]
        rotation[index] = transforms3d.euler.euler2mat(*euler)
    return wrist, rotation


def _evaluate(
    *,
    wrist: np.ndarray,
    rotation: np.ndarray,
    robot_base: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    # Shadow wrist local +Z is the approach axis; choose its sign toward the object origin.
    raw_approach = rotation[:, :, 2]
    signs = np.where(np.sum(raw_approach * -wrist, axis=1) < 0.0, -1.0, 1.0)
    approach = _normalize_rows(raw_approach * signs[:, None])
    palm = _normalize_rows(-rotation[:, :, 1])
    pregrasp = wrist - np.float32(args.pregrasp_distance_m) * approach
    azimuth = np.rad2deg(np.arctan2(approach[:, 1], approach[:, 0]))
    elevation = np.rad2deg(np.arcsin(np.clip(approach[:, 2], -1.0, 1.0)))
    palm_down = np.rad2deg(np.arccos(np.clip(-palm[:, 2], -1.0, 1.0)))
    wrist_distance = np.linalg.norm(wrist - robot_base[None, :], axis=1)
    pregrasp_distance = np.linalg.norm(pregrasp - robot_base[None, :], axis=1)
    criteria = {
        "finite": np.all(np.isfinite(wrist), axis=1)
        & np.all(np.isfinite(rotation), axis=(1, 2)),
        "approach_azimuth": _angle_in_interval(
            azimuth,
            float(args.approach_azimuth_min_deg),
            float(args.approach_azimuth_max_deg),
        ),
        "approach_elevation": (
            (elevation >= float(args.approach_elevation_min_deg))
            & (elevation <= float(args.approach_elevation_max_deg))
        ),
        "palm_down": palm_down <= float(args.max_palm_down_angle_deg),
        "wrist_height": (wrist[:, 2] >= float(args.min_wrist_height_m))
        & (wrist[:, 2] <= float(args.max_wrist_height_m)),
        "wrist_base_distance": (
            (wrist_distance >= float(args.min_base_distance_m))
            & (wrist_distance <= float(args.max_base_distance_m))
        ),
        "pregrasp_height": (pregrasp[:, 2] >= float(args.min_wrist_height_m))
        & (pregrasp[:, 2] <= float(args.max_wrist_height_m)),
        "pregrasp_base_distance": (
            (pregrasp_distance >= float(args.min_base_distance_m))
            & (pregrasp_distance <= float(args.max_base_distance_m))
        ),
    }
    keep = np.logical_and.reduce([criteria[name] for name in CRITERION_NAMES])
    return keep, criteria, {
        "approach_azimuth_deg": azimuth,
        "approach_elevation_deg": elevation,
        "palm_down_angle_deg": palm_down,
    }


def _criteria_config(args: argparse.Namespace) -> dict[str, Any]:
    keys = (
        "robot_base_position",
        "pregrasp_distance_m",
        "min_wrist_height_m",
        "max_wrist_height_m",
        "min_base_distance_m",
        "max_base_distance_m",
        "approach_azimuth_min_deg",
        "approach_azimuth_max_deg",
        "approach_elevation_min_deg",
        "approach_elevation_max_deg",
        "max_palm_down_angle_deg",
    )
    return {key: getattr(args, key) for key in keys}


def _angle_in_interval(values: np.ndarray, low: float, high: float) -> np.ndarray:
    values = (np.asarray(values) + 180.0) % 360.0 - 180.0
    low = (float(low) + 180.0) % 360.0 - 180.0
    high = (float(high) + 180.0) % 360.0 - 180.0
    if low <= high:
        return (values >= low) & (values <= high)
    return (values >= low) | (values <= high)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-8, None)


def _concatenate_or_empty(parts: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    nonempty = [part for part in parts if part.size]
    if not nonempty:
        return np.empty((0,), dtype=dtype)
    return np.concatenate(nonempty).astype(dtype, copy=False)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    result = np.quantile(values, [0.0, 0.05, 0.5, 0.95, 1.0])
    return dict(zip(("min", "p05", "p50", "p95", "max"), map(float, result)))


def _validate_args(args: argparse.Namespace) -> None:
    if args.max_objects is not None and args.max_objects <= 0:
        raise ValueError("--max-objects must be positive")
    if args.max_grasps_per_object is not None and args.max_grasps_per_object <= 0:
        raise ValueError("--max-grasps-per-object must be positive")
    if args.pregrasp_distance_m < 0.0:
        raise ValueError("--pregrasp-distance-m must be non-negative")
    if args.min_wrist_height_m > args.max_wrist_height_m:
        raise ValueError("wrist height limits must be ordered")
    if args.min_base_distance_m < 0.0 or args.min_base_distance_m > args.max_base_distance_m:
        raise ValueError("base distance limits must be non-negative and ordered")
    if args.approach_elevation_min_deg > args.approach_elevation_max_deg:
        raise ValueError("approach elevation limits must be ordered")
    if not 0.0 <= args.max_palm_down_angle_deg <= 180.0:
        raise ValueError("--max-palm-down-angle-deg must be in [0, 180]")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
