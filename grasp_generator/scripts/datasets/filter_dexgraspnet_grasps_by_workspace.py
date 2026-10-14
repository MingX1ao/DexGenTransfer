from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm
import transforms3d.euler

from grasp_generator.datasets.dexgraspnet import (
    JOINT_NAMES,
    ROTATION_NAMES,
    TRANSLATION_NAMES,
    dexgraspnet_up_alignment,
    list_grasp_files,
    load_obj_mesh,
    load_grasp_entries,
    mesh_path_for_object,
)
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder


CRITERION_NAMES = (
    "finite",
    "palm_not_upward",
    "palm_not_toward_negative_y",
    "thumb_side_not_downward",
    "hand_not_below_object_bottom",
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Align each DexGraspNet source's up axis onto world +Z, filter by palm "
            "orientation, and reject hands extending below the scaled object's "
            "lowest world-Z point. This matches placing the object bottom on a "
            "world-Z-zero table downstream. This script does not run IK or simulation."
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
        "--hand-fk-batch-size",
        type=int,
        default=2048,
        help="Number of Shadow Hand poses evaluated per forward-kinematics batch.",
    )
    parser.add_argument(
        "--upward-cone-half-angle-deg",
        type=float,
        default=80.0,
        help=(
            "Reject palms inside this cone around world +Z. The default 80-degree "
            "half-angle gives a 160-degree-wide forbidden upward cone."
        ),
    )
    parser.add_argument(
        "--negative-y-cone-half-angle-deg",
        type=float,
        default=60.0,
        help=(
            "Reject palms inside this cone around world -Y. The default is a "
            "60-degree half-angle."
        ),
    )
    parser.add_argument(
        "--thumb-up-cone-half-angle-deg",
        type=float,
        default=100.0,
        help=(
            "Keep the wrist's local +X thumb-side axis inside this cone around "
            "world +Z. The default allows the thumb side up to 10 degrees below "
            "the horizontal plane."
        ),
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

    hand_builder = ShadowHandMeshBuilder(dexgraspnet_root)
    hand_joint_names = tuple(hand_builder.chain.get_joint_parameter_names())
    if hand_joint_names != JOINT_NAMES:
        raise ValueError(
            "Shadow Hand FK joint order does not match DexGraspNet qpos order: "
            f"{hand_joint_names} != {JOINT_NAMES}"
        )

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
    palm_angle_parts: list[np.ndarray] = []
    palm_negative_y_angle_parts: list[np.ndarray] = []
    thumb_up_angle_parts: list[np.ndarray] = []
    hand_bottom_clearance_parts: list[np.ndarray] = []
    total_count = 0
    kept_count = 0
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
        rotation, hand_poses, scales = _extract_grasp_geometry(
            entries[:count], grasp_path.stem
        )
        object_vertices_source, _ = load_obj_mesh(
            mesh_path_for_object(dexgraspnet_root / "meshdata", grasp_path.stem)
        )
        source_alignment = dexgraspnet_up_alignment(grasp_path.stem)
        object_vertices = object_vertices_source @ source_alignment.T
        minimum_object_z = (
            np.float32(object_vertices[:, 2].min()) * scales
        ).astype(np.float32)
        minimum_hand_z = _minimum_hand_vertex_z(
            hand_builder,
            hand_poses,
            batch_size=int(args.hand_fk_batch_size),
        )
        keep, criteria, angles = _evaluate(
            rotation=rotation,
            hand_poses=hand_poses,
            minimum_hand_z=minimum_hand_z,
            minimum_object_z=minimum_object_z,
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
        palm_angle_parts.append(angles["palm_up_angle_deg"].astype(np.float32))
        palm_negative_y_angle_parts.append(
            angles["palm_negative_y_angle_deg"].astype(np.float32)
        )
        thumb_up_angle_parts.append(
            angles["thumb_side_up_angle_deg"].astype(np.float32)
        )
        hand_bottom_clearance_parts.append(
            angles["hand_bottom_clearance_m"].astype(np.float32)
        )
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
        "format": "dexgraspnet_workspace_filter_v9",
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
            "palm_up_angle_deg": _quantiles(np.concatenate(palm_angle_parts)),
            "palm_negative_y_angle_deg": _quantiles(
                np.concatenate(palm_negative_y_angle_parts)
            ),
            "thumb_side_up_angle_deg": _quantiles(
                np.concatenate(thumb_up_angle_parts)
            ),
        }
        if palm_angle_parts
        else {},
        "hand_bottom_clearance_quantiles_m": (
            _quantiles(np.concatenate(hand_bottom_clearance_parts))
            if hand_bottom_clearance_parts
            else {}
        ),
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


def _extract_grasp_geometry(
    entries: np.ndarray,
    object_code: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(entries)
    rotation = np.empty((count, 3, 3), dtype=np.float32)
    hand_poses = np.empty(
        (count, len(TRANSLATION_NAMES) + 6 + len(JOINT_NAMES)),
        dtype=np.float32,
    )
    scales = np.empty((count,), dtype=np.float32)
    source_alignment = dexgraspnet_up_alignment(object_code)
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("qpos"), dict):
            raise TypeError(f"{object_code}[{index}] is not a DexGraspNet grasp dict")
        qpos = entry["qpos"]
        euler = [float(qpos[name]) for name in ROTATION_NAMES]
        source_rotation = np.asarray(
            transforms3d.euler.euler2mat(*euler), dtype=np.float32
        )
        rotation[index] = source_alignment @ source_rotation
        source_translation = np.asarray(
            [float(qpos[name]) for name in TRANSLATION_NAMES], dtype=np.float32
        )
        hand_poses[index, :3] = source_translation @ source_alignment.T
        hand_poses[index, 3:9] = rotation[index, :, :2].T.reshape(-1)
        hand_poses[index, 9:] = [float(qpos[name]) for name in JOINT_NAMES]
        scales[index] = float(entry["scale"])
        if not np.isfinite(scales[index]) or scales[index] <= 0.0:
            raise ValueError(f"{object_code}[{index}].scale must be positive")
    return rotation, hand_poses, scales


def _minimum_hand_vertex_z(
    hand_builder: ShadowHandMeshBuilder,
    hand_poses: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    minimum_z_parts = []
    for start in range(0, len(hand_poses), batch_size):
        minimum_z_parts.append(
            hand_builder.minimum_vertex_z_from_hand_poses(
                hand_poses[start : start + batch_size]
            )
        )
    if not minimum_z_parts:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(minimum_z_parts).astype(np.float32, copy=False)


def _evaluate(
    *,
    rotation: np.ndarray,
    hand_poses: np.ndarray,
    minimum_hand_z: np.ndarray,
    minimum_object_z: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    palm = _normalize_rows(-rotation[:, :, 1])
    palm_up_angle = np.rad2deg(
        np.arccos(np.clip(palm[:, 2], -1.0, 1.0))
    )
    palm_negative_y_angle = np.rad2deg(
        np.arccos(np.clip(-palm[:, 1], -1.0, 1.0))
    )
    thumb_side = _normalize_rows(rotation[:, :, 0])
    thumb_side_up_angle = np.rad2deg(
        np.arccos(np.clip(thumb_side[:, 2], -1.0, 1.0))
    )
    criteria = {
        "finite": np.all(np.isfinite(hand_poses), axis=1)
        & np.isfinite(minimum_hand_z)
        & np.isfinite(minimum_object_z),
        "palm_not_upward": palm_up_angle
        >= float(args.upward_cone_half_angle_deg),
        "palm_not_toward_negative_y": palm_negative_y_angle
        >= float(args.negative_y_cone_half_angle_deg),
        "thumb_side_not_downward": thumb_side_up_angle
        <= float(args.thumb_up_cone_half_angle_deg),
        "hand_not_below_object_bottom": minimum_hand_z >= minimum_object_z,
    }
    keep = np.logical_and.reduce([criteria[name] for name in CRITERION_NAMES])
    return keep, criteria, {
        "palm_up_angle_deg": palm_up_angle,
        "palm_negative_y_angle_deg": palm_negative_y_angle,
        "thumb_side_up_angle_deg": thumb_side_up_angle,
        "hand_bottom_clearance_m": minimum_hand_z - minimum_object_z,
    }


def _criteria_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "upward_cone_half_angle_deg": args.upward_cone_half_angle_deg,
        "negative_y_cone_half_angle_deg": args.negative_y_cone_half_angle_deg,
        "thumb_up_cone_half_angle_deg": args.thumb_up_cone_half_angle_deg,
        "thumb_side_axis": "Shadow Hand wrist local +X",
        "source_up_alignment": {
            "core-*": "+Y to +Z via Rx(+90 deg)",
            "sem-*, mujoco-*, ddg-*": "source +Z remains world +Z",
        },
        "hand_geometry": "Shadow Hand visual mesh vertices",
        "height_threshold": "scaled object mesh minimum z",
        "downstream_equivalence": (
            "hand minimum z >= 0 after the rollout's shared source-specific up "
            "alignment, world-Z yaw, and object-bottom-to-table translation"
        ),
    }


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
    if args.hand_fk_batch_size <= 0:
        raise ValueError("--hand-fk-batch-size must be positive")
    if not 0.0 <= args.upward_cone_half_angle_deg <= 180.0:
        raise ValueError("--upward-cone-half-angle-deg must be in [0, 180]")
    if not 0.0 <= args.negative_y_cone_half_angle_deg <= 180.0:
        raise ValueError("--negative-y-cone-half-angle-deg must be in [0, 180]")
    if not 0.0 <= args.thumb_up_cone_half_angle_deg <= 180.0:
        raise ValueError("--thumb-up-cone-half-angle-deg must be in [0, 180]")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
