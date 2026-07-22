from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
)
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    create_mano_model_quietly,
)


SUPPORTED_FORMATS = {
    "dexgraspnet_robodex_world_rollout_v1",
    "dexgraspnet_robodex_world_rollout_v2",
    "dexgraspnet_robodex_world_rollout_v3",
    "grasp_generator_robodex_world_rollout_packed_v8",
    "grasp_generator_grab_robodex_world_views_packed_v1",
}
GRAB_FORMAT = "grasp_generator_grab_robodex_world_views_packed_v1"
POINT_VIEWS = ("top", "side", "fused")
SPLIT_NAMES = ("train", "val")
POINT_SEMANTIC_OBJECT = 1
LEGACY_GOAL_OFFSET_WORLD = np.asarray((0.0, 0.0, 0.30), dtype=np.float32)
LEGACY_GOAL_FILTER_RADIUS_M = 0.035

OBJECT_COLOR = (80, 170, 255)
BACKGROUND_COLOR = (155, 155, 155)
UNKNOWN_COLOR = (255, 80, 200)
PARTIAL_OBJECT_COLOR = (255, 185, 80)
FULL_OBJECT_COLOR = (120, 220, 120)
MANO_COLOR = (90, 210, 170)
SHADOW_HAND_COLOR = (255, 145, 70)
AXIS_COLORS = ((255, 70, 70), (80, 220, 90), (80, 130, 255))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export RoboDex rollout samples as world-frame PLY files."
    )
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--view", choices=(*POINT_VIEWS, "all"), default="all")
    parser.add_argument("--split", choices=(*SPLIT_NAMES, "all"), default="all")
    parser.add_argument(
        "--status",
        choices=("success", "failure", "all"),
        default="all",
        help="Filter by rollout result; static-invalid exception rows are always excluded.",
    )
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mano-root", type=Path, default=Path("data/HandsAndObejects/mano")
    )
    parser.add_argument(
        "--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet")
    )
    parser.add_argument("--skip-mano", action="store_true")
    parser.add_argument("--axis-length-m", type=float, default=0.08)
    parser.add_argument("--axis-points", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_rollout_ply(build_arg_parser().parse_args())


def export_rollout_ply(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    rollout_root = args.rollout_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    dataset_meta = _read_json(rollout_root / "dataset.json")
    dataset_format = str(dataset_meta.get("dataset_format", dataset_meta.get("format", "")))
    if dataset_format not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported rollout format: {dataset_format}")
    shard_rows = _collect_shard_rows(rollout_root)
    selected = _select_rows(
        shard_rows,
        split=args.split,
        status=args.status,
        num_objects=args.num_objects,
        grasps_per_object=args.grasps_per_object,
        seed=args.seed,
    )
    views = POINT_VIEWS if args.view == "all" else (args.view,)
    is_grab = dataset_format == GRAB_FORMAT
    if is_grab and args.status != "all":
        raise ValueError("GRAB view datasets require --status all because no rollout is executed")
    mano_model = None
    if not args.skip_mano and not is_grab:
        mano_model = ManoModel(
            ManoModelConfig(mano_root=args.mano_root.expanduser().resolve(), device="cpu")
        )
    shadow_builder = (
        None
        if is_grab
        else ShadowHandMeshBuilder(args.dexgraspnet_root.expanduser().resolve())
    )
    grab_source_root = (
        Path(dataset_meta["source_root"]).expanduser().resolve()
        if is_grab and not args.skip_mano
        else None
    )
    grab_mano_cache = {}

    arrays_cache: dict[Path, dict[str, np.ndarray]] = {}
    records = []
    iterator = tqdm(
        selected,
        desc="rollout PLY exports",
        unit="sample",
        disable=args.no_progress,
        dynamic_ncols=True,
    )
    for selected_index, record in enumerate(iterator):
        arrays = arrays_cache.setdefault(record["shard_root"], _load_arrays(record["shard_root"]))
        records.append(
            _export_sample(
                arrays=arrays,
                row=record["metadata"],
                row_index=record["row_index"],
                shard_id=record["shard_id"],
                selected_index=selected_index,
                views=views,
                output_dir=output_dir,
                mano_model=mano_model,
                shadow_builder=shadow_builder,
                grab_source_root=grab_source_root,
                grab_mano_root=args.mano_root.expanduser().resolve(),
                grab_mano_cache=grab_mano_cache,
                axis_length_m=args.axis_length_m,
                axis_points=args.axis_points,
            )
        )

    manifest = {
        "rollout_root": rollout_root.as_posix(),
        "dataset_format": dataset_format,
        "frame": "robodex_world_z_up",
        "view": args.view,
        "split": args.split,
        "status": args.status,
        "seed": args.seed,
        "mano_exported": not args.skip_mano,
        "shadow_hand_exported": shadow_builder is not None,
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    return manifest


def _collect_shard_rows(rollout_root: Path) -> list[dict[str, Any]]:
    shard_roots = sorted((rollout_root / "shards").glob("shard_*"))
    if not shard_roots:
        raise FileNotFoundError(f"no rollout shards found under: {rollout_root / 'shards'}")
    records = []
    for shard_root in shard_roots:
        metadata_rows = _read_metadata_rows(shard_root / "metadata.jsonl")
        static_valid = _load_required_array(shard_root, "static_data_valid")
        rollout_success = _load_required_array(shard_root, "rollout_success")
        split_id = _load_required_array(shard_root, "split_id")
        if not (len(metadata_rows) == len(static_valid) == len(rollout_success) == len(split_id)):
            raise ValueError(f"metadata/array row count mismatch in {shard_root}")
        shard_id = int(shard_root.name.removeprefix("shard_"))
        for row_index, row in enumerate(metadata_rows):
            records.append(
                {
                    "shard_root": shard_root,
                    "shard_id": shard_id,
                    "row_index": row_index,
                    "metadata": row,
                    "static_valid": bool(static_valid[row_index]),
                    "rollout_success": bool(rollout_success[row_index]),
                    "split_id": int(split_id[row_index]),
                }
            )
    return records


def _select_rows(records, *, split, status, num_objects, grasps_per_object, seed):
    candidates = []
    for record in records:
        if not record["static_valid"]:
            continue
        if split != "all" and record["split_id"] != SPLIT_NAMES.index(split):
            continue
        if status == "success" and not record["rollout_success"]:
            continue
        if status == "failure" and record["rollout_success"]:
            continue
        candidates.append(record)
    by_object = defaultdict(list)
    for record in candidates:
        object_code = str(
            record["metadata"].get("object_code")
            or record["metadata"].get("object_name", "")
        )
        if object_code:
            by_object[object_code].append(record)
    eligible = sorted(code for code, rows in by_object.items() if len(rows) >= grasps_per_object)
    if len(eligible) < num_objects:
        raise ValueError(
            f"requested {num_objects} objects with {grasps_per_object} grasps each, "
            f"but only {len(eligible)} objects satisfy the filters"
        )
    rng = np.random.default_rng(seed)
    selected = []
    for object_code in rng.choice(eligible, size=num_objects, replace=False):
        rows = by_object[str(object_code)]
        indices = rng.choice(len(rows), size=grasps_per_object, replace=False)
        selected.extend(rows[int(index)] for index in indices)
    return selected


def _load_arrays(shard_root: Path) -> dict[str, np.ndarray]:
    arrays_root = shard_root / "arrays"
    keys = (
        "full_points_world",
        "world_T_object",
        "world_T_wrist",
        "world_T_top_camera",
        "world_T_side_camera",
        "mano_global_orient_world",
        "mano_root_translation_world",
        "mano_hand_pose",
        "mano_betas",
        "hand_joint_positions",
        "grasp_index",
        "split_id",
        "rollout_success",
    )
    keys += tuple(
        f"{prefix}_{view}{suffix}"
        for view in POINT_VIEWS
        for prefix, suffix in (
            ("partial_points", "_world"),
            ("point_semantic", ""),
            ("object_partial_points", "_world"),
            ("contact_target", ""),
            ("contact_distance_m", ""),
            ("contact_binary", ""),
        )
    )
    return {key: np.load(arrays_root / f"{key}.npy", mmap_mode="r") for key in keys}


def _export_sample(
    *, arrays, row, row_index, shard_id, selected_index, views, output_dir,
    mano_model, shadow_builder, grab_source_root, grab_mano_root, grab_mano_cache,
    axis_length_m, axis_points,
):
    object_code = str(
        row.get("object_code") or row.get("object_name", "object")
    ).replace("/", "_")
    grasp_index = int(row.get("grasp_index", arrays["grasp_index"][row_index]))
    sample_dir = output_dir / (
        f"sample_{selected_index:04d}_shard_{shard_id:03d}_row_{row_index:06d}_"
        f"{object_code}_grasp_{grasp_index:06d}"
    )
    sample_dir.mkdir(parents=True)
    full_object = np.asarray(arrays["full_points_world"][row_index], np.float32)
    goal_center_world = (
        np.asarray(arrays["world_T_object"][row_index, :3, 3], np.float32)
        + LEGACY_GOAL_OFFSET_WORLD
    )
    world_t_wrist = np.asarray(arrays["world_T_wrist"][row_index], np.float32)
    wrist_rotation = world_t_wrist[:3, :3]
    wrist_rot6d = wrist_rotation[:, :2].T.reshape(-1)
    shadow_vertices = None
    if shadow_builder is not None:
        shadow_pose = np.concatenate(
            [
                world_t_wrist[:3, 3],
                wrist_rot6d,
                np.asarray(arrays["hand_joint_positions"][row_index], np.float32),
            ]
        )
        shadow_mesh = shadow_builder.mesh_from_hand_pose(shadow_pose)
        shadow_vertices = np.asarray(shadow_mesh.vertices, np.float32)
        write_colored_mesh_ply(
            sample_dir / "shadow_hand_gt_world.ply",
            shadow_vertices,
            shadow_mesh.faces,
            _solid_colors(len(shadow_vertices), SHADOW_HAND_COLOR),
        )
    mano_vertices = None
    mano_faces = None
    if grab_source_root is not None:
        mano_vertices, mano_faces = _grab_mano_mesh(
            arrays, row, row_index, grab_source_root, grab_mano_root, grab_mano_cache
        )
    elif mano_model is not None:
        mano_output = mano_model.forward(
            global_orient=np.asarray(arrays["mano_global_orient_world"][row_index], np.float32).copy(),
            hand_pose=np.asarray(arrays["mano_hand_pose"][row_index], np.float32).copy(),
            betas=np.asarray(arrays["mano_betas"][row_index], np.float32).copy(),
            transl=np.asarray(arrays["mano_root_translation_world"][row_index], np.float32).copy(),
        )
        mano_vertices = np.asarray(mano_output["vertices"][0], np.float32)
        mano_faces = mano_model.faces
    if mano_vertices is not None:
        write_colored_mesh_ply(
            sample_dir / "mano_gt_world.ply",
            mano_vertices,
            mano_faces,
            _solid_colors(len(mano_vertices), MANO_COLOR),
        )
    write_colored_point_cloud_ply(
        sample_dir / "full_object_world.ply",
        full_object,
        _solid_colors(len(full_object), FULL_OBJECT_COLOR),
    )

    view_metrics = {}
    for view in views:
        points = np.asarray(arrays[f"partial_points_{view}_world"][row_index], np.float32)
        semantic = np.asarray(arrays[f"point_semantic_{view}"][row_index], np.int64)
        object_points = np.asarray(
            arrays[f"object_partial_points_{view}_world"][row_index], np.float32
        )
        contact = np.asarray(arrays[f"contact_target_{view}"][row_index], np.float32)
        distance = np.asarray(arrays[f"contact_distance_m_{view}"][row_index], np.float32)
        binary = np.asarray(arrays[f"contact_binary_{view}"][row_index], np.float32)
        keep = np.linalg.norm(points - goal_center_world, axis=1) > LEGACY_GOAL_FILTER_RADIUS_M
        removed_goal_site_points = int(np.count_nonzero(~keep))
        points = points[keep]
        semantic = semantic[keep]
        contact = contact[keep]
        distance = distance[keep]
        binary = binary[keep]
        write_colored_point_cloud_ply(
            sample_dir / f"{view}_scene_semantic_world.ply", points, _semantic_colors(semantic)
        )
        write_colored_point_cloud_ply(
            sample_dir / f"{view}_contact_heatmap_world.ply", points, _heatmap_colors(contact)
        )
        write_colored_point_cloud_ply(
            sample_dir / f"{view}_contact_binary_world.ply", points, _binary_colors(binary)
        )
        write_colored_point_cloud_ply(
            sample_dir / f"{view}_object_partial_world.ply",
            object_points,
            _solid_colors(len(object_points), PARTIAL_OBJECT_COLOR),
        )
        combined_points = [points, full_object]
        combined_colors = [_semantic_colors(semantic), _solid_colors(len(full_object), FULL_OBJECT_COLOR)]
        if shadow_vertices is not None:
            combined_points.append(shadow_vertices)
            combined_colors.append(_solid_colors(len(shadow_vertices), SHADOW_HAND_COLOR))
        if mano_vertices is not None:
            combined_points.append(mano_vertices)
            combined_colors.append(_solid_colors(len(mano_vertices), MANO_COLOR))
        for transform in _view_transforms(arrays, row_index, view):
            axis_points_world, axis_colors = _axis_points(transform, axis_length_m, axis_points)
            combined_points.append(axis_points_world)
            combined_colors.append(axis_colors)
        write_colored_point_cloud_ply(
            sample_dir / f"{view}_combined_world.ply",
            np.concatenate(combined_points),
            np.concatenate(combined_colors),
        )
        view_metrics[view] = _metrics(points, semantic, contact, distance, binary)
        view_metrics[view]["removed_legacy_goal_site_points"] = removed_goal_site_points

    metadata = {
        "selected_index": selected_index,
        "shard_id": shard_id,
        "dataset_index_in_shard": row_index,
        "object_code": str(row.get("object_code") or row.get("object_name", "")),
        "grasp_index": grasp_index,
        "split": _split_name(int(arrays["split_id"][row_index])),
        "rollout_success": bool(arrays["rollout_success"][row_index]),
        "ik_success": row.get("ik_success"),
        "ik_position_error_m": row.get("ik_position_error_m"),
        "ik_rotation_error_deg": row.get("ik_rotation_error_deg"),
        "terminated_early": row.get("terminated_early"),
        "frame": "robodex_world_z_up",
        "shadow_hand_file": (
            None
            if shadow_vertices is None
            else (sample_dir / "shadow_hand_gt_world.ply").as_posix()
        ),
        "mano_file": None if mano_vertices is None else (sample_dir / "mano_gt_world.ply").as_posix(),
        "hand_colors": {
            "shadow_hand": list(SHADOW_HAND_COLOR),
            "mano": list(MANO_COLOR),
        },
        "views": list(views),
        "metrics": view_metrics,
        "sample_dir": sample_dir.as_posix(),
    }
    _write_json(sample_dir / "metadata.json", metadata)
    return metadata


def _view_transforms(arrays, row_index, view):
    transforms = [np.asarray(arrays["world_T_wrist"][row_index], np.float32)]
    if view in ("top", "fused"):
        transforms.append(np.asarray(arrays["world_T_top_camera"][row_index], np.float32))
    if view in ("side", "fused"):
        transforms.append(np.asarray(arrays["world_T_side_camera"][row_index], np.float32))
    return transforms


def _grab_mano_mesh(
    arrays,
    row,
    row_index,
    source_root,
    mano_root,
    model_cache,
):
    sample_path = source_root / str(row["sample_path"])
    with np.load(sample_path, allow_pickle=False) as sample:
        subject_id = str(row["subject_id"])
        model = model_cache.get(subject_id)
        if model is None:
            model = create_mano_model_quietly(
                model_path=(mano_root / "models").as_posix(),
                is_rhand=True,
                use_pca=False,
                flat_hand_mean=True,
                batch_size=1,
                v_template=torch.from_numpy(
                    np.asarray(sample["right_vtemp_vertices"], dtype=np.float32)
                ),
            ).cpu().eval()
            model_cache[subject_id] = model
    with torch.no_grad():
        output = model(
            global_orient=torch.from_numpy(
                np.asarray(
                    arrays["mano_global_orient_world"][row_index], np.float32
                ).reshape(1, 3).copy()
            ),
            hand_pose=torch.from_numpy(
                np.asarray(arrays["mano_hand_pose"][row_index], np.float32).reshape(
                    1, 45
                ).copy()
            ),
            betas=torch.from_numpy(
                np.asarray(arrays["mano_betas"][row_index], np.float32).reshape(
                    1, 10
                ).copy()
            ),
            transl=torch.from_numpy(
                np.asarray(
                    arrays["mano_root_translation_world"][row_index], np.float32
                ).reshape(1, 3).copy()
            ),
        )
    return (
        np.asarray(output.vertices[0], np.float32),
        np.asarray(model.faces, np.int64),
    )


def _axis_points(transform, length, count):
    steps = np.linspace(0.0, length, max(2, count), dtype=np.float32)
    origin = np.asarray(transform, np.float32)[:3, 3]
    rotation = np.asarray(transform, np.float32)[:3, :3]
    points, colors = [], []
    for axis, color in zip(np.eye(3, dtype=np.float32), AXIS_COLORS):
        points.append(origin + (steps[:, None] * axis) @ rotation.T)
        colors.append(_solid_colors(len(steps), color))
    return np.concatenate(points), np.concatenate(colors)


def _metrics(points, semantic, contact, distance, binary):
    object_mask = semantic == POINT_SEMANTIC_OBJECT
    xyz_min = points.min(axis=0) if len(points) else np.zeros(3)
    xyz_max = points.max(axis=0) if len(points) else np.zeros(3)
    return {
        "point_count": int(len(points)),
        "object_count": int(np.count_nonzero(object_mask)),
        "object_ratio": float(np.mean(object_mask)) if len(points) else 0.0,
        "xyz_min_m": xyz_min.astype(float).tolist(),
        "xyz_max_m": xyz_max.astype(float).tolist(),
        "contact_max": float(contact.max()) if len(contact) else 0.0,
        "contact_mean": float(contact.mean()) if len(contact) else 0.0,
        "contact_positive_count_gt_0_5": int(np.count_nonzero(contact > 0.5)),
        "contact_binary_count": int(np.count_nonzero(binary > 0.5)),
        "object_distance_mean_m": float(distance[object_mask].mean()) if np.any(object_mask) else 0.0,
    }


def _semantic_colors(semantic):
    semantic = np.asarray(semantic).reshape(-1)
    colors = _solid_colors(len(semantic), BACKGROUND_COLOR)
    colors[semantic < 0] = UNKNOWN_COLOR
    colors[semantic == POINT_SEMANTIC_OBJECT] = OBJECT_COLOR
    return colors


def _heatmap_colors(values):
    values = np.clip(np.asarray(values, np.float32).reshape(-1), 0.0, 1.0)
    return np.stack(
        [255.0 * values, 90.0 * (1.0 - values), 255.0 * (1.0 - values)], axis=1
    ).round().astype(np.uint8)


def _binary_colors(values):
    mask = np.asarray(values).reshape(-1) > 0.5
    colors = _solid_colors(len(mask), BACKGROUND_COLOR)
    colors[mask] = (255, 40, 20)
    return colors


def _solid_colors(count, color):
    return np.repeat(np.asarray(color, np.uint8)[None, :], int(count), axis=0)


def _load_required_array(shard_root, key):
    path = shard_root / "arrays" / f"{key}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"missing rollout array: {path}")
    return np.load(path, mmap_mode="r")


def _read_metadata_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing rollout metadata: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path, payload):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _split_name(split_id):
    return SPLIT_NAMES[split_id] if 0 <= split_id < len(SPLIT_NAMES) else str(split_id)


def _validate_args(args):
    if not args.rollout_root.is_dir():
        raise FileNotFoundError(f"--rollout-root does not exist: {args.rollout_root}")
    if args.num_objects <= 0 or args.grasps_per_object <= 0:
        raise ValueError("sample counts must be positive")
    if args.axis_length_m <= 0.0 or args.axis_points < 2:
        raise ValueError("axis length must be positive and axis points must be at least 2")


if __name__ == "__main__":
    main()
