from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, SPLIT_NAMES
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.scripts.debug.sample_selection import select_object_grasps


SUPPORTED_FORMATS = {
    "grasp_generator_paired_mano_wrist_scene_contact_packed_v5",
    "grasp_generator_paired_mano_wrist_scene_contact_packed_v6",
    "grasp_generator_paired_mano_world_scene_contact_packed_v7",
}
POINT_SEMANTIC_OBJECT = 1
POINT_SEMANTIC_TABLE = 2

OBJECT_COLOR = (80, 170, 255)
TABLE_COLOR = (155, 155, 155)
FULL_OBJECT_COLOR = (120, 220, 120)
PARTIAL_OBJECT_COLOR = (255, 185, 80)
MANO_COLOR = (90, 210, 170)
SHADOW_COLOR = (255, 150, 70)
AXIS_X_COLOR = (255, 70, 70)
AXIS_Y_COLOR = (80, 220, 90)
AXIS_Z_COLOR = (80, 130, 255)
PLANE_NORMAL_COLOR = (255, 230, 80)
UNKNOWN_COLOR = (255, 80, 200)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export packed v5/v6 wrist-scene samples as wrist-camera-frame PLY files."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="all",
        help="Packed split to export. Indices are relative to this selected split.",
    )
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--skip-hand-meshes", action="store_true")
    parser.add_argument(
        "--skip-shadow-hand",
        action="store_true",
        help=(
            "Skip the legacy DexGraspNet Shadow Hand comparison while retaining MANO. "
            "Shadow Hand is always skipped for GRAB datasets."
        ),
    )
    parser.add_argument("--axis-length-m", type=float, default=0.06)
    parser.add_argument("--axis-points", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_wrist_scene_packed_v5(build_arg_parser().parse_args())


def export_wrist_scene_packed_v5(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    packed_root = args.packed_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    dataset_meta = _read_json(packed_root / "dataset.json")
    dataset_format = str(dataset_meta.get("dataset_format"))
    if dataset_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"expected one of {sorted(SUPPORTED_FORMATS)}, got {dataset_meta.get('dataset_format')}"
        )
    arrays = _load_arrays(packed_root / "arrays")
    rows = _read_metadata_rows(packed_root / "metadata.jsonl")
    normalizer = GraspDataNormalizer(**dict(dataset_meta["normalization"]))
    source_dataset = str(dataset_meta.get("source_dataset", "DexGraspNet"))
    is_grab = source_dataset.casefold() == "grab"
    mano_model = None
    shadow_builder = None
    if not bool(args.skip_hand_meshes):
        mano_model = ManoModel(
            ManoModelConfig(
                mano_root=args.mano_asset_root.resolve(),
                mano_side=str(args.mano_side),
            )
        )
    if (
        not bool(args.skip_hand_meshes)
        and not bool(args.skip_shadow_hand)
        and not is_grab
    ):
        shadow_builder = ShadowHandMeshBuilder(args.dexgraspnet_root.resolve())

    selected_rows = _select_rows(
        arrays=arrays,
        metadata_rows=rows,
        split=str(args.split),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )
    records = []
    iterator = tqdm(
        selected_rows,
        desc="wrist scene exports",
        unit="sample",
        disable=bool(args.no_progress),
    )
    for selected_index, row_index in iterator:
        records.append(
            _export_one_sample(
                arrays=arrays,
                metadata_rows=rows,
                dataset_meta=dataset_meta,
                normalizer=normalizer,
                mano_model=mano_model,
                shadow_builder=shadow_builder,
                selected_index=selected_index,
                row_index=row_index,
                output_dir=output_dir,
                axis_length_m=float(args.axis_length_m),
                axis_points=int(args.axis_points),
            )
        )

    manifest = {
        "packed_root": packed_root.as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": str(args.split),
        "num_objects": int(args.num_objects),
        "grasps_per_object": int(args.grasps_per_object),
        "seed": int(args.seed),
        "source_dataset": source_dataset,
        "mano_exported": mano_model is not None,
        "shadow_hand_exported": shadow_builder is not None,
        "frame": "wrist_camera",
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    return manifest


def _export_one_sample(
    *,
    arrays: dict[str, np.ndarray],
    metadata_rows: list[dict[str, Any]],
    dataset_meta: dict[str, Any],
    normalizer: GraspDataNormalizer,
    mano_model: ManoModel | None,
    shadow_builder: ShadowHandMeshBuilder | None,
    selected_index: int,
    row_index: int,
    output_dir: Path,
    axis_length_m: float,
    axis_points: int,
) -> dict[str, Any]:
    row = metadata_rows[row_index] if row_index < len(metadata_rows) else {}
    sample_dir = output_dir / _sample_dir_name(selected_index, row_index, row, arrays)
    sample_dir.mkdir(parents=True)

    camera_T_object = np.asarray(arrays["camera_T_object"][row_index], dtype=np.float32)
    object_T_camera = _object_T_camera(arrays, row_index)
    scene_points_camera = normalizer.denormalize_points(arrays["partial_points"][row_index])
    contact_target = np.asarray(arrays["contact_target"][row_index], dtype=np.float32)
    contact_distance_m = np.asarray(arrays["contact_distance_m"][row_index], dtype=np.float32)
    contact_binary = np.asarray(arrays["contact_binary"][row_index], dtype=np.float32)
    semantic = np.asarray(arrays["point_semantic"][row_index], dtype=np.int64)
    object_mask = semantic == POINT_SEMANTIC_OBJECT
    table_mask = semantic == POINT_SEMANTIC_TABLE
    unknown_mask = ~(object_mask | table_mask)

    full_object_camera = _transform_points(
        camera_T_object,
        arrays["full_points_object"][row_index],
    )
    object_partial_points_camera = np.asarray(
        arrays["object_partial_points_camera"][row_index],
        dtype=np.float32,
    )
    scene_points_world = np.asarray(arrays["scene_points_object"][row_index], dtype=np.float32)
    full_object_world = np.asarray(arrays["full_points_object"][row_index], dtype=np.float32)
    object_partial_points_world = _transform_points(
        object_T_camera,
        object_partial_points_camera,
    )
    scene_points_object_to_camera = _transform_points(
        camera_T_object,
        arrays["scene_points_object"][row_index],
    )

    paths = {
        "scene_semantic": sample_dir / "scene_points_camera_semantic.ply",
        "scene_contact": sample_dir / "contact_target_camera.ply",
        "full_object": sample_dir / "full_object_camera.ply",
        "object_partial": sample_dir / "object_partial_points_camera.ply",
        "world_scene_combined": sample_dir / "world_scene_combined.ply",
    }
    if mano_model is not None:
        paths["mano_mesh"] = sample_dir / "mano_gt_camera.ply"
    if shadow_builder is not None:
        paths["shadow_mesh"] = sample_dir / "shadow_hand_camera.ply"

    write_colored_point_cloud_ply(
        paths["scene_semantic"],
        scene_points_camera,
        _semantic_colors(semantic),
    )
    write_colored_point_cloud_ply(
        paths["scene_contact"],
        scene_points_camera,
        _heatmap_colors(contact_target),
    )
    write_colored_point_cloud_ply(
        paths["full_object"],
        full_object_camera,
        _solid_colors(full_object_camera.shape[0], FULL_OBJECT_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["object_partial"],
        object_partial_points_camera,
        _solid_colors(object_partial_points_camera.shape[0], PARTIAL_OBJECT_COLOR),
    )
    camera_axes_world_points, camera_axes_world_colors = _camera_axes_world_points(
        object_T_camera=object_T_camera,
        axis_length_m=axis_length_m,
        axis_points=axis_points,
    )
    camera_origin_world_points, camera_origin_world_colors = _camera_origin_world_points(
        object_T_camera=object_T_camera,
        radius_m=axis_length_m * 0.08,
        points_per_axis=axis_points,
    )
    camera_frustum_world_points, camera_frustum_world_colors = _camera_frustum_world_points(
        object_T_camera=object_T_camera,
        depth_m=axis_length_m,
        half_extent_m=axis_length_m * 0.35,
        edge_points=axis_points,
    )
    mano_vertices_world = None
    shadow_vertices_world = None
    shadow_faces = None
    mano_faces = None
    if mano_model is not None:
        mano_vertices_camera, mano_faces = _mano_mesh_camera(
            arrays=arrays,
            row_index=row_index,
            mano_model=mano_model,
        )
        mano_vertices_world = _transform_points(object_T_camera, mano_vertices_camera)
        write_colored_mesh_ply(
            paths["mano_mesh"],
            mano_vertices_camera,
            mano_faces,
            _solid_colors(mano_vertices_camera.shape[0], MANO_COLOR),
        )
    if shadow_builder is not None:
        shadow_vertices_camera, shadow_faces = _shadow_mesh_camera(
            arrays=arrays,
            row_index=row_index,
            shadow_builder=shadow_builder,
        )
        shadow_vertices_world = _transform_points(object_T_camera, shadow_vertices_camera)
        write_colored_mesh_ply(
            paths["shadow_mesh"],
            shadow_vertices_camera,
            shadow_faces,
            _solid_colors(shadow_vertices_camera.shape[0], SHADOW_COLOR),
        )
    _write_combined_world_scene(
        paths["world_scene_combined"],
        scene_points_world=scene_points_world,
        semantic=semantic,
        object_partial_points_world=object_partial_points_world,
        full_object_world=full_object_world,
        camera_axes_world=(camera_axes_world_points, camera_axes_world_colors),
        camera_origin_world=(camera_origin_world_points, camera_origin_world_colors),
        camera_frustum_world=(camera_frustum_world_points, camera_frustum_world_colors),
        mano_vertices_world=mano_vertices_world,
        shadow_vertices_world=shadow_vertices_world,
    )

    metrics = _sample_metrics(
        scene_points_camera=scene_points_camera,
        semantic=semantic,
        contact_target=contact_target,
        contact_distance_m=contact_distance_m,
        contact_binary=contact_binary,
        unknown_count=int(np.count_nonzero(unknown_mask)),
    )
    metadata = {
        "selected_index": int(selected_index),
        "dataset_index": int(row_index),
        "object_code": str(row.get("object_code", "")),
        "grasp_index": int(row.get("grasp_index", arrays["grasp_index"][row_index])),
        "split": _split_name(arrays, row_index),
        "source_dataset": str(dataset_meta.get("source_dataset", "DexGraspNet")),
        "frame": "wrist_camera",
        "world_frame": str(dataset_meta.get("world_frame", "dexgraspnet_object_frame")),
        "wrist_camera_origin_world": np.asarray(
            object_T_camera, dtype=np.float32
        )[:3, 3].astype(float).tolist(),
        "camera_offset_m": row.get("camera_offset_m"),
        "plane_size_m": row.get("plane_size_m"),
        "camera_position_jitter_object": row.get("camera_position_jitter_object"),
        "view_jitter_rotvec": row.get("view_jitter_rotvec"),
        "roll_jitter_rad": row.get("roll_jitter_rad"),
        "metrics": metrics,
        "ply_files": {key: path.as_posix() for key, path in sorted(paths.items())},
    }
    _write_json(sample_dir / "metadata.json", metadata)
    return metadata


def _load_arrays(arrays_root: Path) -> dict[str, np.ndarray]:
    required = (
        "partial_points",
        "contact_target",
        "contact_distance_m",
        "contact_binary",
        "point_semantic",
        "grasp_index",
        "scene_points_object",
        "object_partial_points_camera",
        "full_points_object",
        "camera_T_object",
        "plane_center_object",
        "plane_normal_object",
        "object_T_wrist",
        "mano_global_orient_object",
        "mano_root_translation_object",
        "mano_pose_object",
        "mano_betas",
        "hand_target",
    )
    optional = ("split_id",)
    arrays: dict[str, np.ndarray] = {}
    for key in required:
        path = arrays_root / f"{key}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing packed wrist-scene array: {path}")
        arrays[key] = np.load(path, mmap_mode="r")
    for key in optional:
        path = arrays_root / f"{key}.npy"
        if path.is_file():
            arrays[key] = np.load(path, mmap_mode="r")
    return arrays


def _select_rows(
    *,
    arrays: dict[str, np.ndarray],
    metadata_rows: list[dict[str, Any]],
    split: str,
    num_objects: int,
    grasps_per_object: int,
    seed: int,
) -> list[tuple[int, int]]:
    total_rows = int(arrays["partial_points"].shape[0])
    if split == "all":
        rows = list(range(total_rows))
    else:
        if "split_id" not in arrays:
            raise FileNotFoundError("split filtering requires arrays/split_id.npy")
        split_id = SPLIT_NAMES.index(split)
        rows = np.flatnonzero(np.asarray(arrays["split_id"]) == split_id).astype(np.int64).tolist()
    selected_positions = select_object_grasps(
        metadata_rows,
        rows,
        num_objects=num_objects,
        grasps_per_object=grasps_per_object,
        seed=seed,
    )
    return [(position, int(rows[position])) for position in selected_positions]


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"transform must have shape (4, 4), got {transform.shape}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _object_T_camera(arrays: dict[str, np.ndarray], row_index: int) -> np.ndarray:
    if "object_T_camera" in arrays:
        return np.asarray(arrays["object_T_camera"][row_index], dtype=np.float32).reshape(4, 4)
    return _invert_transform(np.asarray(arrays["camera_T_object"][row_index], dtype=np.float32))


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _camera_axes_world_points(
    *,
    object_T_camera: np.ndarray,
    axis_length_m: float,
    axis_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _axis_points(object_T_camera, axis_length_m, axis_points)


def _camera_origin_world_points(
    *,
    object_T_camera: np.ndarray,
    radius_m: float,
    points_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    transform = np.asarray(object_T_camera, dtype=np.float32).reshape(4, 4)
    center = transform[:3, 3]
    radius = max(float(radius_m), 1e-4)
    steps = np.linspace(-radius, radius, max(3, int(points_per_axis)), dtype=np.float32)
    local_points = np.concatenate(
        [
            np.stack([steps, np.zeros_like(steps), np.zeros_like(steps)], axis=1),
            np.stack([np.zeros_like(steps), steps, np.zeros_like(steps)], axis=1),
            np.stack([np.zeros_like(steps), np.zeros_like(steps), steps], axis=1),
        ],
        axis=0,
    )
    points = center[None, :] + local_points
    colors = _solid_colors(points.shape[0], AXIS_Z_COLOR)
    return points.astype(np.float32), colors


def _camera_frustum_world_points(
    *,
    object_T_camera: np.ndarray,
    depth_m: float,
    half_extent_m: float,
    edge_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    depth = float(depth_m)
    half = float(half_extent_m)
    corners = np.asarray(
        [
            [-half, -half, depth],
            [half, -half, depth],
            [half, half, depth],
            [-half, half, depth],
        ],
        dtype=np.float32,
    )
    origin = np.zeros((1, 3), dtype=np.float32)
    local_segments = []
    for corner in corners:
        local_segments.append(_line_points(origin[0], corner, edge_points))
    for start, stop in zip(corners, np.roll(corners, shift=-1, axis=0)):
        local_segments.append(_line_points(start, stop, edge_points))
    forward = _line_points(np.zeros(3, dtype=np.float32), np.array([0.0, 0.0, depth * 1.35], dtype=np.float32), edge_points)
    local_points = np.concatenate([*local_segments, forward], axis=0)
    world_points = _transform_points(object_T_camera, local_points)
    colors = _solid_colors(world_points.shape[0], AXIS_Z_COLOR)
    frustum_count = sum(segment.shape[0] for segment in local_segments)
    colors[frustum_count:] = np.asarray((255, 230, 80), dtype=np.uint8)
    return world_points, colors


def _write_combined_world_scene(
    path: Path,
    *,
    scene_points_world: np.ndarray,
    semantic: np.ndarray,
    object_partial_points_world: np.ndarray,
    full_object_world: np.ndarray,
    camera_axes_world: tuple[np.ndarray, np.ndarray],
    camera_origin_world: tuple[np.ndarray, np.ndarray],
    camera_frustum_world: tuple[np.ndarray, np.ndarray],
    mano_vertices_world: np.ndarray | None,
    shadow_vertices_world: np.ndarray | None,
) -> None:
    points_parts = [
        np.asarray(scene_points_world, dtype=np.float32),
        np.asarray(object_partial_points_world, dtype=np.float32),
        np.asarray(full_object_world, dtype=np.float32),
        camera_axes_world[0],
        camera_origin_world[0],
        camera_frustum_world[0],
    ]
    color_parts = [
        _semantic_colors(semantic),
        _solid_colors(object_partial_points_world.shape[0], PARTIAL_OBJECT_COLOR),
        _solid_colors(full_object_world.shape[0], FULL_OBJECT_COLOR),
        camera_axes_world[1],
        camera_origin_world[1],
        camera_frustum_world[1],
    ]
    if mano_vertices_world is not None:
        points_parts.append(np.asarray(mano_vertices_world, dtype=np.float32))
        color_parts.append(_solid_colors(mano_vertices_world.shape[0], MANO_COLOR))
    if shadow_vertices_world is not None:
        points_parts.append(np.asarray(shadow_vertices_world, dtype=np.float32))
        color_parts.append(_solid_colors(shadow_vertices_world.shape[0], SHADOW_COLOR))
    write_colored_point_cloud_ply(
        path,
        np.concatenate(points_parts, axis=0),
        np.concatenate(color_parts, axis=0),
    )


def _line_points(start: np.ndarray, stop: np.ndarray, count: int) -> np.ndarray:
    steps = np.linspace(0.0, 1.0, max(2, int(count)), dtype=np.float32)
    start = np.asarray(start, dtype=np.float32).reshape(3)
    stop = np.asarray(stop, dtype=np.float32).reshape(3)
    return start[None, :] + steps[:, None] * (stop - start)[None, :]


def _mano_mesh_camera(
    *,
    arrays: dict[str, np.ndarray],
    row_index: int,
    mano_model: ManoModel,
) -> tuple[np.ndarray, np.ndarray]:
    mano_pose = np.asarray(arrays["mano_pose_object"][row_index], dtype=np.float32).reshape(48)
    output = mano_model.forward(
        global_orient=np.asarray(arrays["mano_global_orient_object"][row_index], dtype=np.float32).reshape(3).copy(),
        hand_pose=mano_pose[3:].copy(),
        betas=np.asarray(arrays["mano_betas"][row_index], dtype=np.float32).reshape(10).copy(),
        transl=np.asarray(arrays["mano_root_translation_object"][row_index], dtype=np.float32).reshape(3).copy(),
    )
    vertices_object = output["vertices"][0].astype(np.float32)
    vertices_camera = _transform_points(arrays["camera_T_object"][row_index], vertices_object)
    return vertices_camera, mano_model.faces


def _shadow_mesh_camera(
    *,
    arrays: dict[str, np.ndarray],
    row_index: int,
    shadow_builder: ShadowHandMeshBuilder,
) -> tuple[np.ndarray, np.ndarray]:
    normalizer = GraspDataNormalizer()
    object_T_wrist = np.asarray(arrays["object_T_wrist"][row_index], dtype=np.float32).reshape(4, 4)
    wrist_translation = object_T_wrist[:3, 3]
    wrist_rot6d = object_T_wrist[:3, :3][:, :2].T.reshape(-1).astype(np.float32)
    hand_target = normalizer.denormalize_hand_target(arrays["hand_target"][row_index])
    hand_pose = np.concatenate([wrist_translation, wrist_rot6d, hand_target], axis=0)
    mesh = shadow_builder.mesh_from_hand_pose(hand_pose)
    vertices_camera = _transform_points(arrays["camera_T_object"][row_index], mesh.vertices)
    return vertices_camera.astype(np.float32), mesh.faces.astype(np.int64)


def _axis_points(
    transform: np.ndarray,
    axis_length_m: float,
    axis_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    steps = np.linspace(0.0, axis_length_m, max(2, axis_points), dtype=np.float32)
    axes = (
        (np.array([1.0, 0.0, 0.0], dtype=np.float32), AXIS_X_COLOR),
        (np.array([0.0, 1.0, 0.0], dtype=np.float32), AXIS_Y_COLOR),
        (np.array([0.0, 0.0, 1.0], dtype=np.float32), AXIS_Z_COLOR),
    )
    points = []
    colors = []
    for direction, color in axes:
        axis_points_object = steps[:, None] * direction[None, :]
        points.append(_transform_points(transform, axis_points_object))
        colors.append(_solid_colors(axis_points_object.shape[0], color))
    return np.concatenate(points, axis=0), np.concatenate(colors, axis=0)


def _semantic_colors(semantic: np.ndarray) -> np.ndarray:
    semantic = np.asarray(semantic, dtype=np.int64).reshape(-1)
    colors = _solid_colors(semantic.shape[0], UNKNOWN_COLOR)
    colors[semantic == POINT_SEMANTIC_OBJECT] = np.asarray(OBJECT_COLOR, dtype=np.uint8)
    colors[semantic == POINT_SEMANTIC_TABLE] = np.asarray(TABLE_COLOR, dtype=np.uint8)
    return colors


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    values = np.clip(values, 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _sample_metrics(
    *,
    scene_points_camera: np.ndarray,
    semantic: np.ndarray,
    contact_target: np.ndarray,
    contact_distance_m: np.ndarray,
    contact_binary: np.ndarray,
    unknown_count: int,
) -> dict[str, Any]:
    count = int(scene_points_camera.shape[0])
    object_count = int(np.count_nonzero(semantic == POINT_SEMANTIC_OBJECT))
    table_count = int(np.count_nonzero(semantic == POINT_SEMANTIC_TABLE))
    norms = np.linalg.norm(scene_points_camera, axis=1)
    xyz_min = np.min(scene_points_camera, axis=0) if count else np.zeros(3, dtype=np.float32)
    xyz_max = np.max(scene_points_camera, axis=0) if count else np.zeros(3, dtype=np.float32)
    return {
        "point_count": count,
        "object_count": object_count,
        "table_count": table_count,
        "unknown_count": int(unknown_count),
        "object_ratio": float(object_count / max(count, 1)),
        "table_ratio": float(table_count / max(count, 1)),
        "xyz_min_m": xyz_min.astype(float).tolist(),
        "xyz_max_m": xyz_max.astype(float).tolist(),
        "norm_min_m": float(np.min(norms)) if norms.size else 0.0,
        "norm_max_m": float(np.max(norms)) if norms.size else 0.0,
        "norm_mean_m": float(np.mean(norms)) if norms.size else 0.0,
        "contact_min": float(np.min(contact_target)) if contact_target.size else 0.0,
        "contact_max": float(np.max(contact_target)) if contact_target.size else 0.0,
        "contact_mean": float(np.mean(contact_target)) if contact_target.size else 0.0,
        "contact_positive_count_gt_0_5": int(np.count_nonzero(contact_target > 0.5)),
        "contact_binary_count": int(np.count_nonzero(contact_binary > 0.5)),
        "object_distance_mean_m": float(
            np.mean(contact_distance_m[semantic == POINT_SEMANTIC_OBJECT])
        )
        if object_count
        else 0.0,
    }


def _sample_dir_name(
    selected_index: int,
    row_index: int,
    row: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> str:
    object_code = str(row.get("object_code", "object")).replace("/", "_")
    grasp_index = int(row.get("grasp_index", arrays["grasp_index"][row_index]))
    return f"sample_{selected_index:06d}_row_{row_index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _split_name(arrays: dict[str, np.ndarray], row_index: int) -> str:
    if "split_id" not in arrays:
        return ""
    split_id = int(arrays["split_id"][row_index])
    if 0 <= split_id < len(SPLIT_NAMES):
        return SPLIT_NAMES[split_id]
    return str(split_id)


def _read_metadata_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_args(args: argparse.Namespace) -> None:
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if args.num_objects <= 0:
        raise ValueError("--num-objects must be positive")
    if args.grasps_per_object <= 0:
        raise ValueError("--grasps-per-object must be positive")
    if args.axis_length_m <= 0.0:
        raise ValueError("--axis-length-m must be positive")
    if args.axis_points <= 1:
        raise ValueError("--axis-points must be greater than 1")


if __name__ == "__main__":
    main()
