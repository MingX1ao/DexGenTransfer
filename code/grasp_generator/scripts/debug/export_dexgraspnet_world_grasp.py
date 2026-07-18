from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from grasp_generator.datasets.dexgraspnet import (
    DexGraspNetRoots,
    list_grasp_files,
    load_grasp_entries,
    load_obj_mesh,
    mesh_path_for_object,
    parse_grasp_entry,
)
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
)
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder


OBJECT_COLOR = (80, 170, 255)
HAND_COLOR = (255, 145, 70)
AXIS_COLORS = ((255, 60, 60), (70, 220, 90), (70, 120, 255))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export one raw DexGraspNet object and Shadow Hand grasp directly "
            "in the original dataset frame, treated as the world frame."
        )
    )
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object-code", type=str, default=None)
    parser.add_argument("--grasp-index", type=int, default=None)
    parser.add_argument("--num-objects", type=int, default=None)
    parser.add_argument("--grasps-per-object", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--filter-root",
        type=Path,
        default=None,
        help="Output of filter_dexgraspnet_grasps_by_workspace.",
    )
    parser.add_argument(
        "--filter-index",
        type=int,
        default=None,
        help="Row in the kept filter arrays. Defaults to 0 with --filter-root.",
    )
    parser.add_argument("--axis-length-m", type=float, default=0.08)
    parser.add_argument("--axis-points", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    export_dexgraspnet_world_grasp(build_arg_parser().parse_args())


def export_dexgraspnet_world_grasp(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    roots = DexGraspNetRoots(args.dexgraspnet_root.expanduser().resolve())
    selections = _resolve_selections(args, roots)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    hand_builder = ShadowHandMeshBuilder(roots.repo_root)
    object_mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    records = []
    batch_mode = len(selections) > 1 or selections[0][2].get("mode") == "random"
    for sample_index, (object_code, grasp_index, selection) in enumerate(selections):
        sample_dir = (
            output_dir
            / f"sample_{sample_index:06d}_{object_code}_grasp_{grasp_index:06d}"
            if batch_mode
            else output_dir
        )
        sample_dir.mkdir(parents=True, exist_ok=True)
        records.append(
            _export_one(
                roots=roots,
                object_code=object_code,
                grasp_index=grasp_index,
                selection=selection,
                output_dir=sample_dir,
                hand_builder=hand_builder,
                object_mesh_cache=object_mesh_cache,
                axis_length_m=float(args.axis_length_m),
                axis_points=int(args.axis_points),
            )
        )
    manifest = {
        "frame": "raw_dexgraspnet_object_frame_used_as_world",
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "output_dir": output_dir.as_posix(),
        "sample_count": len(records),
        "num_objects": len({record["object_code"] for record in records}),
        "seed": int(args.seed),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    print(f"Wrote {len(records)} raw DexGraspNet world scenes: {output_dir}")
    return manifest


def _export_one(
    *,
    roots: DexGraspNetRoots,
    object_code: str,
    grasp_index: int,
    selection: dict[str, Any],
    output_dir: Path,
    hand_builder: ShadowHandMeshBuilder,
    object_mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    axis_length_m: float,
    axis_points: int,
) -> dict[str, Any]:
    grasp_path = roots.grasp_root / f"{object_code}.npy"
    if not grasp_path.is_file():
        raise FileNotFoundError(f"missing DexGraspNet grasps: {grasp_path}")
    entries = load_grasp_entries(grasp_path)
    if grasp_index < 0 or grasp_index >= len(entries):
        raise IndexError(
            f"grasp index {grasp_index} is outside [0, {len(entries) - 1}] "
            f"for {object_code}"
        )
    target = parse_grasp_entry(object_code, grasp_index, entries[grasp_index])

    object_mesh = object_mesh_cache.get(object_code)
    if object_mesh is None:
        object_mesh = load_obj_mesh(mesh_path_for_object(roots.mesh_root, object_code))
        object_mesh_cache[object_code] = object_mesh
    object_vertices, object_faces = object_mesh
    object_vertices = (
        np.asarray(object_vertices, dtype=np.float32) * np.float32(target.scale)
    )
    hand_pose = np.concatenate(
        [
            target.wrist_translation,
            target.wrist_rot6d,
            target.hand_joint_positions,
        ],
        axis=0,
    ).astype(np.float32)
    hand_mesh = hand_builder.mesh_from_hand_pose(hand_pose)
    hand_vertices = np.asarray(hand_mesh.vertices, dtype=np.float32)
    hand_faces = np.asarray(hand_mesh.faces, dtype=np.int64)

    paths = {
        "object_mesh": output_dir / "object_world.ply",
        "shadow_hand_mesh": output_dir / "shadow_hand_world.ply",
        "combined_mesh": output_dir / "grasp_scene_world.ply",
        "wrist_axes": output_dir / "wrist_axes_world.ply",
    }
    write_colored_mesh_ply(
        paths["object_mesh"],
        object_vertices,
        object_faces,
        _solid_colors(len(object_vertices), OBJECT_COLOR),
    )
    write_colored_mesh_ply(
        paths["shadow_hand_mesh"],
        hand_vertices,
        hand_faces,
        _solid_colors(len(hand_vertices), HAND_COLOR),
    )
    scene_vertices, scene_faces, scene_colors = _combine_meshes(
        object_vertices,
        object_faces,
        OBJECT_COLOR,
        hand_vertices,
        hand_faces,
        HAND_COLOR,
    )
    write_colored_mesh_ply(
        paths["combined_mesh"], scene_vertices, scene_faces, scene_colors
    )
    axis_points, axis_colors = _wrist_axis_points(
        target.wrist_translation,
        target.wrist_rotation_matrix,
        length_m=axis_length_m,
        point_count=axis_points,
    )
    write_colored_point_cloud_ply(paths["wrist_axes"], axis_points, axis_colors)

    approach = _approach_toward_object(
        target.wrist_rotation_matrix[:, 2], target.wrist_translation
    )
    palm = _normalize(-target.wrist_rotation_matrix[:, 1])
    metadata = {
        "frame": "raw_dexgraspnet_object_frame_used_as_world",
        "selection": selection,
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "object_code": object_code,
        "grasp_index": grasp_index,
        "scale": float(target.scale),
        "wrist_translation_world": target.wrist_translation.astype(float).tolist(),
        "wrist_rotation_world": target.wrist_rotation_matrix.astype(float).tolist(),
        "approach_direction_world": approach.astype(float).tolist(),
        "palm_direction_world": palm.astype(float).tolist(),
        "hand_joint_positions": target.hand_joint_positions.astype(float).tolist(),
        "object_vertex_count": int(object_vertices.shape[0]),
        "object_face_count": int(object_faces.shape[0]),
        "hand_vertex_count": int(hand_vertices.shape[0]),
        "hand_face_count": int(hand_faces.shape[0]),
        "files": {name: path.as_posix() for name, path in paths.items()},
        "axis_convention": {
            "x": "red",
            "y": "green; Shadow palm direction is local -Y",
            "z": "blue; unsigned Shadow approach axis",
        },
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _resolve_selections(
    args: argparse.Namespace, roots: DexGraspNetRoots
) -> list[tuple[str, int, dict[str, Any]]]:
    random_mode = args.num_objects is not None or args.grasps_per_object is not None
    if not random_mode and args.filter_root is None:
        if args.object_code is None or args.grasp_index is None:
            raise ValueError(
                "pass --num-objects/--grasps-per-object, both direct selection "
                "arguments, or --filter-root"
            )
        return [(str(args.object_code), int(args.grasp_index), {"mode": "direct"})]
    if random_mode:
        return _random_selections(args, roots)
    if args.object_code is not None or args.grasp_index is not None:
        raise ValueError(
            "--filter-root cannot be combined with --object-code/--grasp-index"
        )
    filter_root = args.filter_root.expanduser().resolve()
    with (filter_root / "object_codes.json").open("r", encoding="utf-8") as handle:
        object_codes = json.load(handle)["object_codes"]
    object_indices = np.load(filter_root / "kept_object_indices.npy", mmap_mode="r")
    grasp_indices = np.load(filter_root / "kept_grasp_indices.npy", mmap_mode="r")
    if object_indices.shape != grasp_indices.shape:
        raise ValueError("filter object/grasp index arrays have different shapes")
    filter_index = 0 if args.filter_index is None else int(args.filter_index)
    if filter_index < 0 or filter_index >= len(object_indices):
        raise IndexError(
            f"filter index {filter_index} is outside [0, {len(object_indices) - 1}]"
        )
    object_index = int(object_indices[filter_index])
    if object_index < 0 or object_index >= len(object_codes):
        raise ValueError(f"invalid object index in filter row {filter_index}")
    return [(
        str(object_codes[object_index]),
        int(grasp_indices[filter_index]),
        {"mode": "workspace_filter", "filter_root": filter_root.as_posix(),
         "filter_index": filter_index},
    )]


def _random_selections(
    args: argparse.Namespace, roots: DexGraspNetRoots
) -> list[tuple[str, int, dict[str, Any]]]:
    num_objects = int(args.num_objects)
    grasps_per_object = int(args.grasps_per_object)
    candidates: dict[str, np.ndarray] = {}
    filter_root = None
    if args.filter_root is not None:
        filter_root = args.filter_root.expanduser().resolve()
        with (filter_root / "object_codes.json").open("r", encoding="utf-8") as handle:
            codes = json.load(handle)["object_codes"]
        object_indices = np.load(filter_root / "kept_object_indices.npy")
        grasp_indices = np.load(filter_root / "kept_grasp_indices.npy")
        if object_indices.shape != grasp_indices.shape:
            raise ValueError("filter object/grasp index arrays have different shapes")
        for object_index in np.unique(object_indices):
            code = str(codes[int(object_index)])
            candidates[code] = grasp_indices[object_indices == object_index].astype(np.int64)
    else:
        for grasp_path in list_grasp_files(roots.grasp_root):
            candidates[grasp_path.stem] = np.arange(
                len(load_grasp_entries(grasp_path)), dtype=np.int64
            )
    eligible = sorted(
        code for code, indices in candidates.items()
        if len(indices) >= grasps_per_object
    )
    if len(eligible) < num_objects:
        raise ValueError(
            f"requested {num_objects} objects with {grasps_per_object} grasps each, "
            f"but only {len(eligible)} objects qualify"
        )
    rng = np.random.default_rng(int(args.seed))
    selected_codes = rng.choice(eligible, size=num_objects, replace=False)
    selections = []
    for code in selected_codes:
        selected_grasps = rng.choice(
            candidates[str(code)], size=grasps_per_object, replace=False
        )
        for grasp_index in selected_grasps:
            selections.append((
                str(code), int(grasp_index),
                {"mode": "random", "seed": int(args.seed),
                 "source": "workspace_filter" if filter_root else "raw",
                 "filter_root": None if filter_root is None else filter_root.as_posix()},
            ))
    return selections


def _combine_meshes(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    color_a: tuple[int, int, int],
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    color_b: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.concatenate([vertices_a, vertices_b], axis=0).astype(np.float32)
    faces = np.concatenate(
        [faces_a, faces_b + int(vertices_a.shape[0])], axis=0
    ).astype(np.int64)
    colors = np.concatenate(
        [
            _solid_colors(len(vertices_a), color_a),
            _solid_colors(len(vertices_b), color_b),
        ],
        axis=0,
    )
    return vertices, faces, colors


def _wrist_axis_points(
    translation: np.ndarray,
    rotation: np.ndarray,
    *,
    length_m: float,
    point_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    steps = np.linspace(0.0, length_m, point_count, dtype=np.float32)
    points = []
    colors = []
    for axis_index, color in enumerate(AXIS_COLORS):
        points.append(
            np.asarray(translation, dtype=np.float32)[None, :]
            + steps[:, None] * np.asarray(rotation, dtype=np.float32)[:, axis_index]
        )
        colors.append(_solid_colors(point_count, color))
    return np.concatenate(points, axis=0), np.concatenate(colors, axis=0)


def _approach_toward_object(axis: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    axis = _normalize(axis)
    return -axis if float(np.dot(axis, -np.asarray(wrist))) < 0.0 else axis


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    return (vector / max(float(np.linalg.norm(vector)), 1e-8)).astype(np.float32)


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], count, axis=0)


def _validate_args(args: argparse.Namespace) -> None:
    if args.grasp_index is not None and args.grasp_index < 0:
        raise ValueError("--grasp-index must be non-negative")
    if args.filter_index is not None and args.filter_index < 0:
        raise ValueError("--filter-index must be non-negative")
    random_values = (args.num_objects, args.grasps_per_object)
    if any(value is not None for value in random_values):
        if not all(value is not None and value > 0 for value in random_values):
            raise ValueError(
                "--num-objects and --grasps-per-object must both be positive"
            )
        if args.object_code is not None or args.grasp_index is not None:
            raise ValueError("random sampling cannot be combined with direct selection")
        if args.filter_index is not None:
            raise ValueError("random sampling cannot be combined with --filter-index")
    if args.axis_length_m <= 0.0:
        raise ValueError("--axis-length-m must be positive")
    if args.axis_points < 2:
        raise ValueError("--axis-points must be at least 2")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
