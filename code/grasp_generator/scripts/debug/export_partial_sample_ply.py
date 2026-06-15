from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.datasets.view_sampling import invert_transform, transform_points


POINT_COLOR = (180, 180, 180)
HAND_COLOR = (230, 210, 120)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch export partial-v1 samples with lightweight frame-axis debug PLYs."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--axis-length-m", type=float, default=0.05)
    parser.add_argument("--points-per-axis", type=int, default=32)
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    export_dataset(args)


def export_dataset(args: argparse.Namespace) -> dict[str, object]:
    _validate_args(args)
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    metadata = _read_json(dataset_root / "dataset.json")
    dataset_format = str(metadata["dataset_format"])
    if dataset_format != "grasp_generator_dexgraspnet_partial_v1":
        raise ValueError(f"expected partial-v1 dataset, got {dataset_format}")
    rows = _read_jsonl(dataset_root / "manifest.jsonl")
    selected = _select_rows(rows, start_index=args.start_index, max_samples=args.max_samples)
    hand_builder = ShadowHandMeshBuilder(args.dexgraspnet_root.resolve())
    records = []
    iterator = tqdm(selected, desc="debug samples", unit="sample", disable=args.no_progress)
    for sample_index, row in iterator:
        sample_output_dir = output_dir / _sample_dir_name(sample_index, row)
        sample_output_dir.mkdir(parents=True)
        records.append(
            _export_one_sample(
                dataset_root=dataset_root,
                output_dir=sample_output_dir,
                sample_index=sample_index,
                row=row,
                axis_length_m=args.axis_length_m,
                points_per_axis=args.points_per_axis,
                hand_builder=hand_builder,
            )
        )

    summary = {
        "dataset_root": dataset_root.as_posix(),
        "output_dir": output_dir.as_posix(),
        "dataset_format": dataset_format,
        "start_index": int(args.start_index),
        "max_samples": args.max_samples,
        "num_exported": len(records),
        "axis_length_m": float(args.axis_length_m),
        "points_per_axis": int(args.points_per_axis),
        "dexgraspnet_root": args.dexgraspnet_root.resolve().as_posix(),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", summary)
    return summary


def _export_one_sample(
    *,
    dataset_root: Path,
    output_dir: Path,
    sample_index: int,
    row: dict[str, object],
    axis_length_m: float,
    points_per_axis: int,
    hand_builder: ShadowHandMeshBuilder,
) -> dict[str, object]:
    sample_path = dataset_root / str(row["sample_path"])

    with np.load(sample_path, allow_pickle=False) as sample:
        partial_object = np.asarray(sample["partial_points_object"], dtype=np.float32)
        partial_gripper = np.asarray(sample["partial_points_gripper"], dtype=np.float32)
        object_T_gripper = np.asarray(sample["object_T_gripper"], dtype=np.float32)
        object_T_wrist = np.asarray(sample["object_T_wrist"], dtype=np.float32)
        gripper_T_wrist = np.asarray(sample["gripper_T_wrist"], dtype=np.float32)
        hand_pose = np.asarray(sample["hand_pose"], dtype=np.float32)

    hand_mesh_object = hand_builder.mesh_from_hand_pose(hand_pose)
    gripper_T_object = invert_transform(object_T_gripper)
    hand_vertices_gripper = transform_points(gripper_T_object, hand_mesh_object.vertices)

    object_debug_points, object_debug_colors = _compose_object_view(
        partial_object=partial_object,
        object_T_gripper=object_T_gripper,
        object_T_wrist=object_T_wrist,
        axis_length_m=axis_length_m,
        points_per_axis=points_per_axis,
    )
    gripper_debug_points, gripper_debug_colors = _compose_gripper_view(
        partial_gripper=partial_gripper,
        object_T_gripper=object_T_gripper,
        gripper_T_wrist=gripper_T_wrist,
        axis_length_m=axis_length_m,
        points_per_axis=points_per_axis,
    )

    object_view_path = output_dir / "object_view_partial_axes_hand.ply"
    gripper_view_path = output_dir / "gripper_view_partial_axes_hand.ply"
    object_vertices, object_faces, object_colors = _merge_debug_mesh(
        debug_points=object_debug_points,
        debug_colors=object_debug_colors,
        hand_vertices=hand_mesh_object.vertices,
        hand_faces=hand_mesh_object.faces,
    )
    gripper_vertices, gripper_faces, gripper_colors = _merge_debug_mesh(
        debug_points=gripper_debug_points,
        debug_colors=gripper_debug_colors,
        hand_vertices=hand_vertices_gripper,
        hand_faces=hand_mesh_object.faces,
    )
    write_colored_mesh_ply(object_view_path, object_vertices, object_faces, object_colors)
    write_colored_mesh_ply(gripper_view_path, gripper_vertices, gripper_faces, gripper_colors)

    export_metadata = {
        "dataset_root": dataset_root.as_posix(),
        "sample_index": int(sample_index),
        "sample_path": sample_path.as_posix(),
        "object_code": row["object_code"],
        "grasp_index": int(row["grasp_index"]),
        "object_view_ply": object_view_path.as_posix(),
        "gripper_view_ply": gripper_view_path.as_posix(),
        "axis_length_m": float(axis_length_m),
        "points_per_axis": int(points_per_axis),
        "hand_vertex_count": int(hand_mesh_object.vertices.shape[0]),
        "hand_face_count": int(hand_mesh_object.faces.shape[0]),
    }
    _write_json(output_dir / "metadata.json", export_metadata)
    return export_metadata


def _select_rows(
    rows: list[dict[str, object]],
    *,
    start_index: int,
    max_samples: int | None,
) -> list[tuple[int, dict[str, object]]]:
    if start_index >= len(rows):
        raise IndexError(f"--start-index {start_index} out of range for {len(rows)} samples")
    end_index = len(rows) if max_samples is None else min(len(rows), start_index + max_samples)
    return [(index, rows[index]) for index in range(start_index, end_index)]


def _sample_dir_name(sample_index: int, row: dict[str, object]) -> str:
    object_code = str(row["object_code"])
    grasp_index = int(row["grasp_index"])
    return f"sample_{sample_index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _compose_object_view(
    *,
    partial_object: np.ndarray,
    object_T_gripper: np.ndarray,
    object_T_wrist: np.ndarray,
    axis_length_m: float,
    points_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    object_axes = _frame_axis_points(np.eye(4, dtype=np.float32), axis_length_m, points_per_axis)
    gripper_axes = _frame_axis_points(object_T_gripper, axis_length_m, points_per_axis)
    wrist_axes = _frame_axis_points(object_T_wrist, axis_length_m, points_per_axis)
    return _stack_debug_points(
        point_sets=(partial_object, object_axes.points, gripper_axes.points, wrist_axes.points),
        color_sets=(
            _solid_colors(len(partial_object), POINT_COLOR),
            object_axes.colors,
            gripper_axes.colors,
            wrist_axes.colors,
        ),
    )


def _compose_gripper_view(
    *,
    partial_gripper: np.ndarray,
    object_T_gripper: np.ndarray,
    gripper_T_wrist: np.ndarray,
    axis_length_m: float,
    points_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    gripper_T_object = invert_transform(object_T_gripper)
    object_axes_object = _frame_axis_points(np.eye(4, dtype=np.float32), axis_length_m, points_per_axis)
    object_axes_gripper = transform_points(gripper_T_object, object_axes_object.points)
    gripper_axes = _frame_axis_points(np.eye(4, dtype=np.float32), axis_length_m, points_per_axis)
    wrist_axes = _frame_axis_points(gripper_T_wrist, axis_length_m, points_per_axis)
    return _stack_debug_points(
        point_sets=(partial_gripper, object_axes_gripper, gripper_axes.points, wrist_axes.points),
        color_sets=(
            _solid_colors(len(partial_gripper), POINT_COLOR),
            object_axes_object.colors,
            gripper_axes.colors,
            wrist_axes.colors,
        ),
    )


class _AxisPoints:
    def __init__(self, points: np.ndarray, colors: np.ndarray) -> None:
        self.points = points
        self.colors = colors


def _frame_axis_points(
    transform: np.ndarray,
    axis_length_m: float,
    points_per_axis: int,
) -> _AxisPoints:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    t = np.linspace(0.0, axis_length_m, points_per_axis, dtype=np.float32)
    local_axes = []
    color_blocks = []
    for axis_index, color in enumerate(((255, 0, 0), (0, 200, 0), (0, 80, 255))):
        points = np.zeros((points_per_axis, 3), dtype=np.float32)
        points[:, axis_index] = t
        local_axes.append(points)
        color_blocks.append(_solid_colors(points_per_axis, color))
    local_points = np.concatenate(local_axes, axis=0)
    colors = np.concatenate(color_blocks, axis=0)
    return _AxisPoints(transform_points(transform, local_points), colors)


def _stack_debug_points(
    *,
    point_sets: tuple[np.ndarray, ...],
    color_sets: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    points = np.concatenate([np.asarray(value, dtype=np.float32) for value in point_sets], axis=0)
    colors = np.concatenate([np.asarray(value, dtype=np.uint8) for value in color_sets], axis=0)
    return points, colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _merge_debug_mesh(
    *,
    debug_points: np.ndarray,
    debug_colors: np.ndarray,
    hand_vertices: np.ndarray,
    hand_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    debug_points = np.asarray(debug_points, dtype=np.float32)
    debug_colors = np.asarray(debug_colors, dtype=np.uint8)
    hand_vertices = np.asarray(hand_vertices, dtype=np.float32)
    hand_faces = np.asarray(hand_faces, dtype=np.int64)
    vertices = np.concatenate([debug_points, hand_vertices], axis=0)
    colors = np.concatenate(
        [
            debug_colors,
            _solid_colors(hand_vertices.shape[0], HAND_COLOR),
        ],
        axis=0,
    )
    faces = hand_faces + debug_points.shape[0]
    return vertices, faces, colors


def _validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"--dataset-root does not exist: {args.dataset_root}")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.axis_length_m <= 0.0:
        raise ValueError("--axis-length-m must be positive")
    if args.points_per_axis <= 1:
        raise ValueError("--points-per-axis must be greater than 1")
    if not args.dexgraspnet_root.is_dir():
        raise FileNotFoundError(f"--dexgraspnet-root does not exist: {args.dexgraspnet_root}")


def _read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
