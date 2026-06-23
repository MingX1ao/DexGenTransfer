from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.datasets.view_sampling import invert_transform, transform_points
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


POINT_COLOR = (180, 180, 180)
MANO_COLOR = (120, 180, 255)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch export retargeted MANO samples with partial point clouds."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-dataset-root",
        type=Path,
        default=None,
        help="Fallback DexGraspNet partial-view root when source_sample_path is stale.",
    )
    parser.add_argument(
        "--mano-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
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

    metadata_path = dataset_root / "dataset.json"
    manifest_path = dataset_root / "manifest.jsonl"
    metadata = _read_json(metadata_path) if metadata_path.is_file() else {}
    dataset_format = str(metadata.get("dataset_format", "grasp_generator_shadow_to_mano_v1"))
    if dataset_format != "grasp_generator_shadow_to_mano_v1":
        raise ValueError(f"expected shadow-to-mano-v1 dataset, got {dataset_format}")
    mano_side = args.mano_side or str(metadata.get("mano_side", "right"))
    if manifest_path.is_file():
        rows = _read_jsonl(manifest_path)
    else:
        rows = _discover_rows(dataset_root)
    selected = _select_rows(rows, start_index=args.start_index, max_samples=args.max_samples)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_root.resolve(),
            mano_side=mano_side,
        )
    )

    records = []
    iterator = tqdm(selected, desc="mano debug samples", unit="sample", disable=args.no_progress)
    for sample_index, row in iterator:
        sample_output_dir = output_dir / _sample_dir_name(sample_index, row)
        sample_output_dir.mkdir(parents=True)
        records.append(
            _export_one_sample(
                dataset_root=dataset_root,
                source_dataset_root=(
                    args.source_dataset_root.resolve()
                    if args.source_dataset_root is not None
                    else None
                ),
                output_dir=sample_output_dir,
                sample_index=sample_index,
                row=row,
                mano_model=mano_model,
            )
        )

    summary = {
        "dataset_root": dataset_root.as_posix(),
        "output_dir": output_dir.as_posix(),
        "dataset_format": dataset_format,
        "source_dataset_root": (
            args.source_dataset_root.resolve().as_posix()
            if args.source_dataset_root is not None
            else None
        ),
        "mano_root": args.mano_root.resolve().as_posix(),
        "mano_side": mano_side,
        "start_index": int(args.start_index),
        "max_samples": args.max_samples,
        "num_exported": len(records),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", summary)
    return summary


def _export_one_sample(
    *,
    dataset_root: Path,
    source_dataset_root: Path | None,
    output_dir: Path,
    sample_index: int,
    row: dict[str, object],
    mano_model: ManoModel,
) -> dict[str, object]:
    mano_sample_path = dataset_root / str(row["sample_path"])
    source_sample_path = _resolve_source_sample_path(row, source_dataset_root)

    with np.load(mano_sample_path, allow_pickle=True) as mano_sample:
        mano_global_orient = np.asarray(mano_sample["mano_global_orient"], dtype=np.float32)
        mano_hand_pose = np.asarray(mano_sample["mano_hand_pose"], dtype=np.float32)
        mano_betas = np.asarray(mano_sample["mano_betas"], dtype=np.float32)
        mano_root_translation = np.asarray(
            mano_sample["mano_root_translation"],
            dtype=np.float32,
        )

    with np.load(source_sample_path, allow_pickle=False) as source_sample:
        partial_object = np.asarray(source_sample["partial_points_object"], dtype=np.float32)
        partial_gripper = np.asarray(source_sample["partial_points_gripper"], dtype=np.float32)
        object_T_gripper = np.asarray(source_sample["object_T_gripper"], dtype=np.float32)

    mano_vertices_object = _mano_vertices(
        mano_model=mano_model,
        global_orient=mano_global_orient,
        hand_pose=mano_hand_pose,
        betas=mano_betas,
        transl=mano_root_translation,
    )
    gripper_T_object = invert_transform(object_T_gripper)
    mano_vertices_gripper = transform_points(gripper_T_object, mano_vertices_object)

    object_view_path = output_dir / "object_view_partial_mano.ply"
    gripper_view_path = output_dir / "gripper_view_partial_mano.ply"
    object_vertices, object_faces, object_colors = _merge_debug_mesh(
        debug_points=partial_object,
        debug_colors=_solid_colors(len(partial_object), POINT_COLOR),
        mano_vertices=mano_vertices_object,
        mano_faces=mano_model.faces,
    )
    gripper_vertices, gripper_faces, gripper_colors = _merge_debug_mesh(
        debug_points=partial_gripper,
        debug_colors=_solid_colors(len(partial_gripper), POINT_COLOR),
        mano_vertices=mano_vertices_gripper,
        mano_faces=mano_model.faces,
    )
    write_colored_mesh_ply(object_view_path, object_vertices, object_faces, object_colors)
    write_colored_mesh_ply(gripper_view_path, gripper_vertices, gripper_faces, gripper_colors)

    export_metadata = {
        "dataset_root": dataset_root.as_posix(),
        "sample_index": int(sample_index),
        "mano_sample_path": mano_sample_path.as_posix(),
        "source_sample_path": source_sample_path.as_posix(),
        "object_code": row["source_object_code"],
        "grasp_index": int(row["source_grasp_index"]),
        "object_view_ply": object_view_path.as_posix(),
        "gripper_view_ply": gripper_view_path.as_posix(),
        "mano_vertex_count": int(mano_vertices_object.shape[0]),
        "mano_face_count": int(mano_model.faces.shape[0]),
        "fit_error": row.get("fit_error"),
        "force_closure_error": row.get("force_closure_error"),
    }
    _write_json(output_dir / "metadata.json", export_metadata)
    return export_metadata


def _resolve_source_sample_path(
    row: dict[str, object],
    source_dataset_root: Path | None,
) -> Path:
    source_path = Path(str(row["source_sample_path"]))
    if source_path.is_file():
        return source_path
    if source_dataset_root is None:
        raise FileNotFoundError(
            f"source sample path does not exist and --source-dataset-root was not provided: {source_path}"
        )
    object_code = str(row["source_object_code"])
    grasp_index = int(row["source_grasp_index"])
    fallback = source_dataset_root / "samples" / object_code / f"grasp_{grasp_index:06d}.npz"
    if not fallback.is_file():
        raise FileNotFoundError(f"source sample fallback does not exist: {fallback}")
    return fallback


def _mano_vertices(
    *,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
) -> np.ndarray:
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    return output["vertices"][0].astype(np.float32)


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
    object_code = str(row["source_object_code"])
    grasp_index = int(row["source_grasp_index"])
    return f"sample_{sample_index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _merge_debug_mesh(
    *,
    debug_points: np.ndarray,
    debug_colors: np.ndarray,
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    debug_points = np.asarray(debug_points, dtype=np.float32)
    debug_colors = np.asarray(debug_colors, dtype=np.uint8)
    mano_vertices = np.asarray(mano_vertices, dtype=np.float32)
    mano_faces = np.asarray(mano_faces, dtype=np.int64)
    vertices = np.concatenate([debug_points, mano_vertices], axis=0)
    colors = np.concatenate(
        [
            debug_colors,
            _solid_colors(mano_vertices.shape[0], MANO_COLOR),
        ],
        axis=0,
    )
    faces = mano_faces + debug_points.shape[0]
    return vertices, faces, colors


def _validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"--dataset-root does not exist: {args.dataset_root}")
    if args.source_dataset_root is not None and not args.source_dataset_root.is_dir():
        raise FileNotFoundError(f"--source-dataset-root does not exist: {args.source_dataset_root}")
    if not args.mano_root.is_dir():
        raise FileNotFoundError(f"--mano-root does not exist: {args.mano_root}")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")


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


def _discover_rows(dataset_root: Path) -> list[dict[str, object]]:
    sample_root = dataset_root / "samples"
    search_root = sample_root if sample_root.is_dir() else dataset_root
    sample_paths = sorted(search_root.rglob("*.npz"))
    if not sample_paths:
        raise FileNotFoundError(f"no .npz samples found under: {search_root}")
    rows: list[dict[str, object]] = []
    for sample_path in sample_paths:
        with np.load(sample_path, allow_pickle=False) as sample:
            if "source_sample_path" not in sample.files:
                raise ValueError(f"sample missing source_sample_path: {sample_path}")
            if "source_object_code" not in sample.files:
                raise ValueError(f"sample missing source_object_code: {sample_path}")
            if "source_grasp_index" not in sample.files:
                raise ValueError(f"sample missing source_grasp_index: {sample_path}")
            rows.append(
                {
                    "sample_path": sample_path.relative_to(dataset_root).as_posix(),
                    "source_sample_path": str(sample["source_sample_path"]),
                    "source_object_code": str(sample["source_object_code"]),
                    "source_grasp_index": int(sample["source_grasp_index"]),
                }
            )
    return rows


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
