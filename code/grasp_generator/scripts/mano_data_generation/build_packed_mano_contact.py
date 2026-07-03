from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from grasp_generator.datasets.packed_mano_dataset import FLOAT_KEYS, INT_KEYS, SPLIT_NAMES
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


CONTACT_FORMAT = "grasp_generator_paired_mano_contact_packed_v1"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extend a packed MANO v3 dataset with soft partial-point contact targets "
            "computed from GT MANO mesh surface samples."
        )
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--sigma-m", type=float, default=0.01)
    parser.add_argument("--d-max-m", type=float, default=0.03)
    parser.add_argument("--binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--val-object-ratio", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument(
        "--copy-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="How to reuse original packed arrays and metadata.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    build_contact_dataset(build_arg_parser().parse_args())


def build_contact_dataset(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    packed_root = args.packed_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    output_arrays = output_root / "arrays"
    output_arrays.mkdir(parents=True)

    metadata = _read_json(packed_root / "dataset.json")
    if str(metadata.get("dataset_format")) != "grasp_generator_paired_mano_packed_v3":
        raise ValueError(f"expected packed v3 input, got {metadata.get('dataset_format')!r}")
    num_samples = int(metadata["num_samples"])
    if args.max_samples is not None:
        num_samples = min(num_samples, int(args.max_samples))

    _reuse_base_files(
        input_root=packed_root,
        output_root=output_root,
        copy_mode=str(args.copy_mode),
    )
    partial_points = np.load(packed_root / "arrays" / "partial_points.npy", mmap_mode="r")
    if partial_points.shape[0] < num_samples:
        raise ValueError("partial_points has fewer rows than dataset metadata")
    point_count = int(partial_points.shape[1])

    contact_target = open_memmap(
        output_arrays / "contact_target.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, point_count),
    )
    contact_distance = open_memmap(
        output_arrays / "contact_distance_m.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, point_count),
    )
    contact_binary = open_memmap(
        output_arrays / "contact_binary.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, point_count),
    )
    split_id_array = open_memmap(
        output_arrays / "split_id.npy",
        mode="w+",
        dtype=np.int64,
        shape=(num_samples,),
    )

    normalizer = _normalizer_from_metadata(metadata)
    rows = _read_jsonl(packed_root / "metadata.jsonl", max_rows=num_samples)
    if len(rows) < num_samples:
        raise ValueError(f"metadata rows {len(rows)} < num_samples {num_samples}")
    split_by_object = _make_object_splits(
        rows,
        val_object_ratio=float(args.val_object_ratio),
        seed=int(args.split_seed),
    )
    split_ids = np.asarray(
        [SPLIT_NAMES.index(split_by_object[str(row["object_code"])]) for row in rows],
        dtype=np.int64,
    )
    split_id_array[:] = split_ids
    split_id_array.flush()
    _write_metadata_rows(output_root / "metadata.jsonl", rows, split_by_object=split_by_object)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
        )
    )
    surface_sampler = ManoSurfaceSampler(
        faces=mano_model.faces,
        sample_count=int(args.surface_sample_count),
    )

    iterator = range(num_samples)
    progress = tqdm(
        iterator,
        desc="contact targets",
        unit="sample",
        disable=bool(args.no_progress),
    )
    for index in progress:
        row = rows[index]
        partial_raw = normalizer.denormalize_points(partial_points[index])
        mano_vertices_object, object_t_gripper = _load_gt_mano_vertices(
            row,
            mano_model=mano_model,
        )
        gripper_t_object = _invert_transform(object_t_gripper)
        mano_vertices_gripper = _transform_points(gripper_t_object, mano_vertices_object)
        surface_points = surface_sampler.sample(mano_vertices_gripper)
        nearest = _nearest_distances(
            partial_raw,
            surface_points,
            point_chunk_size=int(args.chunk_size),
        )
        target = np.exp(-np.square(nearest) / float(args.sigma_m * args.sigma_m))
        target = np.where(nearest <= float(args.d_max_m), target, 0.0)
        contact_distance[index] = nearest.astype(np.float32, copy=False)
        contact_target[index] = target.astype(np.float32, copy=False)
        contact_binary[index] = (nearest <= float(args.binary_threshold_m)).astype(np.float32)

    contact_target.flush()
    contact_distance.flush()
    contact_binary.flush()

    split_counts = {
        split_name: int(np.count_nonzero(split_ids == split_index))
        for split_index, split_name in enumerate(SPLIT_NAMES)
    }
    object_split_counts = {
        split_name: sum(1 for value in split_by_object.values() if value == split_name)
        for split_name in SPLIT_NAMES
    }
    output_metadata = {
        **metadata,
        "dataset_format": CONTACT_FORMAT,
        "source_dataset_format": metadata.get("dataset_format"),
        "source_packed_root": packed_root.as_posix(),
        "num_samples": int(num_samples),
        "contact_schema": {
            "target": "partial_point_to_gt_mano_full_mesh_surface_soft_heatmap",
            "frame": "gripper_raw_meters",
            "surface": "full_mano_mesh",
            "surface_sample_count": int(args.surface_sample_count),
            "target_formula": "exp(-(distance_m**2 / sigma_m**2)); zeroed when distance_m > d_max_m",
            "sigma_m": float(args.sigma_m),
            "d_max_m": float(args.d_max_m),
            "binary_threshold_m": float(args.binary_threshold_m),
            "arrays": [
                "contact_target",
                "contact_distance_m",
                "contact_binary",
            ],
        },
        "split_schema": {
            "strategy": "object_code_holdout",
            "split_names": list(SPLIT_NAMES),
            "split_id_array": "split_id",
            "val_object_ratio": float(args.val_object_ratio),
            "split_seed": int(args.split_seed),
            "sample_counts": split_counts,
            "object_counts": object_split_counts,
            "split_by_object": split_by_object,
        },
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": str(args.mano_side),
    }
    _write_json(output_root / "dataset.json", output_metadata)
    return output_metadata


class ManoSurfaceSampler:
    def __init__(self, *, faces: np.ndarray, sample_count: int) -> None:
        if sample_count <= 0:
            raise ValueError("surface sample count must be positive")
        faces = np.asarray(faces, dtype=np.int64)
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (F, 3), got {faces.shape}")
        self.faces = faces
        self.sample_count = int(sample_count)
        self._face_indices: np.ndarray | None = None
        self._barycentric: np.ndarray | None = None

    def sample(self, vertices: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (V, 3), got {vertices.shape}")
        face_vertices = vertices[self.faces]
        areas = _triangle_areas(face_vertices)
        face_indices, barycentric = self._pattern(areas)
        triangles = face_vertices[face_indices]
        samples = np.sum(triangles * barycentric[:, None, :].transpose(0, 2, 1), axis=1)
        return samples.astype(np.float32, copy=False)

    def _pattern(self, areas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        areas = np.asarray(areas, dtype=np.float64)
        if not np.all(np.isfinite(areas)) or float(np.sum(areas)) <= 0.0:
            raise ValueError("MANO mesh has invalid triangle areas")
        counts = _deterministic_face_counts(areas, self.sample_count)
        face_indices = np.repeat(np.arange(areas.shape[0], dtype=np.int64), counts)
        sequence = np.arange(face_indices.shape[0], dtype=np.float64)
        u = _fractional(sequence * 0.7548776662466927 + 0.5)
        v = _fractional(sequence * 0.5698402909980532 + 0.25)
        sqrt_u = np.sqrt(u)
        barycentric = np.stack(
            [1.0 - sqrt_u, sqrt_u * (1.0 - v), sqrt_u * v],
            axis=1,
        ).astype(np.float32)
        return face_indices, barycentric


def _deterministic_face_counts(areas: np.ndarray, sample_count: int) -> np.ndarray:
    expected = areas / np.sum(areas) * float(sample_count)
    counts = np.floor(expected).astype(np.int64)
    remainder = int(sample_count - int(np.sum(counts)))
    if remainder > 0:
        order = np.argsort(-(expected - counts))
        counts[order[:remainder]] += 1
    return counts


def _fractional(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


def _triangle_areas(face_vertices: np.ndarray) -> np.ndarray:
    edge_a = face_vertices[:, 1] - face_vertices[:, 0]
    edge_b = face_vertices[:, 2] - face_vertices[:, 0]
    return 0.5 * np.linalg.norm(np.cross(edge_a, edge_b), axis=1)


def _load_gt_mano_vertices(
    row: dict[str, Any],
    *,
    mano_model: ManoModel,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(str(row["source_sample_path"]), allow_pickle=False) as source_sample:
        object_t_gripper = np.asarray(source_sample["object_T_gripper"], dtype=np.float32)
    with np.load(str(row["mano_sample_path"]), allow_pickle=True) as mano_sample:
        global_orient = np.asarray(mano_sample["mano_global_orient"], dtype=np.float32).reshape(3)
        transl = np.asarray(mano_sample["mano_root_translation"], dtype=np.float32).reshape(3)
        pose = np.asarray(mano_sample["mano_pose"], dtype=np.float32).reshape(48)
        betas = np.asarray(mano_sample["mano_betas"], dtype=np.float32).reshape(10)
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=pose[3:],
        betas=betas,
        transl=transl,
    )
    return output["vertices"][0].astype(np.float32), object_t_gripper


def _nearest_distances(
    points: np.ndarray,
    targets: np.ndarray,
    *,
    point_chunk_size: int,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError(f"targets must have shape (M, 3), got {targets.shape}")
    nearest_sq = np.full((points.shape[0],), np.inf, dtype=np.float32)
    for start in range(0, points.shape[0], point_chunk_size):
        stop = min(start + point_chunk_size, points.shape[0])
        diff = points[start:stop, None, :] - targets[None, :, :]
        nearest_sq[start:stop] = np.min(np.sum(diff * diff, axis=2), axis=1)
    return np.sqrt(nearest_sq).astype(np.float32)


def _normalizer_from_metadata(metadata: dict[str, Any]) -> Any:
    from grasp_generator.datasets.paired_mano_dataset import GraspDataNormalizer

    return GraspDataNormalizer(
        **{key: float(value) for key, value in dict(metadata["normalization"]).items()}
    )


def _reuse_base_files(*, input_root: Path, output_root: Path, copy_mode: str) -> None:
    arrays_in = input_root / "arrays"
    arrays_out = output_root / "arrays"
    for key in FLOAT_KEYS + INT_KEYS:
        _reuse_file(arrays_in / f"{key}.npy", arrays_out / f"{key}.npy", copy_mode=copy_mode)


def _reuse_file(source: Path, target: Path, *, copy_mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "hardlink":
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def _make_object_splits(
    rows: list[dict[str, Any]],
    *,
    val_object_ratio: float,
    seed: int,
) -> dict[str, str]:
    if not 0.0 < val_object_ratio < 1.0:
        raise ValueError("--val-object-ratio must be in (0, 1)")
    object_codes = sorted({str(row["object_code"]) for row in rows})
    if len(object_codes) < 2:
        raise ValueError("object-level split requires at least two object_code values")
    rng = np.random.default_rng(seed)
    shuffled = list(object_codes)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_object_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_objects = set(shuffled[:val_count])
    return {
        object_code: ("val" if object_code in val_objects else "train")
        for object_code in object_codes
    }


def _write_metadata_rows(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    split_by_object: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            output = dict(row)
            output["split"] = split_by_object[str(row["object_code"])]
            handle.write(json.dumps(output, sort_keys=True) + "\n")


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _validate_args(args: argparse.Namespace) -> None:
    if args.surface_sample_count <= 0:
        raise ValueError("--surface-sample-count must be positive")
    if args.sigma_m <= 0.0:
        raise ValueError("--sigma-m must be positive")
    if args.d_max_m <= 0.0:
        raise ValueError("--d-max-m must be positive")
    if args.binary_threshold_m <= 0.0:
        raise ValueError("--binary-threshold-m must be positive")
    if not 0.0 < args.val_object_ratio < 1.0:
        raise ValueError("--val-object-ratio must be in (0, 1)")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _read_jsonl(path: Path, *, max_rows: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
