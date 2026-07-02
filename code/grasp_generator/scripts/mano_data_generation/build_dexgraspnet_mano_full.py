from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import (
    DexGraspNetRoots,
    load_obj_mesh,
    mesh_path_for_object,
    sample_surface_points,
    stable_seed,
    write_json,
)
from grasp_generator.datasets.ply import write_point_cloud_ply


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build full-surface DexGraspNet object point clouds aligned with a MANO dataset."
    )
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument(
        "--mano-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Write uncompressed .npz files. Faster, but uses more disk.",
    )
    parser.add_argument("--export-ply", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_dataset(args)


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    roots = DexGraspNetRoots(repo_root=args.dexgraspnet_root.resolve())
    _validate_args(args, roots)
    mano_root = args.mano_root.resolve()
    if not mano_root.is_dir():
        raise FileNotFoundError(f"MANO root does not exist: {mano_root}")
    mano_manifest_path = mano_root / "manifest.jsonl"
    if not mano_manifest_path.is_file():
        raise FileNotFoundError(f"MANO manifest does not exist: {mano_manifest_path}")

    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    (output_root / "samples").mkdir(parents=True)

    manifest_path = output_root / "manifest.jsonl"
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cloud_cache: dict[tuple[str, float], np.ndarray] = {}
    objects_written: set[str] = set()
    num_samples = 0

    save_npz = np.savez_compressed if not bool(args.no_compress) else np.savez
    rows = _read_jsonl(mano_manifest_path)
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("--max-samples must be positive")
        rows = rows[: args.max_samples]

    with manifest_path.open("w", encoding="utf-8") as manifest:
        iterator = tqdm(rows, desc="samples", unit="sample", disable=args.no_progress)
        for row in iterator:
            object_code = str(row["source_object_code"])
            grasp_index = int(row["source_grasp_index"])
            mano_sample_relpath = Path(str(row["sample_path"]))
            mano_sample_path = mano_root / mano_sample_relpath
            if not mano_sample_path.is_file():
                raise FileNotFoundError(f"missing MANO sample: {mano_sample_path}")

            mesh_path = mesh_path_for_object(roots.mesh_root, object_code)
            vertices, faces = _load_mesh_cached(mesh_cache, object_code, mesh_path)
            scale = _resolve_scale(row, mano_sample_path)
            points = _sample_full_points_cached(
                cloud_cache,
                object_code=object_code,
                scale=scale,
                vertices=vertices,
                faces=faces,
                num_points=int(args.num_points),
                seed=int(args.seed),
            )

            relative_path = Path("samples") / object_code / f"grasp_{grasp_index:06d}.npz"
            sample_path = output_root / relative_path
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            save_npz(
                sample_path,
                object_points=points,
                scale=np.asarray(scale, dtype=np.float32),
                grasp_index=np.asarray(grasp_index, dtype=np.int64),
            )

            ply_relative_path = None
            if args.export_ply:
                ply_relative_path = Path("ply") / object_code / f"grasp_{grasp_index:06d}_object_points.ply"
                write_point_cloud_ply(output_root / ply_relative_path, points, rgb=(80, 170, 255))

            manifest.write(
                json.dumps(
                    {
                        "sample_path": relative_path.as_posix(),
                        "object_code": object_code,
                        "grasp_index": grasp_index,
                        "scale": float(scale),
                        "mesh_path": mesh_path.relative_to(roots.repo_root).as_posix(),
                        "source_mano_sample_path": mano_sample_path.relative_to(mano_root).as_posix(),
                        "source_mano_manifest_path": "manifest.jsonl",
                        "ply_path": ply_relative_path.as_posix() if ply_relative_path is not None else None,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            objects_written.add(object_code)
            num_samples += 1

    metadata = {
        "dataset_format": "grasp_generator_dexgraspnet_v0",
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "mano_root": mano_root.as_posix(),
        "num_objects": len(objects_written),
        "num_samples": num_samples,
        "num_points": int(args.num_points),
        "export_ply": bool(args.export_ply),
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


def _validate_args(args: argparse.Namespace, roots: DexGraspNetRoots) -> None:
    if not roots.repo_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet root does not exist: {roots.repo_root}")
    if not roots.mesh_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet mesh root does not exist: {roots.mesh_root}")
    if args.num_points <= 0:
        raise ValueError("--num-points must be positive")


def _load_mesh_cached(
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    object_code: str,
    mesh_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    cached = mesh_cache.get(object_code)
    if cached is not None:
        return cached
    vertices, faces = load_obj_mesh(mesh_path)
    mesh_cache[object_code] = (vertices, faces)
    return vertices, faces


def _sample_full_points_cached(
    cloud_cache: dict[tuple[str, float], np.ndarray],
    *,
    object_code: str,
    scale: float,
    vertices: np.ndarray,
    faces: np.ndarray,
    num_points: int,
    seed: int,
) -> np.ndarray:
    cache_key = (object_code, float(np.float32(scale)))
    cached = cloud_cache.get(cache_key)
    if cached is not None:
        return cached
    points = sample_surface_points(
        vertices,
        faces,
        scale=scale,
        num_points=num_points,
        seed=stable_seed(seed, object_code, f"{np.float32(scale):.8g}"),
    )
    cloud_cache[cache_key] = points
    return points


def _resolve_scale(row: dict[str, object], mano_sample_path: Path) -> float:
    if "scale" in row:
        scale = float(row["scale"])
        if np.isfinite(scale) and scale > 0.0:
            return scale
    with np.load(mano_sample_path, allow_pickle=False) as sample:
        if "scale" in sample:
            scale = float(np.asarray(sample["scale"], dtype=np.float32).reshape(()))
            if np.isfinite(scale) and scale > 0.0:
                return scale
    if "source_sample_path" in row:
        source_sample_path = Path(str(row["source_sample_path"]))
        if not source_sample_path.is_file():
            raise FileNotFoundError(f"source sample path does not exist: {source_sample_path}")
        with np.load(source_sample_path, allow_pickle=False) as source_sample:
            if "scale" in source_sample:
                scale = float(np.asarray(source_sample["scale"], dtype=np.float32).reshape(()))
                if np.isfinite(scale) and scale > 0.0:
                    return scale
    raise KeyError(f"missing positive scale in MANO manifest, MANO sample, and source sample: {mano_sample_path}")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
