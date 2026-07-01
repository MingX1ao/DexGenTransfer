from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from grasp_generator.datasets import DexGraspNetManoPairedDataset
from grasp_generator.datasets.packed_mano_dataset import FLOAT_KEYS, INT_KEYS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack paired DexGraspNet partial/full/MANO samples into memmap training arrays."
    )
    parser.add_argument("--partial-root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--mano-root", type=Path, required=True)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4096,
        help="Number of samples assigned to each worker job.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=None,
        help="Accepted for compatibility; memmap packed v1 does not create shards.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    build_dataset(build_arg_parser().parse_args())


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    arrays_root = output_root / "arrays"
    arrays_root.mkdir(parents=True)

    rows = _read_jsonl(args.mano_root.resolve() / "manifest.jsonl", max_rows=args.max_samples)
    if not rows:
        raise ValueError(f"MANO manifest has no samples: {args.mano_root}")
    sample_count = len(rows)

    first_dataset = DexGraspNetManoPairedDataset(
        partial_root=args.partial_root,
        full_root=args.full_root,
        mano_root=args.mano_root,
        mano_asset_root=args.mano_asset_root,
        mano_side=args.mano_side,
        manifest_rows=rows[:1],
        validate_sample_paths=False,
    )
    first_sample = first_dataset[0]
    arrays = _create_arrays(
        arrays_root=arrays_root,
        sample=first_sample,
        num_samples=sample_count,
    )
    for array in arrays.values():
        array.flush()
    del arrays

    jobs = [
        PackJob(
            job_index=job_index,
            start_index=start_index,
            manifest_rows=rows[start_index : start_index + int(args.chunk_size)],
            partial_root=args.partial_root.resolve(),
            full_root=args.full_root.resolve(),
            mano_root=args.mano_root.resolve(),
            mano_asset_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
            output_root=output_root,
        )
        for job_index, start_index in enumerate(range(0, sample_count, int(args.chunk_size)))
    ]
    results = _run_jobs(
        jobs,
        num_workers=int(args.num_workers),
        no_progress=bool(args.no_progress),
    )
    _merge_metadata_parts(results, output_root / "metadata.jsonl")

    metadata = {
        "dataset_format": "grasp_generator_paired_mano_packed_v3",
        "storage": "npy_memmap",
        "target_schema": "grasp_pose_6d_gripper_wrist_translation_plus_mano_orient_and_hand_pose_45d",
        "partial_root": args.partial_root.resolve().as_posix(),
        "full_root": args.full_root.resolve().as_posix(),
        "mano_root": args.mano_root.resolve().as_posix(),
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": str(args.mano_side),
        "num_samples": sample_count,
        "num_workers": int(args.num_workers),
        "chunk_size": int(args.chunk_size),
        "normalization": first_dataset.normalizer.config(),
        "source_dataset_format": "grasp_generator_shadow_to_mano_v1",
        "float_keys": list(FLOAT_KEYS),
        "int_keys": list(INT_KEYS),
    }
    _write_json(output_root / "dataset.json", metadata)
    return metadata


@dataclass(frozen=True)
class PackJob:
    job_index: int
    start_index: int
    manifest_rows: list[dict[str, Any]]
    partial_root: Path
    full_root: Path
    mano_root: Path
    mano_asset_root: Path
    mano_side: str
    output_root: Path


@dataclass(frozen=True)
class PackResult:
    job_index: int
    start_index: int
    num_samples: int
    metadata_part_path: Path


def _run_jobs(
    jobs: list[PackJob],
    *,
    num_workers: int,
    no_progress: bool,
) -> list[PackResult]:
    if num_workers == 1:
        iterator = tqdm(jobs, desc="chunks", unit="chunk", disable=no_progress)
        return [_pack_job(job) for job in iterator]

    results: list[PackResult] = []
    progress = tqdm(total=len(jobs), desc="chunks", unit="chunk", disable=no_progress)
    try:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_pack_job, job) for job in jobs]
            for future in as_completed(futures):
                results.append(future.result())
                progress.update(1)
    finally:
        progress.close()
    return results


def _pack_job(job: PackJob) -> PackResult:
    dataset = DexGraspNetManoPairedDataset(
        partial_root=job.partial_root,
        full_root=job.full_root,
        mano_root=job.mano_root,
        mano_asset_root=job.mano_asset_root,
        mano_side=job.mano_side,
        manifest_rows=job.manifest_rows,
        validate_sample_paths=False,
    )
    arrays = _open_arrays(job.output_root / "arrays")
    metadata_part_path = job.output_root / "metadata_parts" / f"part_{job.job_index:06d}.jsonl"
    metadata_part_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_part_path.open("w", encoding="utf-8") as metadata_file:
        for local_index in range(len(dataset)):
            sample = dataset[local_index]
            global_index = job.start_index + local_index
            _write_sample_arrays(arrays, sample, index=global_index)
            metadata_file.write(json.dumps(_metadata_row(sample), sort_keys=True) + "\n")
    for array in arrays.values():
        array.flush()
    return PackResult(
        job_index=job.job_index,
        start_index=job.start_index,
        num_samples=len(dataset),
        metadata_part_path=metadata_part_path,
    )


def _open_arrays(arrays_root: Path) -> dict[str, np.memmap]:
    arrays: dict[str, np.memmap] = {}
    for key in FLOAT_KEYS + INT_KEYS:
        arrays[key] = np.load(arrays_root / f"{key}.npy", mmap_mode="r+")
    return arrays


def _merge_metadata_parts(results: list[PackResult], metadata_path: Path) -> None:
    ordered = sorted(results, key=lambda result: result.job_index)
    with metadata_path.open("w", encoding="utf-8") as output:
        for result in ordered:
            with result.metadata_part_path.open("r", encoding="utf-8") as part:
                shutil.copyfileobj(part, output)


def _create_arrays(
    *,
    arrays_root: Path,
    sample: dict[str, Any],
    num_samples: int,
) -> dict[str, np.memmap]:
    arrays: dict[str, np.memmap] = {}
    for key in FLOAT_KEYS:
        value = _as_numpy(sample[key]).astype(np.float32, copy=False)
        arrays[key] = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(num_samples, *value.shape),
        )
    for key in INT_KEYS:
        value = _as_numpy(sample[key]).astype(np.int64, copy=False)
        arrays[key] = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(num_samples, *value.shape),
        )
    return arrays


def _write_sample_arrays(
    arrays: dict[str, np.memmap],
    sample: dict[str, Any],
    *,
    index: int,
) -> None:
    for key in FLOAT_KEYS:
        arrays[key][index] = _as_numpy(sample[key]).astype(np.float32, copy=False)
    for key in INT_KEYS:
        arrays[key][index] = _as_numpy(sample[key]).astype(np.int64, copy=False)


def _metadata_row(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "source_sample_path": str(sample["source_sample_path"]),
        "full_sample_path": str(sample["full_sample_path"]),
        "mano_sample_path": str(sample["mano_sample_path"]),
    }


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _validate_args(args: argparse.Namespace) -> None:
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.shard_size is not None and args.shard_size <= 0:
        raise ValueError("--shard-size must be positive")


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
