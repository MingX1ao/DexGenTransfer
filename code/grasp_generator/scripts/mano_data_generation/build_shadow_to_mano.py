from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
import queue
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import write_json
from grasp_generator.mano_data_generation.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetResult,
    ShadowToManoRetargetConfig,
)


_WORKER_DATASET: RetargetSourceDataset | None = None
_WORKER_RETARGETER: ShadowHandToManoRetargeter | None = None
_WORKER_OUTPUT_ROOT: Path | None = None
_WORKER_MANO_ROOT: Path | None = None
_WORKER_MANO_SIDE: str | None = None
_WORKER_PROGRESS_QUEUE: object | None = None
_WORKER_BATCH_SIZE: int = 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Shadow Hand -> MANO retargeted dataset.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--mano-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device for MANO fitting, e.g. auto, cpu, cuda, cuda:0.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--landmark-fit-steps", type=int, default=200)
    parser.add_argument("--force-closure-steps", type=int, default=0)
    parser.add_argument(
        "--skip-force-closure",
        action="store_true",
        help="Skip static force-closure diagnostics for faster landmark-only export.",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated GPU ids assigned round-robin to worker processes.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Number of samples processed by each worker shard.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of samples fitted together inside each worker.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_dataset(args)


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    _validate_args(args, input_root)
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    dataset = RetargetSourceDataset(input_root)
    if args.max_samples is not None:
        sample_count = min(len(dataset), args.max_samples)
    else:
        sample_count = len(dataset)
    del dataset

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    shards = _make_shards(sample_count=sample_count, chunk_size=int(args.chunk_size))
    results = _run_shards(
        shards,
        input_root=input_root,
        output_root=output_root,
        mano_root=args.mano_root.resolve(),
        mano_side=args.mano_side,
        dexgraspnet_root=args.dexgraspnet_root.resolve(),
        device=args.device,
        force_closure_steps=int(args.force_closure_steps),
        landmark_fit_steps=int(args.landmark_fit_steps),
        skip_force_closure=bool(args.skip_force_closure),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        gpu_ids=gpu_ids,
        no_progress=bool(args.no_progress),
    )

    manifest_path = output_root / "manifest.jsonl"
    _merge_manifest_parts(results, manifest_path)

    metadata = {
        "dataset_format": "grasp_generator_shadow_to_mano_v1",
        "input_root": input_root.as_posix(),
        "output_root": output_root.as_posix(),
        "mano_root": args.mano_root.resolve().as_posix(),
        "mano_side": args.mano_side,
        "device": args.device,
        "num_samples": sum(result.num_samples for result in results),
        "num_workers": int(args.num_workers),
        "gpu_ids": gpu_ids,
        "chunk_size": int(args.chunk_size),
        "batch_size": int(args.batch_size),
        "landmark_fit_steps": int(args.landmark_fit_steps),
        "force_closure_steps": int(args.force_closure_steps),
        "skip_force_closure": bool(args.skip_force_closure),
        "mano_init_joint_vector_dim": 16,
        "mano_root_translation_dim": 3,
        "mano_global_orient_dim": 3,
        "mano_hand_pose_dim": 45,
        "mano_pose_dim": 48,
        "mano_betas_dim": 10,
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


def _validate_args(args: argparse.Namespace, input_root: Path) -> None:
    if not input_root.is_dir():
        raise FileNotFoundError(f"input root does not exist: {input_root}")
    mano_root = args.mano_root.resolve()
    if not mano_root.is_dir():
        raise FileNotFoundError(f"MANO root does not exist: {mano_root}")
    mano_model = mano_root / "models" / f"MANO_{args.mano_side.upper()}.pkl"
    if not mano_model.is_file():
        raise FileNotFoundError(f"missing MANO model file: {mano_model}")
    dexgraspnet_root = args.dexgraspnet_root.resolve()
    if not dexgraspnet_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet root does not exist: {dexgraspnet_root}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.force_closure_steps < 0:
        raise ValueError("--force-closure-steps must be non-negative")
    if args.landmark_fit_steps <= 0:
        raise ValueError("--landmark-fit-steps must be positive")
    if args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")


@dataclass(frozen=True)
class RetargetShard:
    shard_index: int
    start_index: int
    end_index: int


@dataclass(frozen=True)
class RetargetShardResult:
    shard_index: int
    num_samples: int
    manifest_part_path: Path


@dataclass(frozen=True)
class RetargetSourceSample:
    sample_path: Path
    object_code: str
    grasp_index: int


class RetargetSourceDataset:
    def __init__(self, dataset_root: Path) -> None:
        self.dataset_root = Path(dataset_root)
        metadata = _read_json(self.dataset_root / "dataset.json")
        dataset_format = str(metadata["dataset_format"])
        if dataset_format != "grasp_generator_dexgraspnet_partial_v1":
            raise ValueError(f"unsupported dataset_format: {dataset_format}")
        self.samples = [
            RetargetSourceSample(
                sample_path=self.dataset_root / row["sample_path"],
                object_code=str(row["object_code"]),
                grasp_index=int(row["grasp_index"]),
            )
            for row in _read_jsonl(self.dataset_root / "manifest.jsonl")
        ]
        if not self.samples:
            raise ValueError(f"dataset has no samples: {self.dataset_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        spec = self.samples[index]
        with np.load(spec.sample_path, allow_pickle=False) as sample:
            return {
                "partial_points_object": np.asarray(
                    sample["partial_points_object"],
                    dtype=np.float32,
                ),
                "wrist_translation": np.asarray(sample["wrist_translation"], dtype=np.float32),
                "wrist_rotation_matrix": np.asarray(
                    sample["wrist_rotation_matrix"],
                    dtype=np.float32,
                ),
                "hand_joint_positions": np.asarray(
                    sample["hand_joint_positions"],
                    dtype=np.float32,
                ),
                "hand_pose": np.asarray(sample["hand_pose"], dtype=np.float32),
                "grasp_index": int(sample["grasp_index"]),
                "object_code": spec.object_code,
                "sample_path": spec.sample_path.as_posix(),
            }


def _run_shards(
    shards: list[RetargetShard],
    *,
    input_root: Path,
    output_root: Path,
    mano_root: Path,
    mano_side: str,
    dexgraspnet_root: Path,
    device: str,
    force_closure_steps: int,
    landmark_fit_steps: int,
    skip_force_closure: bool,
    batch_size: int,
    num_workers: int,
    gpu_ids: list[int],
    no_progress: bool,
) -> list[RetargetShardResult]:
    if not shards:
        return []
    if num_workers == 1:
        _init_worker(
            gpu_ids[0] if gpu_ids else None,
            input_root,
            output_root,
            mano_root,
            mano_side,
            dexgraspnet_root,
            device,
            force_closure_steps,
            landmark_fit_steps,
            skip_force_closure,
            batch_size,
        )
        results = []
        progress = tqdm(
            total=sum(shard.end_index - shard.start_index for shard in shards),
            desc="samples",
            unit="sample",
            disable=no_progress,
        )
        try:
            for shard in shards:
                result = _process_shard(shard)
                results.append(result)
                progress.update(result.num_samples)
        finally:
            progress.close()
        return results

    results: list[RetargetShardResult] = []
    progress = tqdm(
        total=sum(shard.end_index - shard.start_index for shard in shards),
        desc="samples",
        unit="sample",
        disable=no_progress,
    )
    futures = []
    spawn_context = mp.get_context("spawn")
    progress_queue = None if no_progress else spawn_context.Queue()
    try:
        if gpu_ids:
            executors = [
                ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=spawn_context,
                    initializer=_init_worker,
                    initargs=(
                        gpu_id,
                        input_root,
                        output_root,
                        mano_root,
                        mano_side,
                        dexgraspnet_root,
                        device,
                        force_closure_steps,
                        landmark_fit_steps,
                        skip_force_closure,
                        batch_size,
                        progress_queue,
                    ),
                )
                for gpu_id, worker_count in zip(
                    gpu_ids, _split_worker_counts(num_workers, len(gpu_ids))
                )
                if worker_count > 0
            ]
        else:
            executors = [
                ProcessPoolExecutor(
                    max_workers=num_workers,
                    mp_context=spawn_context,
                    initializer=_init_worker,
                    initargs=(
                        None,
                        input_root,
                        output_root,
                        mano_root,
                        mano_side,
                        dexgraspnet_root,
                        device,
                        force_closure_steps,
                        landmark_fit_steps,
                        skip_force_closure,
                        batch_size,
                        progress_queue,
                    ),
                )
            ]
        try:
            for shard in shards:
                executor = executors[shard.shard_index % len(executors)]
                futures.append(executor.submit(_process_shard, shard))
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                _drain_progress_queue(progress_queue, progress)
                for future in done:
                    results.append(future.result())
            _drain_progress_queue(progress_queue, progress)
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=False)
    finally:
        progress.close()
    return results


def _init_worker(
    gpu_id: int | None,
    input_root: Path,
    output_root: Path,
    mano_root: Path,
    mano_side: str,
    dexgraspnet_root: Path,
    device: str,
    force_closure_steps: int,
    landmark_fit_steps: int,
    skip_force_closure: bool,
    batch_size: int,
    progress_queue: object | None = None,
) -> None:
    global _WORKER_DATASET
    global _WORKER_RETARGETER
    global _WORKER_OUTPUT_ROOT
    global _WORKER_MANO_ROOT
    global _WORKER_MANO_SIDE
    global _WORKER_PROGRESS_QUEUE
    global _WORKER_BATCH_SIZE

    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _WORKER_DATASET = RetargetSourceDataset(input_root)
    _WORKER_RETARGETER = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=mano_root,
            mano_side=mano_side,
            dexgraspnet_root=dexgraspnet_root,
            device=device,
            landmark_fit_steps=landmark_fit_steps,
            force_closure_steps=force_closure_steps,
            skip_force_closure=skip_force_closure,
        )
    )
    _WORKER_OUTPUT_ROOT = output_root
    _WORKER_MANO_ROOT = mano_root.resolve()
    _WORKER_MANO_SIDE = mano_side
    _WORKER_PROGRESS_QUEUE = progress_queue
    _WORKER_BATCH_SIZE = int(batch_size)


def _process_shard(shard: RetargetShard) -> RetargetShardResult:
    if _WORKER_DATASET is None or _WORKER_RETARGETER is None:
        raise RuntimeError("retargeting worker is not initialized")
    if (
        _WORKER_OUTPUT_ROOT is None
        or _WORKER_MANO_ROOT is None
        or _WORKER_MANO_SIDE is None
    ):
        raise RuntimeError("retargeting worker paths are not initialized")

    manifest_parts_dir = _WORKER_OUTPUT_ROOT / "_manifest_parts"
    manifest_parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_part_path = manifest_parts_dir / f"{shard.shard_index:06d}.jsonl"
    with manifest_part_path.open("w", encoding="utf-8") as manifest:
        for start in range(shard.start_index, shard.end_index, _WORKER_BATCH_SIZE):
            end = min(shard.end_index, start + _WORKER_BATCH_SIZE)
            samples = [_WORKER_DATASET[index] for index in range(start, end)]
            results = _WORKER_RETARGETER.retarget_samples(samples)
            for sample, result in zip(samples, results):
                row = _write_retargeted_sample(
                    output_root=_WORKER_OUTPUT_ROOT,
                    mano_root=_WORKER_MANO_ROOT,
                    mano_side=_WORKER_MANO_SIDE,
                    sample=sample,
                    result=result,
                )
                manifest.write(json.dumps(row, sort_keys=True) + "\n")
                if _WORKER_PROGRESS_QUEUE is not None:
                    _WORKER_PROGRESS_QUEUE.put(1)
    return RetargetShardResult(
        shard_index=shard.shard_index,
        num_samples=shard.end_index - shard.start_index,
        manifest_part_path=manifest_part_path,
    )


def _write_retargeted_sample(
    *,
    output_root: Path,
    mano_root: Path,
    mano_side: str,
    sample: dict[str, object],
    result: ShadowToManoRetargetResult,
) -> dict[str, object]:
    sample_rel_path = (
        Path("samples")
        / str(sample["object_code"])
        / f"grasp_{int(sample['grasp_index']):06d}.npz"
    )
    out_sample_path = output_root / sample_rel_path
    out_sample_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_sample_path,
        mano_root_translation=result.mano_root_translation,
        mano_root_rotation_6d=result.mano_root_rotation_6d,
        mano_init_joint_vector=result.mano_init_joint_vector,
        mano_global_orient=result.mano_global_orient,
        mano_hand_pose=result.mano_hand_pose,
        mano_pose=result.mano_pose,
        mano_betas=result.mano_betas,
        source_sample_path=sample["sample_path"],
        source_object_code=sample["object_code"],
        source_grasp_index=np.asarray(sample["grasp_index"], dtype=np.int64),
        force_closure_error=np.asarray(json.dumps(result.force_closure_error), dtype=object),
        fit_error=np.asarray(json.dumps(result.fit_error), dtype=object),
    )
    return {
        "sample_path": sample_rel_path.as_posix(),
        "source_sample_path": sample["sample_path"],
        "source_object_code": sample["object_code"],
        "source_grasp_index": int(sample["grasp_index"]),
        "mano_side": mano_side,
        "mano_root": mano_root.as_posix(),
        "mano_init_joint_vector_dim": int(result.mano_init_joint_vector.shape[0]),
        "mano_root_translation_dim": int(result.mano_root_translation.shape[0]),
        "mano_global_orient_dim": int(result.mano_global_orient.shape[0]),
        "mano_hand_pose_dim": int(result.mano_hand_pose.shape[0]),
        "mano_pose_dim": int(result.mano_pose.shape[0]),
        "mano_betas_dim": int(result.mano_betas.shape[0]),
        "force_closure_error": result.force_closure_error,
        "fit_error": result.fit_error,
        "mano_mapping": result.mano_mapping,
    }


def _merge_manifest_parts(results: list[RetargetShardResult], manifest_path: Path) -> None:
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for result in sorted(results, key=lambda item: item.shard_index):
            with result.manifest_part_path.open("r", encoding="utf-8") as part:
                shutil.copyfileobj(part, manifest)
    shutil.rmtree(manifest_path.parent / "_manifest_parts")


def _drain_progress_queue(progress_queue: object | None, progress: tqdm) -> None:
    if progress_queue is None:
        return
    while True:
        try:
            progress.update(int(progress_queue.get_nowait()))
        except queue.Empty:
            break


def _read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _make_shards(*, sample_count: int, chunk_size: int) -> list[RetargetShard]:
    shards = []
    for shard_index, start in enumerate(range(0, sample_count, chunk_size)):
        end = min(sample_count, start + chunk_size)
        shards.append(
            RetargetShard(
                shard_index=shard_index,
                start_index=start,
                end_index=end,
            )
        )
    return shards


def _parse_gpu_ids(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return []
    gpu_ids = []
    for item in raw.split(","):
        item = item.strip()
        if item == "":
            continue
        gpu_id = int(item)
        if gpu_id < 0:
            raise ValueError("--gpu-ids must contain non-negative integers")
        gpu_ids.append(gpu_id)
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu-ids must not contain duplicates")
    return gpu_ids


def _split_worker_counts(num_workers: int, num_groups: int) -> list[int]:
    base = num_workers // num_groups
    remainder = num_workers % num_groups
    return [base + (1 if index < remainder else 0) for index in range(num_groups)]


if __name__ == "__main__":
    main()
