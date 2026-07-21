from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset, RoboDexWorldRolloutDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import is_robodex_world_rollout_dataset
from grasp_generator.models import (
    PointNetPlusPlusSegmentation,
    resample_object_points_with_indices,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache frozen point-segmentation predictions by packed dataset row."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--rollout-view", choices=("top", "side", "fused"), default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--point-count", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--backend", type=str, default="nccl")
    parser.add_argument(
        "--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16"
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    try:
        cache_predictions(build_arg_parser().parse_args())
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


@torch.inference_mode()
def cache_predictions(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    if is_robodex_world_rollout_dataset(args.packed_root) and args.rollout_view is None:
        args.rollout_view = "fused"
    distributed = bool(args.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1)
    rank = int(os.environ.get("RANK", "0")) if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if distributed else 0
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if distributed else 1
    device = _resolve_device(str(args.device), local_rank=local_rank)
    if distributed:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group(backend=str(args.backend))

    is_world = is_robodex_world_rollout_dataset(args.packed_root)
    dataset = (
        RoboDexWorldRolloutDataset(
            args.packed_root,
            view=args.rollout_view,
            segmentation_only=True,
        )
        if is_world
        else PackedDexGraspNetManoDataset(args.packed_root)
    )
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        if distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        sampler=sampler,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        persistent_workers=int(args.num_workers) > 0,
        prefetch_factor=(
            int(args.prefetch_factor) if int(args.num_workers) > 0 else None
        ),
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _validate_normalization(checkpoint, dataset.normalizer.point_scale_m)
    _validate_coordinate_contract(checkpoint, dataset.metadata.get("coordinate_contract"))
    model = _make_model(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)

    output_root = args.output_root.resolve()
    if rank == 0:
        output_root.mkdir(parents=True, exist_ok=False)
        np.lib.format.open_memmap(
            output_root / "object_points.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(dataset), int(args.point_count), 3),
        )
        np.lib.format.open_memmap(
            output_root / "object_center.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(dataset), 3),
        )
        np.lib.format.open_memmap(
            output_root / "source_indices.npy",
            mode="w+",
            dtype=np.int64,
            shape=(len(dataset), int(args.point_count)),
        )
        np.lib.format.open_memmap(
            output_root / "completed.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(dataset),),
        )
        _write_json(output_root / "cache.json", _metadata(args, dataset, status="building"))
    _barrier()

    object_points_cache = np.load(output_root / "object_points.npy", mmap_mode="r+")
    object_center_cache = np.load(output_root / "object_center.npy", mmap_mode="r+")
    source_indices_cache = np.load(output_root / "source_indices.npy", mmap_mode="r+")
    completed_cache = np.load(output_root / "completed.npy", mmap_mode="r+")
    amp_dtype = _amp_dtype(str(args.amp_dtype), device)
    iterator = tqdm(
        loader,
        desc="segmentation cache",
        unit="batch",
        disable=bool(args.no_progress) or rank != 0,
    )
    for batch in iterator:
        row_indices = batch["dataset_index"].numpy().astype(np.int64, copy=False)
        scene_points = batch["partial_points"].to(device, non_blocking=True)
        with _autocast_context(device=device, dtype=amp_dtype):
            scores = model(scene_points).scores
        object_points, source_indices = resample_object_points_with_indices(
            scene_points,
            scores,
            point_count=int(args.point_count),
            threshold=float(args.threshold),
        )
        centers = (object_points.amin(dim=1) + object_points.amax(dim=1)) * 0.5
        object_points_cache[row_indices] = object_points.float().cpu().numpy()
        object_center_cache[row_indices] = centers.float().cpu().numpy()
        source_indices_cache[row_indices] = source_indices.cpu().numpy()
        completed_cache[row_indices] = 1

    object_points_cache.flush()
    object_center_cache.flush()
    source_indices_cache.flush()
    completed_cache.flush()
    _barrier()
    metadata = _metadata(args, dataset, status="complete")
    completed = np.load(output_root / "completed.npy", mmap_mode="r")
    missing = int(np.count_nonzero(completed == 0))
    if missing:
        raise RuntimeError(f"segmentation cache has {missing} unwritten rows")
    if rank == 0:
        _write_json(output_root / "cache.json", metadata)
        print(f"Wrote segmentation cache: {output_root}")
    _barrier()
    return metadata


def _make_model(checkpoint: dict[str, Any]) -> PointNetPlusPlusSegmentation:
    config = dict(checkpoint.get("model_config", {}))
    allowed = {
        "point_dim",
        "hidden_dim",
        "first_center_count",
        "second_center_count",
        "dropout",
    }
    return PointNetPlusPlusSegmentation(
        **{key: value for key, value in config.items() if key in allowed}
    )


def _metadata(
    args: argparse.Namespace,
    dataset: PackedDexGraspNetManoDataset | RoboDexWorldRolloutDataset,
    *,
    status: str,
) -> dict[str, Any]:
    return {
        "cache_format": (
            "grasp_generator_point_segmentation_cache_v2"
            if isinstance(dataset, RoboDexWorldRolloutDataset)
            else "grasp_generator_point_segmentation_cache_v1"
        ),
        "status": status,
        "packed_root": args.packed_root.resolve().as_posix(),
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "num_samples": len(dataset),
        "point_count": int(args.point_count),
        "threshold": float(args.threshold),
        "point_scale_m": float(dataset.normalizer.point_scale_m),
        "coordinate_contract": dataset.metadata.get("coordinate_contract"),
        "rollout_view": getattr(dataset, "view", None),
    }


def _validate_normalization(checkpoint: dict[str, Any], point_scale_m: float) -> None:
    normalization = checkpoint.get("normalization", {})
    checkpoint_scale = normalization.get("point_scale_m")
    if checkpoint_scale is not None and not np.isclose(
        float(checkpoint_scale), float(point_scale_m)
    ):
        raise ValueError(
            "segmentation checkpoint point_scale_m does not match packed dataset: "
            f"{checkpoint_scale} != {point_scale_m}"
        )


def _validate_coordinate_contract(
    checkpoint: dict[str, Any], dataset_contract: dict[str, Any] | None
) -> None:
    if dataset_contract is None:
        return
    checkpoint_contract = checkpoint.get("coordinate_contract")
    if not isinstance(checkpoint_contract, dict):
        raise ValueError("segmentation checkpoint has no coordinate_contract")
    if checkpoint_contract.get("physical_frame") != dataset_contract.get("physical_frame"):
        raise ValueError("segmentation checkpoint and dataset coordinate frames differ")


def _validate_args(args: argparse.Namespace) -> None:
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"--checkpoint does not exist: {args.checkpoint}")
    if args.output_root.exists():
        raise FileExistsError(f"--output-root already exists: {args.output_root}")
    if not 0.0 <= float(args.threshold) <= 1.0:
        raise ValueError("--threshold must be in [0, 1]")
    if int(args.point_count) <= 0 or int(args.batch_size) <= 0:
        raise ValueError("--point-count and --batch-size must be positive")
    if int(args.num_workers) < 0 or int(args.prefetch_factor) <= 0:
        raise ValueError("invalid DataLoader worker settings")


def _resolve_device(spec: str, *, local_rank: int) -> torch.device:
    if spec == "auto":
        return torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if spec == "cuda":
        return torch.device(f"cuda:{local_rank}")
    return torch.device(spec)


def _amp_dtype(spec: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or spec == "none":
        return None
    return torch.bfloat16 if spec == "bf16" else torch.float16


def _autocast_context(
    *, device: torch.device, dtype: torch.dtype | None
) -> contextlib.AbstractContextManager[Any]:
    if device.type != "cuda" or dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
