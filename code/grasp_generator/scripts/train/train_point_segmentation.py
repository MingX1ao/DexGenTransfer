from __future__ import annotations

import argparse
import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset, RoboDexWorldRolloutDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import is_robodex_world_rollout_dataset
from grasp_generator.models import PointNetPlusPlusSegmentation


OBJECT_SEMANTIC_ID = 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PointNet++ object segmentation on packed v5/v6 scenes.")
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--rollout-view", choices=("top", "side", "fused"), default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/grasp_generator/train_point_segmentation"),
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight", type=float, default=6.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--backend", type=str, default="nccl")
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=("bf16", "fp16", "none"))
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    try:
        train_point_segmentation(build_arg_parser().parse_args())
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def train_point_segmentation(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    if is_robodex_world_rollout_dataset(args.packed_root) and args.rollout_view is None:
        args.rollout_view = "fused"
    distributed = _distributed_requested(args)
    rank, local_rank, world_size = _distributed_info(distributed)
    device = _resolve_device(str(args.device), local_rank=local_rank)
    if distributed:
        process_group_device = None
        if device.type == "cuda":
            torch.cuda.set_device(device)
            process_group_device = device
        if not dist.is_initialized():
            dist.init_process_group(backend=str(args.backend), device_id=process_group_device)

    torch.manual_seed(int(args.seed) + rank)
    np.random.seed(int(args.seed) + rank)
    _configure_torch_runtime(device)

    dataset_class = (
        RoboDexWorldRolloutDataset
        if is_robodex_world_rollout_dataset(args.packed_root)
        else PackedDexGraspNetManoDataset
    )
    dataset_kwargs = (
        {"view": args.rollout_view, "segmentation_only": True}
        if dataset_class is RoboDexWorldRolloutDataset
        else {}
    )
    train_dataset = dataset_class(
        args.packed_root,
        max_samples=args.max_samples,
        include_semantic_fields=True,
        split="train",
        **dataset_kwargs,
    )
    val_dataset = dataset_class(
        args.packed_root,
        max_samples=args.max_samples,
        include_semantic_fields=True,
        split="val",
        **dataset_kwargs,
    )
    train_sampler = None
    val_sampler = None
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
    loader_kwargs = {
        "num_workers": int(args.num_workers),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(args.num_workers) > 0,
        "prefetch_factor": int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        "worker_init_fn": _make_worker_init_fn(int(args.seed), rank),
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=train_sampler is not None,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        **loader_kwargs,
    )

    model = PointNetPlusPlusSegmentation(
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
    ).to(device)
    if distributed:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    amp_dtype, use_amp, use_scaler = _resolve_amp(str(args.amp_dtype), device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    run_id, run_dir = _make_run_dir(args.output_root, args.run_id)
    if distributed:
        run_id = _broadcast_object(run_id if rank == 0 else None, src=0)
    run_dir = args.output_root / run_id
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(
            run_dir / "args.json",
            {
                **vars(args),
                "normalization": train_dataset.normalizer.config(),
                "dataset_format": train_dataset.metadata.get("dataset_format"),
                "distributed": distributed,
                "rank": rank,
                "world_size": world_size,
                "amp_dtype": str(args.amp_dtype),
                "object_semantic_id": OBJECT_SEMANTIC_ID,
            },
        )
    _barrier(device)

    best_metric = -float("inf")
    best_epoch = 0
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    history: list[dict[str, Any]] = []
    for epoch in tqdm(range(1, int(args.epochs) + 1), desc="epochs", disable=rank != 0):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            train=True,
            positive_weight=float(args.positive_weight),
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=scaler,
            distributed=distributed,
            no_progress=bool(args.no_progress) or rank != 0,
            desc="train",
        )
        _barrier(device)
        val_metrics = _run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            train=False,
            positive_weight=float(args.positive_weight),
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=None,
            distributed=distributed,
            no_progress=bool(args.no_progress) or rank != 0,
            desc="val",
        )
        metrics = {"epoch": int(epoch), **train_metrics, **val_metrics}
        history.append(metrics)
        if rank == 0:
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(_json_safe(metrics), sort_keys=True) + "\n")
            _write_json(run_dir / "metrics.json", {"history": history})
            checkpoint = _make_checkpoint(
                model=_unwrap_model(model),
                optimizer=optimizer,
                args=args,
                epoch=epoch,
                metrics=metrics,
                normalization=train_dataset.normalizer.config(),
                coordinate_contract=train_dataset.metadata.get("coordinate_contract"),
            )
            torch.save(checkpoint, latest_path)
            selection = float(metrics["val_iou"])
            if selection > best_metric:
                best_metric = selection
                best_epoch = epoch
                torch.save(checkpoint, best_path)
            if int(args.save_every) > 0 and epoch % int(args.save_every) == 0:
                torch.save(checkpoint, run_dir / f"epoch_{epoch:04d}.pt")
        _barrier(device)

    summary = {
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "best_checkpoint_path": best_path.as_posix(),
        "latest_checkpoint_path": latest_path.as_posix(),
        "best_metric_name": "val_iou",
        "best_metric_value": best_metric,
        "best_epoch": best_epoch,
        "train_sample_count": len(train_dataset),
        "val_sample_count": len(val_dataset),
        "final_metrics": history[-1] if history else {},
    }
    if rank == 0:
        _write_json(run_dir / "summary.json", summary)
        print(f"Wrote run: {run_dir}")
    _barrier(device)
    if distributed:
        dist.destroy_process_group()
    return summary


def _run_epoch(
    *,
    model: PointNetPlusPlusSegmentation | DDP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    positive_weight: float,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None,
    distributed: bool,
    no_progress: bool,
    desc: str,
) -> dict[str, float]:
    model.train(train)
    stats = MetricAccumulator()
    context = torch.enable_grad() if train else torch.no_grad()
    iterator = tqdm(loader, desc=desc, unit="batch", disable=no_progress)
    with context:
        for batch in iterator:
            points = batch["partial_points"].to(device, non_blocking=True)
            labels = (batch["point_semantic"].to(device, non_blocking=True) == OBJECT_SEMANTIC_ID).float()
            with _autocast_context(device=device, dtype=amp_dtype, enabled=use_amp):
                output = model(points)
                weights = torch.where(
                    labels > 0.5,
                    torch.as_tensor(float(positive_weight), dtype=labels.dtype, device=labels.device),
                    torch.ones((), dtype=labels.dtype, device=labels.device),
                )
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    output.logits,
                    labels,
                    weight=weights,
                )
            if train:
                if optimizer is None:
                    raise RuntimeError("optimizer is required for training")
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                metrics = _segmentation_metrics(output.scores.detach(), labels.detach())
            batch_size = int(points.shape[0])
            stats.update("loss", loss, weight=batch_size)
            for name, value in metrics.items():
                stats.update(name, value, weight=batch_size)
            iterator.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", batch=batch_size)
    stats.reduce(device=device, distributed=distributed)
    return stats.metrics(prefix="train" if train else "val")


def _segmentation_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
    predictions = scores >= 0.5
    positives = labels > 0.5
    true_positive = (predictions & positives).sum(dim=1).float()
    false_positive = (predictions & ~positives).sum(dim=1).float()
    false_negative = (~predictions & positives).sum(dim=1).float()
    true_negative = (~predictions & ~positives).sum(dim=1).float()
    precision = true_positive / torch.clamp(true_positive + false_positive, min=1.0)
    recall = true_positive / torch.clamp(true_positive + false_negative, min=1.0)
    iou = true_positive / torch.clamp(true_positive + false_positive + false_negative, min=1.0)
    accuracy = (true_positive + true_negative) / torch.clamp(torch.as_tensor(labels.shape[1], device=labels.device), min=1)
    object_ratio = positives.float().mean(dim=1)
    predicted_ratio = predictions.float().mean(dim=1)
    return {
        "accuracy": accuracy.mean(),
        "precision": precision.mean(),
        "recall": recall.mean(),
        "iou": iou.mean(),
        "object_ratio": object_ratio.mean(),
        "predicted_object_ratio": predicted_ratio.mean(),
    }


def _make_checkpoint(
    *,
    model: PointNetPlusPlusSegmentation,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, Any],
    normalization: dict[str, float],
    coordinate_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "normalization": normalization,
        "coordinate_contract": coordinate_contract,
        "pointcloud_view": getattr(args, "rollout_view", None),
        "epoch": int(epoch),
        "metrics": metrics,
        "model_class": "grasp_generator.models.PointNetPlusPlusSegmentation",
        "model_config": {
            "hidden_dim": int(args.hidden_dim),
            "dropout": float(args.dropout),
        },
        "object_semantic_id": OBJECT_SEMANTIC_ID,
    }


class MetricAccumulator:
    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}

    def update(self, name: str, value: torch.Tensor | float, *, weight: int | float = 1.0) -> None:
        scalar = float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)
        bucket = self.values.setdefault(name, [0.0, 0.0])
        bucket[0] += scalar * float(weight)
        bucket[1] += float(weight)

    def reduce(self, *, device: torch.device, distributed: bool) -> None:
        if not distributed or not dist.is_available() or not dist.is_initialized():
            return
        for name, bucket in self.values.items():
            tensor = torch.tensor(bucket, dtype=torch.float64, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            self.values[name] = [float(tensor[0].item()), float(tensor[1].item())]

    def metrics(self, *, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}_{name}": (values[0] / values[1] if values[1] > 0.0 else 0.0)
            for name, values in self.values.items()
        }


def _unwrap_model(model: PointNetPlusPlusSegmentation | DDP) -> PointNetPlusPlusSegmentation:
    return model.module if isinstance(model, DDP) else model


def _resolve_device(spec: str, *, local_rank: int = 0) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cpu")
    if spec == "cuda" and torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device(spec)


def _make_run_dir(output_root: Path, run_id: str | None) -> tuple[str, Path]:
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_id, output_root / run_id


def _distributed_requested(args: argparse.Namespace) -> bool:
    return bool(args.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1)


def _distributed_info(distributed: bool) -> tuple[int, int, int]:
    if not distributed:
        return 0, 0, 1
    return (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("LOCAL_RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )


def _configure_torch_runtime(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def _resolve_amp(
    amp_dtype_spec: str,
    device: torch.device,
) -> tuple[torch.dtype | None, bool, bool]:
    if device.type != "cuda" or amp_dtype_spec == "none":
        return None, False, False
    if amp_dtype_spec == "bf16":
        return torch.bfloat16, True, False
    if amp_dtype_spec == "fp16":
        return torch.float16, True, True
    raise ValueError(f"unsupported amp dtype: {amp_dtype_spec}")


def _autocast_context(
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    enabled: bool,
) -> contextlib.AbstractContextManager[Any]:
    if not enabled or dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _make_worker_init_fn(base_seed: int, rank: int):
    def _init(worker_id: int) -> None:
        worker_seed = base_seed + rank * 1_000_003 + worker_id
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init


def _barrier(device: torch.device | None = None) -> None:
    if dist.is_available() and dist.is_initialized():
        if device is not None and device.type == "cuda":
            dist.barrier(device_ids=[device.index])
        else:
            dist.barrier()


def _broadcast_object(value: Any, *, src: int = 0) -> Any:
    if not dist.is_available() or not dist.is_initialized():
        return value
    payload = [value]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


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
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.weight_decay < 0.0:
        raise ValueError("--weight-decay must be non-negative")
    if args.positive_weight <= 0.0:
        raise ValueError("--positive-weight must be positive")
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be positive")
    if args.amp_dtype not in ("bf16", "fp16", "none"):
        raise ValueError("--amp-dtype must be bf16, fp16, or none")


if __name__ == "__main__":
    main()
