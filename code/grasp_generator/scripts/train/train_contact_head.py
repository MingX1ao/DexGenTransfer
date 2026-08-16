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

from grasp_generator.datasets import RoboDexWorldRolloutDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import is_robodex_world_rollout_dataset
from grasp_generator.models import (
    ContactMapHead,
    GraspGeneratorModel,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.scripts.train.train_grasp_generator import (
    apply_point_translation_normalization,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a frozen-backbone partial contact-map head."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/grasp_generator/train_contact_head"),
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight-alpha", type=float, default=10.0)
    parser.add_argument("--mse-weight", type=float, default=0.25)
    parser.add_argument("--binary-weight", type=float, default=1.0)
    parser.add_argument("--finger-weight", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Enable distributed training. Usually inferred from torchrun.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        help="Distributed backend. Use nccl for CUDA training.",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="bf16",
        choices=("bf16", "fp16", "none"),
        help="Mixed precision mode. A100 should use bf16.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="DataLoader prefetch factor when num_workers > 0.",
    )
    parser.add_argument(
        "--weights",
        choices=("ema", "model"),
        default="ema",
        help="Backbone weights to load from checkpoint.",
    )
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument(
        "--point-translation-normalization",
        choices=("auto", "none", "object_partial_bbox"),
        default="auto",
        help="Point translation contract. auto follows the backbone checkpoint.",
    )
    parser.add_argument(
        "--segmentation-cache-root",
        type=Path,
        default=None,
        help=(
            "Optional offline segmentation cache for frozen-backbone input. "
            "Contact-head points and supervision remain GT object-only points."
        ),
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    try:
        train_contact_head(build_arg_parser().parse_args())
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def train_contact_head(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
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

    run_id, run_dir = _make_run_dir(args.output_root, args.run_id)
    if distributed:
        run_id = _broadcast_object(run_id if rank == 0 else None, src=0)
    run_dir = args.output_root / run_id
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
    _barrier(device)

    torch.manual_seed(int(args.seed) + rank)
    np.random.seed(int(args.seed) + rank)
    _configure_torch_runtime(device)

    checkpoint = torch.load(args.backbone_checkpoint, map_location=device, weights_only=False)
    point_translation_normalization = _resolve_point_translation_normalization(
        checkpoint,
        requested=str(args.point_translation_normalization),
    )
    partial_points_source = (
        "segmentation_cache" if args.segmentation_cache_root is not None else "object"
    )
    if args.segmentation_cache_root is not None and not args.segmentation_cache_root.is_dir():
        raise FileNotFoundError(
            f"--segmentation-cache-root does not exist: {args.segmentation_cache_root}"
        )
    include_debug_fields = point_translation_normalization == "object_partial_bbox"
    if not is_robodex_world_rollout_dataset(args.packed_root):
        raise ValueError(
            "finger-contact supervision requires a RoboDex world rollout dataset "
            "with object-only contact_target_finger arrays"
        )
    dataset_class = RoboDexWorldRolloutDataset
    train_dataset = dataset_class(
        args.packed_root,
        max_samples=args.max_samples,
        include_contact_fields=True,
        include_debug_fields=include_debug_fields,
        split="train",
        segmentation_cache_root=args.segmentation_cache_root,
    )
    val_dataset = dataset_class(
        args.packed_root,
        max_samples=args.max_samples,
        include_contact_fields=True,
        include_debug_fields=include_debug_fields,
        split="val",
        segmentation_cache_root=args.segmentation_cache_root,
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

    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    backbone = GraspGeneratorModel(
        posterior_conditioning=posterior_conditioning,
        posterior_points_source=posterior_points_source_from_checkpoint(checkpoint),
    ).to(device)
    _load_backbone_checkpoint(backbone, checkpoint, weights=str(args.weights))
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad_(False)

    head = ContactMapHead(
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
    ).to(device)
    if distributed:
        head = DDP(
            head,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    amp_dtype, use_amp, use_scaler = _resolve_amp(str(args.amp_dtype), device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    if rank == 0:
        _write_json(
            run_dir / "args.json",
            {
                **vars(args),
                "normalization": train_dataset.normalizer.config(),
                "partial_points_source": partial_points_source,
                "point_translation_normalization": point_translation_normalization,
                "contact_point_source": "gt_object_partial_points_world",
                "contact_target_field": "contact_target_finger",
                "contact_distance_field": "contact_distance_finger_m",
                "contact_label_field": "contact_finger",
                "distributed": distributed,
                "rank": rank,
                "world_size": world_size,
                "amp_dtype": str(args.amp_dtype),
            },
        )
    _barrier(device)

    best_metric = -float("inf")
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    best_epoch = 0
    history: list[dict[str, Any]] = []
    for epoch in tqdm(range(1, int(args.epochs) + 1), desc="epochs", disable=rank != 0):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        train_metrics = _run_epoch(
            backbone=backbone,
            head=head,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            train=True,
            positive_weight_alpha=float(args.positive_weight_alpha),
            mse_weight=float(args.mse_weight),
            binary_weight=float(args.binary_weight),
            finger_weight=float(args.finger_weight),
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=scaler,
            distributed=distributed,
            no_progress=bool(args.no_progress) or rank != 0,
            desc="train",
            point_translation_normalization=point_translation_normalization,
            partial_points_source=partial_points_source,
        )
        _barrier(device)
        val_metrics = _run_epoch(
            backbone=backbone,
            head=head,
            loader=val_loader,
            optimizer=None,
            device=device,
            train=False,
            positive_weight_alpha=float(args.positive_weight_alpha),
            mse_weight=float(args.mse_weight),
            binary_weight=float(args.binary_weight),
            finger_weight=float(args.finger_weight),
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=None,
            distributed=distributed,
            no_progress=bool(args.no_progress) or rank != 0,
            desc="val",
            point_translation_normalization=point_translation_normalization,
            partial_points_source=partial_points_source,
        )
        metrics = {
            "epoch": int(epoch),
            **train_metrics,
            **val_metrics,
        }
        history.append(metrics)
        if rank == 0:
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(_json_safe(metrics), sort_keys=True) + "\n")
            _write_json(run_dir / "metrics.json", {"history": history})
            checkpoint_payload = _make_checkpoint(
                head=_unwrap_head(head),
                optimizer=optimizer,
                args=args,
                epoch=epoch,
                metrics=metrics,
                normalization=train_dataset.metadata["normalization"],
                target_normalization=checkpoint.get("target_normalization"),
                posterior_conditioning=posterior_conditioning,
                point_translation_normalization=point_translation_normalization,
                partial_points_source=partial_points_source,
                coordinate_contract=train_dataset.metadata.get("coordinate_contract"),
            )
            torch.save(checkpoint_payload, latest_path)
            selection = (
                float(metrics["val_heatmap_correlation"])
                + float(metrics["val_topk_recall"])
                + float(metrics["val_finger_accuracy"])
            )
            if selection > best_metric:
                best_metric = selection
                best_epoch = epoch
                torch.save(checkpoint_payload, best_path)
            if args.save_every > 0 and epoch % int(args.save_every) == 0:
                torch.save(checkpoint_payload, run_dir / f"epoch_{epoch:04d}.pt")
        _barrier(device)

    summary = {
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "best_checkpoint_path": best_path.as_posix(),
        "latest_checkpoint_path": latest_path.as_posix(),
        "best_metric_name": (
            "val_heatmap_correlation + val_topk_recall + val_finger_accuracy"
        ),
        "best_selection_score": best_metric,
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
    backbone: GraspGeneratorModel,
    head: ContactMapHead | DDP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    positive_weight_alpha: float,
    mse_weight: float,
    binary_weight: float,
    finger_weight: float,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None,
    distributed: bool,
    no_progress: bool,
    desc: str,
    point_translation_normalization: str,
    partial_points_source: str,
) -> dict[str, float]:
    head.train(train)
    stats = MetricAccumulator()
    iterator = tqdm(loader, desc=desc, unit="batch", disable=no_progress)
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in iterator:
            if point_translation_normalization != "none":
                apply_point_translation_normalization(
                    batch,
                    args=argparse.Namespace(
                        point_translation_normalization=point_translation_normalization,
                    ),
                )
            contact_points = batch.get("gt_object_partial_points_world")
            if not isinstance(contact_points, torch.Tensor):
                raise KeyError(
                    "contact-head training requires gt_object_partial_points_world"
                )
            contact_points = contact_points.to(device, non_blocking=True)
            backbone_points = (
                batch["partial_points"].to(device, non_blocking=True)
                if partial_points_source == "segmentation_cache"
                else contact_points
            )
            target = batch.get("contact_target_finger")
            if not isinstance(target, torch.Tensor):
                raise KeyError(
                    "contact-head training requires contact_target_finger; run "
                    "augment_finger_contact_maps.py with --overwrite"
                )
            target = target.to(device, non_blocking=True)
            distance = batch.get("contact_distance_finger_m")
            if isinstance(distance, torch.Tensor):
                distance = distance.to(device, non_blocking=True)
            if target.shape != contact_points.shape[:2]:
                raise ValueError(
                    "object-only contact supervision shape mismatch: "
                    f"points={tuple(contact_points.shape)}, target={tuple(target.shape)}"
                )
            finger_labels = batch.get("contact_finger")
            binary_target = batch.get("contact_binary_finger")
            if not isinstance(binary_target, torch.Tensor):
                raise KeyError("contact-head training requires contact_binary_finger")
            if not isinstance(finger_labels, torch.Tensor):
                raise KeyError("contact-head training requires contact_finger")
            binary_target = binary_target.to(device, non_blocking=True)
            finger_labels = finger_labels.to(device, non_blocking=True)
            if binary_target.shape != target.shape:
                raise ValueError(
                    "contact_binary_finger must align with object-only targets: "
                    f"binary={tuple(binary_target.shape)}, target={tuple(target.shape)}"
                )
            if finger_labels.shape != target.shape:
                raise ValueError(
                    "contact_finger must align with object-only targets: "
                    f"labels={tuple(finger_labels.shape)}, target={tuple(target.shape)}"
                )
            if bool(((finger_labels < 0) | (finger_labels > 5)).any()):
                raise ValueError("contact_finger labels must be in [0, 5]")
            if not torch.equal(finger_labels > 0, binary_target > 0.5):
                raise ValueError("contact binary mask and finger labels disagree")
            with torch.no_grad():
                with _autocast_context(device=device, dtype=amp_dtype, enabled=use_amp):
                    encoded = backbone.encoder(backbone_points)
                    prior = backbone.prior_encoder(
                        partial_feature=encoded.latent_input,
                        sample_latent=False,
                    )
            with _autocast_context(device=device, dtype=amp_dtype, enabled=use_amp):
                output = head(
                    points=contact_points,
                    condition_feature=encoded.latent_input,
                    prior_mu=prior.mu,
                )
                weights = 1.0 + float(positive_weight_alpha) * target
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    output.logits,
                    target,
                    weight=weights,
                )
                mse = torch.mean(weights * torch.square(output.scores - target))
                binary_weights = 1.0 + float(positive_weight_alpha) * binary_target
                binary_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    output.binary_logits,
                    binary_target,
                    weight=binary_weights,
                )
                active = finger_labels > 0
                if bool(active.any()):
                    finger_ce = torch.nn.functional.cross_entropy(
                        output.finger_logits[active],
                        finger_labels[active] - 1,
                    )
                else:
                    finger_ce = output.finger_logits.sum() * 0.0
                loss = (
                    bce
                    + float(mse_weight) * mse
                    + float(binary_weight) * binary_bce
                    + float(finger_weight) * finger_ce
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
            batch_size = int(contact_points.shape[0])
            stats.update("loss", loss, weight=batch_size)
            stats.update("bce", bce, weight=batch_size)
            stats.update("mse", mse, weight=batch_size)
            stats.update("binary_bce", binary_bce, weight=batch_size)
            stats.update("finger_ce", finger_ce, weight=batch_size)
            binary_metrics = _binary_metrics(output.binary.detach(), binary_target.detach())
            for name, value in binary_metrics.items():
                stats.update(name, value, weight=batch_size)
            stats.update(
                "finger_accuracy",
                _finger_accuracy(output.finger_labels.detach(), finger_labels.detach()),
                weight=batch_size,
            )
            stats.update("heatmap_correlation", _batch_correlations(output.scores.detach(), target.detach()).mean(), weight=batch_size)
            stats.update("topk_recall", _batch_topk_recall(output.scores.detach(), target.detach()).mean(), weight=batch_size)
            if isinstance(distance, torch.Tensor):
                stats.update("topk_distance_m", _batch_topk_distance(output.scores.detach(), distance.detach()).mean(), weight=batch_size)
            iterator.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", batch=batch_size)
    stats.reduce(device=device, distributed=distributed)
    return stats.metrics(prefix="train" if train else "val")


def _batch_correlations(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    scores = scores.float()
    target = target.float()
    scores_centered = scores - scores.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    numerator = torch.sum(scores_centered * target_centered, dim=1)
    denominator = torch.sqrt(
        torch.clamp(torch.sum(scores_centered.square(), dim=1), min=1e-12)
        * torch.clamp(torch.sum(target_centered.square(), dim=1), min=1e-12)
    )
    return numerator / denominator


def _batch_topk_recall(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    point_count = int(scores.shape[1])
    k = max(1, int(round(point_count * 0.05)))
    labels = target > 0.5
    topk = torch.topk(scores, k=k, dim=1).indices
    selected = torch.gather(labels, dim=1, index=topk)
    positives = torch.clamp(labels.sum(dim=1), min=1)
    recall = selected.sum(dim=1).float() / positives.float()
    return recall


def _batch_topk_distance(scores: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    point_count = int(scores.shape[1])
    k = max(1, int(round(point_count * 0.05)))
    topk = torch.topk(scores, k=k, dim=1).indices
    selected = torch.gather(distance, dim=1, index=topk)
    return selected.mean(dim=1)


def _binary_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    predicted = prediction.bool()
    expected = target > 0.5
    true_positive = (predicted & expected).sum().float()
    predicted_positive = predicted.sum().clamp(min=1).float()
    expected_positive = expected.sum().clamp(min=1).float()
    union = (predicted | expected).sum().clamp(min=1).float()
    return {
        "binary_precision": true_positive / predicted_positive,
        "binary_recall": true_positive / expected_positive,
        "binary_iou": true_positive / union,
    }


def _finger_accuracy(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    active = target > 0
    if not bool(active.any()):
        return prediction.new_tensor(0.0, dtype=torch.float32)
    return (prediction[active] == target[active]).float().mean()


def _load_backbone_checkpoint(
    model: GraspGeneratorModel,
    checkpoint: dict[str, Any],
    *,
    weights: str,
) -> None:
    if weights == "ema" and "ema_state_dict" in checkpoint:
        state = dict(checkpoint["model_state_dict"])
        state.update(dict(checkpoint["ema_state_dict"]["shadow"]))
        model.load_state_dict(state)
        return
    model.load_state_dict(checkpoint["model_state_dict"])


def _resolve_posterior_conditioning(checkpoint: dict[str, Any], *, requested: str) -> str:
    if requested != "auto":
        return requested
    checkpoint_args = checkpoint.get("args", {})
    if isinstance(checkpoint_args, dict):
        value = checkpoint_args.get("posterior_conditioning", "target_film")
        if value in ("target_film", "full_feature_only"):
            return str(value)
    return "target_film"


def _resolve_point_translation_normalization(checkpoint: dict[str, Any], *, requested: str) -> str:
    allowed = {"none", "object_partial_bbox"}
    if requested != "auto":
        if requested not in allowed:
            raise ValueError(
                "point_translation_normalization must be auto, none, or object_partial_bbox"
            )
        return requested
    args = checkpoint.get("args", {})
    if isinstance(args, dict):
        value = args.get("point_translation_normalization")
        if value in allowed:
            return str(value)
    return "none"


def _make_checkpoint(
    *,
    head: ContactMapHead,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, Any],
    normalization: dict[str, float],
    target_normalization: dict[str, Any] | None,
    posterior_conditioning: str,
    partial_points_source: str,
    point_translation_normalization: str,
    coordinate_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    stored_args = dict(vars(args))
    stored_args["partial_points_source"] = str(partial_points_source)
    stored_args["point_translation_normalization"] = str(point_translation_normalization)
    pointcloud_view = "fused" if is_robodex_world_rollout_dataset(args.packed_root) else None
    payload = {
        "contact_head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": stored_args,
        "normalization": normalization,
        "epoch": epoch,
        "metrics": metrics,
        "model_class": "grasp_generator.models.ContactMapHead",
        "backbone_checkpoint": args.backbone_checkpoint.as_posix(),
        "backbone_class": "grasp_generator.models.GraspGeneratorModel",
        "posterior_conditioning": posterior_conditioning,
        "partial_points_source": str(partial_points_source),
        "point_translation_normalization": str(point_translation_normalization),
        "coordinate_contract": coordinate_contract,
        "pointcloud_view": pointcloud_view,
        "contact_contract": {
            "version": 2,
            "point_source": "gt_object_partial_points_world",
            "soft_target": "contact_target_finger",
            "distance_m": "contact_distance_finger_m",
            "binary_target": "contact_binary_finger",
            "finger_label": "contact_finger (0=none, 1=thumb, 2=index, 3=middle, 4=ring, 5=pinky)",
            "output": {
                "scores": "single-channel any-finger soft contact heatmap",
                "binary": "single-channel binary contact mask",
                "finger_labels": "0=none, 1=thumb, 2=index, 3=middle, 4=ring, 5=pinky",
            },
        },
        "contact_head_config": {
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "num_fingers": 5,
            "binary_threshold": 0.5,
        },
    }
    if isinstance(target_normalization, dict):
        payload["target_normalization"] = target_normalization
    return payload


class MetricAccumulator:
    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}

    def update(self, name: str, value: torch.Tensor | float, *, weight: int | float = 1.0) -> None:
        if isinstance(value, torch.Tensor):
            scalar = float(value.detach().cpu())
        else:
            scalar = float(value)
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


def _unwrap_head(head: ContactMapHead | DDP) -> ContactMapHead:
    return head.module if isinstance(head, DDP) else head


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
    if not args.backbone_checkpoint.is_file():
        raise FileNotFoundError(f"--backbone-checkpoint does not exist: {args.backbone_checkpoint}")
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
    if args.positive_weight_alpha < 0.0:
        raise ValueError("--positive-weight-alpha must be non-negative")
    if args.mse_weight < 0.0:
        raise ValueError("--mse-weight must be non-negative")
    if args.binary_weight < 0.0:
        raise ValueError("--binary-weight must be non-negative")
    if args.finger_weight < 0.0:
        raise ValueError("--finger-weight must be non-negative")
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be positive")
    if args.amp_dtype not in ("bf16", "fp16", "none"):
        raise ValueError("--amp-dtype must be bf16, fp16, or none")


if __name__ == "__main__":
    main()
