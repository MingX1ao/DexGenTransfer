from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.models import ContactMapHead, GraspGeneratorModel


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
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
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
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    train_contact_head(build_arg_parser().parse_args())


def train_contact_head(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = _resolve_device(str(args.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    run_id, run_dir = _make_run_dir(args.output_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    train_dataset = PackedDexGraspNetManoDataset(
        args.packed_root,
        max_samples=args.max_samples,
        include_contact_fields=True,
        split="train",
    )
    val_dataset = PackedDexGraspNetManoDataset(
        args.packed_root,
        max_samples=args.max_samples,
        include_contact_fields=True,
        split="val",
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    checkpoint = torch.load(args.backbone_checkpoint, map_location=device, weights_only=False)
    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    backbone = GraspGeneratorModel(posterior_conditioning=posterior_conditioning).to(device)
    _load_backbone_checkpoint(backbone, checkpoint, weights=str(args.weights))
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad_(False)

    head = ContactMapHead(
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )

    best_metric = -float("inf")
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    history: list[dict[str, float]] = []
    for epoch in range(1, int(args.epochs) + 1):
        train_metrics = _run_epoch(
            backbone=backbone,
            head=head,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            train=True,
            positive_weight_alpha=float(args.positive_weight_alpha),
            mse_weight=float(args.mse_weight),
            no_progress=bool(args.no_progress),
            desc=f"train {epoch}",
        )
        val_metrics = _run_epoch(
            backbone=backbone,
            head=head,
            loader=val_loader,
            optimizer=None,
            device=device,
            train=False,
            positive_weight_alpha=float(args.positive_weight_alpha),
            mse_weight=float(args.mse_weight),
            no_progress=bool(args.no_progress),
            desc=f"val {epoch}",
        )
        metrics = {
            "epoch": float(epoch),
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(metrics)
        _write_json(run_dir / "metrics.json", {"history": history})
        checkpoint_payload = _make_checkpoint(
            head=head,
            optimizer=optimizer,
            args=args,
            epoch=epoch,
            metrics=metrics,
            normalization=train_dataset.metadata["normalization"],
            posterior_conditioning=posterior_conditioning,
        )
        torch.save(checkpoint_payload, latest_path)
        selection = float(val_metrics["heatmap_correlation"]) + float(val_metrics["topk_recall"])
        if selection > best_metric:
            best_metric = selection
            torch.save(checkpoint_payload, best_path)
        if args.save_every > 0 and epoch % int(args.save_every) == 0:
            torch.save(checkpoint_payload, run_dir / f"epoch_{epoch:04d}.pt")

    summary = {
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "best_checkpoint_path": best_path.as_posix(),
        "latest_checkpoint_path": latest_path.as_posix(),
        "best_selection_score": best_metric,
        "final_metrics": history[-1] if history else {},
    }
    _write_json(run_dir / "summary.json", summary)
    return summary


def _run_epoch(
    *,
    backbone: GraspGeneratorModel,
    head: ContactMapHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    positive_weight_alpha: float,
    mse_weight: float,
    no_progress: bool,
    desc: str,
) -> dict[str, float]:
    head.train(train)
    losses: list[float] = []
    bce_losses: list[float] = []
    mse_losses: list[float] = []
    correlations: list[float] = []
    topk_recalls: list[float] = []
    topk_distance_means: list[float] = []
    iterator = tqdm(loader, desc=desc, unit="batch", disable=no_progress)
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in iterator:
            partial_points = batch["partial_points"].to(device, non_blocking=True)
            target = batch["contact_target"].to(device, non_blocking=True)
            distance = batch.get("contact_distance_m")
            if isinstance(distance, torch.Tensor):
                distance = distance.to(device, non_blocking=True)
            with torch.no_grad():
                encoded = backbone.encoder(partial_points)
                prior = backbone.prior_encoder(
                    partial_feature=encoded.latent_input,
                    sample_latent=False,
                )
            output = head(
                points=partial_points,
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
            loss = bce + float(mse_weight) * mse
            if train:
                if optimizer is None:
                    raise RuntimeError("optimizer is required for training")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_size = int(partial_points.shape[0])
            losses.append(float(loss.detach().cpu()))
            bce_losses.append(float(bce.detach().cpu()))
            mse_losses.append(float(mse.detach().cpu()))
            correlations.extend(_batch_correlations(output.scores.detach(), target.detach()))
            topk_recalls.extend(_batch_topk_recall(output.scores.detach(), target.detach()))
            if isinstance(distance, torch.Tensor):
                topk_distance_means.extend(_batch_topk_distance(output.scores.detach(), distance.detach()))
            iterator.set_postfix(loss=f"{losses[-1]:.4f}", batch=batch_size)
    return {
        "loss": _mean_or_zero(losses),
        "bce": _mean_or_zero(bce_losses),
        "mse": _mean_or_zero(mse_losses),
        "heatmap_correlation": _mean_or_zero(correlations),
        "topk_recall": _mean_or_zero(topk_recalls),
        "topk_distance_m": _mean_or_zero(topk_distance_means),
    }


def _batch_correlations(scores: torch.Tensor, target: torch.Tensor) -> list[float]:
    scores = scores.float()
    target = target.float()
    scores_centered = scores - scores.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    numerator = torch.sum(scores_centered * target_centered, dim=1)
    denominator = torch.sqrt(
        torch.clamp(torch.sum(scores_centered.square(), dim=1), min=1e-12)
        * torch.clamp(torch.sum(target_centered.square(), dim=1), min=1e-12)
    )
    return (numerator / denominator).detach().cpu().tolist()


def _batch_topk_recall(scores: torch.Tensor, target: torch.Tensor) -> list[float]:
    point_count = int(scores.shape[1])
    k = max(1, int(round(point_count * 0.05)))
    labels = target > 0.5
    topk = torch.topk(scores, k=k, dim=1).indices
    selected = torch.gather(labels, dim=1, index=topk)
    positives = torch.clamp(labels.sum(dim=1), min=1)
    recall = selected.sum(dim=1).float() / positives.float()
    return recall.detach().cpu().tolist()


def _batch_topk_distance(scores: torch.Tensor, distance: torch.Tensor) -> list[float]:
    point_count = int(scores.shape[1])
    k = max(1, int(round(point_count * 0.05)))
    topk = torch.topk(scores, k=k, dim=1).indices
    selected = torch.gather(distance, dim=1, index=topk)
    return selected.mean(dim=1).detach().cpu().tolist()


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


def _make_checkpoint(
    *,
    head: ContactMapHead,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, Any],
    normalization: dict[str, float],
    posterior_conditioning: str,
) -> dict[str, Any]:
    return {
        "contact_head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "normalization": normalization,
        "epoch": epoch,
        "metrics": metrics,
        "model_class": "grasp_generator.models.ContactMapHead",
        "backbone_checkpoint": args.backbone_checkpoint.as_posix(),
        "backbone_class": "grasp_generator.models.GraspGeneratorModel",
        "posterior_conditioning": posterior_conditioning,
        "contact_head_config": {
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
        },
    }


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _make_run_dir(output_root: Path, run_id: str | None) -> tuple[str, Path]:
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_id, output_root / run_id


def _mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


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
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")


if __name__ == "__main__":
    main()
