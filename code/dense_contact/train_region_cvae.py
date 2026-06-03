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

from utils.common import binary_auprc, topk_recall
from utils.datasets import (
    GrabContactRegionSetDataset,
    collate_grab_contact_region_set_batch,
    make_contact_dataset,
)
from utils.models import RegionConditionedAffordanceCVAE
from utils.training import (
    ScoreDiagnostics,
    compute_region_cvae_loss,
    empty_score_diagnostics,
    posterior_prior_score_abs_diff,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a region-conditioned affordance CVAE.")
    parser.add_argument("--grab-root", type=Path, default=Path("data/contactmap/GRAB/data_extract"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/dense_contact/train_region_cvae"),
    )
    parser.add_argument(
        "--region-cache-dir",
        type=Path,
        default=Path("outputs/dense_contact/cache/grab_region_sets"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--object-point-count", type=int, default=2048)
    parser.add_argument("--region-point-count", type=int, default=256)
    parser.add_argument("--query-point-count", type=int, default=2048)
    parser.add_argument("--positive-query-ratio", type=float, default=0.5)
    parser.add_argument("--max-regions-per-sample", type=int, default=8)
    parser.add_argument("--topk-ratio", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-region-vertices", type=int, default=8)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--local-feature-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1e-3)
    parser.add_argument(
        "--train-latent-mode",
        choices=("sample", "mean"),
        default="sample",
        help=(
            "Use stochastic posterior samples during training, or deterministic "
            "posterior means for overfit diagnostics."
        ),
    )
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--positive-weight", type=float, default=2.0)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--split-mode",
        choices=("random-sample", "leave-object-out"),
        default="leave-object-out",
    )
    parser.add_argument("--max-val-samples-eval", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--sample-indices",
        type=str,
        default=None,
        help=(
            "Comma-separated dataset indices used for both train and validation; "
            "intended for single-sample overfit diagnostics."
        ),
    )
    parser.add_argument("--topk-min-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)

    sample_dataset = make_contact_dataset(args.grab_root)
    fixed_sample_indices = _parse_sample_indices(args.sample_indices)
    if fixed_sample_indices is None:
        train_indices, val_indices = _split_indices(sample_dataset, args=args)
    else:
        _validate_sample_indices(fixed_sample_indices, dataset_size=len(sample_dataset))
        train_indices = fixed_sample_indices
        val_indices = list(fixed_sample_indices)
    if args.max_train_samples is not None:
        if args.max_train_samples <= 0:
            raise ValueError("max_train_samples must be positive when provided")
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples is not None:
        if args.max_val_samples <= 0:
            raise ValueError("max_val_samples must be positive when provided")
        val_indices = val_indices[: args.max_val_samples]
    if not train_indices:
        raise RuntimeError("Training split is empty after max_train_samples")
    if not val_indices:
        raise RuntimeError("Validation split is empty after max_val_samples")
    train_dataset = _make_region_dataset(args, train_indices, seed=args.seed)
    val_seed = args.seed if fixed_sample_indices is not None else args.seed + 10_000
    val_dataset = _make_region_dataset(args, val_indices, seed=val_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_grab_contact_region_set_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_grab_contact_region_set_batch,
        drop_last=False,
    )

    model = RegionConditionedAffordanceCVAE(
        point_dim=6,
        feature_dim=args.feature_dim,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        local_feature_dim=args.local_feature_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    run_dir = _make_run_dir(args.output_root)
    run_dir.mkdir(parents=True, exist_ok=False)
    latest_checkpoint_path = run_dir / "latest.pt"
    best_checkpoint_path = run_dir / "best.pt"
    best_metric_name = "val_topk_recall"
    best_metric_value = float("-inf")
    best_epoch = 0

    history: list[dict[str, Any]] = []
    for epoch in tqdm(range(args.epochs), desc="epochs"):
        train_metrics = _train_one_epoch(model, train_loader, optimizer, args=args, device=device)
        val_metrics = _evaluate(model, val_loader, args=args, device=device)
        row = {"epoch": epoch + 1, **train_metrics, **val_metrics}
        history.append(row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        checkpoint = _make_checkpoint(
            model,
            optimizer,
            args=args,
            epoch=epoch + 1,
            metrics=row,
        )
        torch.save(checkpoint, latest_checkpoint_path)
        metric_value = float(row[best_metric_name])
        if metric_value > best_metric_value:
            best_metric_value = metric_value
            best_epoch = epoch + 1
            torch.save(checkpoint, best_checkpoint_path)

    summary = {
        "run_dir": str(run_dir),
        "latest_checkpoint_path": str(latest_checkpoint_path),
        "best_checkpoint_path": str(best_checkpoint_path),
        "best_metric_name": best_metric_name,
        "best_metric_value": best_metric_value,
        "best_epoch": best_epoch,
        "train_sample_count": len(train_indices),
        "val_sample_count": len(val_indices),
        "train_region_set_count": len(train_dataset),
        "val_region_set_count": len(val_dataset),
        "history": history,
        "final": history[-1] if history else {},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _make_region_dataset(
    args: argparse.Namespace,
    sample_indices: list[int],
    *,
    seed: int,
) -> GrabContactRegionSetDataset:
    return GrabContactRegionSetDataset(
        str(args.grab_root),
        sample_indices=sample_indices,
        topk_ratio=args.topk_ratio,
        threshold=args.threshold,
        min_region_vertices=args.min_region_vertices,
        max_regions_per_sample=args.max_regions_per_sample,
        object_point_count=args.object_point_count,
        region_point_count=args.region_point_count,
        query_point_count=args.query_point_count,
        positive_query_ratio=args.positive_query_ratio,
        region_cache_dir=args.region_cache_dir,
        seed=seed,
    )


def _make_checkpoint(
    model: RegionConditionedAffordanceCVAE,
    optimizer: torch.optim.Optimizer,
    *,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "metrics": metrics,
    }


def _train_one_epoch(
    model: RegionConditionedAffordanceCVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    losses: list[float] = []
    affordance_losses: list[float] = []
    dice_losses: list[float] = []
    kl_losses: list[float] = []
    ranking_losses: list[float] = []
    score_stats = ScoreDiagnostics()
    for batch in tqdm(loader, desc="train", leave=False):
        output = model(
            batch["object_points"].to(device),
            batch["object_normals"].to(device),
            batch["region_points"].to(device),
            batch["region_normals"].to(device),
            batch["region_mask"].to(device),
            batch["query_points"].to(device),
            batch["query_normals"].to(device),
            sample_latent=args.train_latent_mode == "sample",
            use_posterior=True,
        )
        query_targets = batch["query_targets"].to(device)
        loss = compute_region_cvae_loss(
            output,
            query_targets,
            kl_weight=args.kl_weight,
            dice_weight=args.dice_weight,
            positive_weight=args.positive_weight,
            ranking_weight=args.ranking_weight,
            ranking_margin=args.ranking_margin,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()
        losses.append(float(loss.total.detach().cpu()))
        affordance_losses.append(float(loss.affordance.detach().cpu()))
        dice_losses.append(float(loss.dice.detach().cpu()))
        kl_losses.append(float(loss.kl.detach().cpu()))
        ranking_losses.append(float(loss.ranking.detach().cpu()))
        score_stats.update(output.query_logits, query_targets)
    return {
        "train_loss": _mean_or_zero(losses),
        "train_affordance_loss": _mean_or_zero(affordance_losses),
        "train_dice_loss": _mean_or_zero(dice_losses),
        "train_kl_loss": _mean_or_zero(kl_losses),
        "train_ranking_loss": _mean_or_zero(ranking_losses),
        **score_stats.metrics(prefix="train"),
    }


@torch.no_grad()
def _evaluate(
    model: RegionConditionedAffordanceCVAE,
    loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    affordance_losses: list[float] = []
    dice_losses: list[float] = []
    kl_losses: list[float] = []
    ranking_losses: list[float] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    posterior_score_stats = ScoreDiagnostics()
    prior_score_stats = ScoreDiagnostics()
    posterior_prior_abs_diffs: list[float] = []
    max_batches = None
    if args.max_val_samples_eval is not None:
        max_batches = max(1, int(np.ceil(args.max_val_samples_eval / args.batch_size)))
    for step, batch in enumerate(tqdm(loader, desc="validation", leave=False)):
        if max_batches is not None and step >= max_batches:
            break
        object_points = batch["object_points"].to(device)
        object_normals = batch["object_normals"].to(device)
        region_points = batch["region_points"].to(device)
        region_normals = batch["region_normals"].to(device)
        region_mask = batch["region_mask"].to(device)
        query_points = batch["query_points"].to(device)
        query_normals = batch["query_normals"].to(device)
        query_targets = batch["query_targets"].to(device)
        output = model(
            object_points,
            object_normals,
            region_points,
            region_normals,
            region_mask,
            query_points,
            query_normals,
            sample_latent=False,
            use_posterior=True,
        )
        prior_output = model(
            object_points,
            object_normals,
            region_points,
            region_normals,
            region_mask,
            query_points,
            query_normals,
            sample_latent=False,
            use_posterior=False,
        )
        loss = compute_region_cvae_loss(
            output,
            query_targets,
            kl_weight=args.kl_weight,
            dice_weight=args.dice_weight,
            positive_weight=args.positive_weight,
            ranking_weight=args.ranking_weight,
            ranking_margin=args.ranking_margin,
        )
        losses.append(float(loss.total.detach().cpu()))
        affordance_losses.append(float(loss.affordance.detach().cpu()))
        dice_losses.append(float(loss.dice.detach().cpu()))
        kl_losses.append(float(loss.kl.detach().cpu()))
        ranking_losses.append(float(loss.ranking.detach().cpu()))
        labels.append((batch["query_targets"].detach().cpu().numpy() > 0.0).astype(np.float32).reshape(-1))
        scores.append(torch.sigmoid(output.query_logits).detach().cpu().numpy().astype(np.float32).reshape(-1))
        posterior_score_stats.update(output.query_logits, query_targets)
        prior_score_stats.update(prior_output.query_logits, query_targets)
        posterior_prior_abs_diffs.append(
            posterior_prior_score_abs_diff(output.query_logits, prior_output.query_logits)
        )

    if not losses:
        return {
            "val_loss": 0.0,
            "val_affordance_loss": 0.0,
            "val_dice_loss": 0.0,
            "val_kl_loss": 0.0,
            "val_ranking_loss": 0.0,
            "val_auprc": 0.0,
            "val_topk_recall": 0.0,
            **empty_score_diagnostics(prefix="val_posterior"),
            **empty_score_diagnostics(prefix="val_prior"),
            "val_posterior_prior_score_abs_diff": 0.0,
        }
    label_array = np.concatenate(labels)
    score_array = np.concatenate(scores)
    k = max(args.topk_min_count, int(round(args.topk_ratio * score_array.shape[0])))
    return {
        "val_loss": _mean_or_zero(losses),
        "val_affordance_loss": _mean_or_zero(affordance_losses),
        "val_dice_loss": _mean_or_zero(dice_losses),
        "val_kl_loss": _mean_or_zero(kl_losses),
        "val_ranking_loss": _mean_or_zero(ranking_losses),
        "val_auprc": binary_auprc(label_array, score_array),
        "val_topk_recall": topk_recall(label_array, score_array, k=k),
        **posterior_score_stats.metrics(prefix="val_posterior"),
        **prior_score_stats.metrics(prefix="val_prior"),
        "val_posterior_prior_score_abs_diff": _mean_or_zero(posterior_prior_abs_diffs),
    }


def _split_indices(
    dataset,
    *,
    args: argparse.Namespace,
) -> tuple[list[int], list[int]]:
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    sample_indices = list(range(len(dataset)))
    rng = np.random.default_rng(args.seed)
    if args.split_mode == "random-sample":
        rng.shuffle(sample_indices)
        val_count = max(1, int(round(len(sample_indices) * args.val_fraction)))
        val_indices = sample_indices[:val_count]
        train_indices = sample_indices[val_count:]
    else:
        object_to_indices: dict[str, list[int]] = {}
        for index in sample_indices:
            object_to_indices.setdefault(dataset.object_id(index), []).append(index)
        object_ids = sorted(object_to_indices)
        rng.shuffle(object_ids)
        val_object_count = max(1, int(round(len(object_ids) * args.val_fraction)))
        val_objects = set(object_ids[:val_object_count])
        val_indices = [index for index in sample_indices if dataset.object_id(index) in val_objects]
        train_indices = [index for index in sample_indices if dataset.object_id(index) not in val_objects]
    if not train_indices:
        raise RuntimeError("Training split is empty")
    if not val_indices:
        raise RuntimeError("Validation split is empty")
    return train_indices, val_indices


def _parse_sample_indices(sample_indices_arg: str | None) -> list[int] | None:
    if sample_indices_arg is None:
        return None
    raw_items = [item.strip() for item in sample_indices_arg.split(",")]
    if not raw_items or any(item == "" for item in raw_items):
        raise ValueError("sample_indices must be a comma-separated list of integers")
    sample_indices = [int(item) for item in raw_items]
    if not sample_indices:
        raise ValueError("sample_indices must not be empty")
    return sample_indices


def _validate_sample_indices(sample_indices: list[int], *, dataset_size: int) -> None:
    invalid = [index for index in sample_indices if index < 0 or index >= dataset_size]
    if invalid:
        raise ValueError(
            "sample_indices contains out-of-range values "
            f"{invalid}; dataset_size={dataset_size}"
        )


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _make_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / timestamp


def _mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


if __name__ == "__main__":
    main()
