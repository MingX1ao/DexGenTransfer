from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from utils.common import binary_auprc, topk_recall
from utils.datasets import (
    CONTACT_CVAE_TARGET_MODES,
    ContactCVAEDataset,
    collate_contact_cvae_batch,
    make_contact_dataset,
)
from utils.models import ContactCVAEPointNet
from utils.training import ScoreDiagnostics, compute_contact_cvae_loss, empty_score_diagnostics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Contact2Grasp-style ContactCVAE.")
    parser.add_argument(
        "--contact-root",
        "--grab-root",
        dest="contact_root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/dense_contact/train_contact_cvae"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--point-count", type=int, default=2048)
    parser.add_argument("--positive-point-ratio", type=float, default=0.0)
    parser.add_argument(
        "--target-mode",
        choices=CONTACT_CVAE_TARGET_MODES,
        default="soft-frequency",
        help=(
            "Contact target used by the loss: raw soft frequency, any positive "
            "contact as 1."
        ),
    )
    parser.add_argument("--local-feature-dim", type=int, default=64)
    parser.add_argument("--global-feature-dim", type=int, default=1024)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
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
    parser.add_argument("--positive-weight", type=float, default=1.0)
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
        "--cache-dataset-device",
        choices=("none", "cpu", "cuda"),
        default="none",
        help=(
            "Preload sampled ContactCVAE tensors once before training. Use cuda "
            "to keep the sampled train/validation tensors on the training GPU."
        ),
    )
    parser.add_argument(
        "--sample-indices",
        type=str,
        default=None,
        help=(
            "Comma-separated dataset indices used for both train and validation; "
            "intended for single-sample overfit diagnostics."
        ),
    )
    parser.add_argument("--topk-ratio", type=float, default=0.05)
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

    sample_dataset = make_contact_dataset(args.contact_root)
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

    train_dataset = _make_contact_cvae_dataset(args, train_indices, seed=args.seed)
    val_seed = args.seed if fixed_sample_indices is not None else args.seed + 10_000
    val_dataset = _make_contact_cvae_dataset(args, val_indices, seed=val_seed)
    train_dataset = _maybe_cache_contact_cvae_dataset(
        train_dataset,
        split_name="train",
        args=args,
        device=device,
    )
    val_dataset = _maybe_cache_contact_cvae_dataset(
        val_dataset,
        split_name="validation",
        args=args,
        device=device,
    )
    loader_num_workers = 0 if args.cache_dataset_device == "cuda" else args.num_workers
    loader_pin_memory = device.type == "cuda" and args.cache_dataset_device != "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=loader_num_workers,
        pin_memory=loader_pin_memory,
        persistent_workers=loader_num_workers > 0,
        collate_fn=collate_contact_cvae_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=loader_pin_memory,
        persistent_workers=loader_num_workers > 0,
        collate_fn=collate_contact_cvae_batch,
        drop_last=False,
    )

    model = ContactCVAEPointNet(
        local_feature_dim=args.local_feature_dim,
        global_feature_dim=args.global_feature_dim,
        latent_dim=args.latent_dim,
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
        "history": history,
        "final": history[-1] if history else {},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _make_contact_cvae_dataset(
    args: argparse.Namespace,
    sample_indices: list[int],
    *,
    seed: int,
) -> ContactCVAEDataset:
    return ContactCVAEDataset(
        str(args.contact_root),
        sample_indices=sample_indices,
        point_count=args.point_count,
        positive_point_ratio=args.positive_point_ratio,
        target_mode=args.target_mode,
        seed=seed,
    )


def _maybe_cache_contact_cvae_dataset(
    dataset: Dataset[dict[str, Any]],
    *,
    split_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dataset[dict[str, Any]]:
    if args.cache_dataset_device == "none":
        return dataset
    if args.cache_dataset_device == "cuda" and device.type != "cuda":
        raise ValueError("--cache-dataset-device cuda requires a CUDA training device")
    cache_device = device if args.cache_dataset_device == "cuda" else torch.device("cpu")
    return _CachedContactCVAEDataset(dataset, device=cache_device, desc=f"cache {split_name}")


class _CachedContactCVAEDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        dataset: Dataset[dict[str, Any]],
        *,
        device: torch.device,
        desc: str,
    ) -> None:
        if len(dataset) <= 0:
            raise ValueError("Cannot cache an empty dataset")
        items = [dataset[index] for index in tqdm(range(len(dataset)), desc=desc, leave=False)]
        tensor_keys = (
            "sample_index",
            "normalization_center",
            "normalization_scale",
            "object_points",
            "contact_map",
            "raw_contact_map",
            "point_indices",
        )
        self.tensors = {
            key: torch.stack([item[key] for item in items], dim=0).to(device)
            for key in tensor_keys
        }
        self.object_id = [str(item["object_id"]) for item in items]
        self.sample_id = [str(item["sample_id"]) for item in items]

    def __len__(self) -> int:
        return int(self.tensors["sample_index"].shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.tensors.items()}
        item["object_id"] = self.object_id[index]
        item["sample_id"] = self.sample_id[index]
        return item


def _make_checkpoint(
    model: ContactCVAEPointNet,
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
    model: ContactCVAEPointNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    losses: list[float] = []
    bce_losses: list[float] = []
    dice_losses: list[float] = []
    kl_losses: list[float] = []
    score_stats = ScoreDiagnostics()
    for batch in tqdm(loader, desc="train", leave=False):
        object_points = batch["object_points"].to(device)
        contact_map = batch["contact_map"].to(device)
        output = model(
            object_points,
            contact_map,
            sample_latent=args.train_latent_mode == "sample",
        )
        loss = compute_contact_cvae_loss(
            output,
            contact_map,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            kl_weight=args.kl_weight,
            positive_weight=args.positive_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()
        losses.append(float(loss.total.detach().cpu()))
        bce_losses.append(float(loss.bce.detach().cpu()))
        dice_losses.append(float(loss.dice.detach().cpu()))
        kl_losses.append(float(loss.kl.detach().cpu()))
        score_stats.update(output.contact_logits, contact_map)
    return {
        "train_loss": _mean_or_zero(losses),
        "train_bce_loss": _mean_or_zero(bce_losses),
        "train_dice_loss": _mean_or_zero(dice_losses),
        "train_kl_loss": _mean_or_zero(kl_losses),
        **score_stats.metrics(prefix="train"),
    }


@torch.no_grad()
def _evaluate(
    model: ContactCVAEPointNet,
    loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    bce_losses: list[float] = []
    dice_losses: list[float] = []
    kl_losses: list[float] = []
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
        contact_map = batch["contact_map"].to(device)
        output = model(object_points, contact_map, sample_latent=False)
        prior_logits = model.decode_prior(object_points, sample_latent=False)
        loss = compute_contact_cvae_loss(
            output,
            contact_map,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            kl_weight=args.kl_weight,
            positive_weight=args.positive_weight,
        )
        losses.append(float(loss.total.detach().cpu()))
        bce_losses.append(float(loss.bce.detach().cpu()))
        dice_losses.append(float(loss.dice.detach().cpu()))
        kl_losses.append(float(loss.kl.detach().cpu()))
        labels.append((contact_map.detach().cpu().numpy() > 0.0).astype(np.float32).reshape(-1))
        scores.append(torch.sigmoid(output.contact_logits).detach().cpu().numpy().reshape(-1))
        posterior_score_stats.update(output.contact_logits, contact_map)
        prior_score_stats.update(prior_logits, contact_map)
        posterior_prior_abs_diffs.append(
            float(
                torch.mean(
                    torch.abs(
                        torch.sigmoid(output.contact_logits.detach())
                        - torch.sigmoid(prior_logits.detach())
                    )
                ).cpu()
            )
        )

    if not losses:
        return {
            "val_loss": 0.0,
            "val_bce_loss": 0.0,
            "val_dice_loss": 0.0,
            "val_kl_loss": 0.0,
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
        "val_bce_loss": _mean_or_zero(bce_losses),
        "val_dice_loss": _mean_or_zero(dice_losses),
        "val_kl_loss": _mean_or_zero(kl_losses),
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
        train_indices = [
            index for index in sample_indices if dataset.object_id(index) not in val_objects
        ]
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
