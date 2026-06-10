from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from contact_adapter.dataset.training_dataset import ContactAdapterTrainingDataset
from dense_contact.utils.common import binary_auprc, topk_recall
from dense_contact.utils.models import ContactCVAEPointNet
from dense_contact.utils.training import (
    ScoreDiagnostics,
    compute_contact_cvae_loss,
    empty_score_diagnostics,
)


TargetKind = Literal["heatmap", "binary"]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a dense_contact ContactCVAE baseline on contact_adapter "
            "derived rollout samples."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/contact_adapter/train_contact_cvae_baseline"),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run directory name. Defaults to current time in yyyymmdd_hhmmss format.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--target-kind", choices=("heatmap", "binary"), default="heatmap")
    parser.add_argument("--local-feature-dim", type=int, default=64)
    parser.add_argument("--global-feature-dim", type=int, default=1024)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--kl-weight", type=float, default=1e-3)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--train-latent-mode", choices=("sample", "mean"), default="sample")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-val-samples-eval", type=int, default=256)
    parser.add_argument("--topk-ratio", type=float, default=0.05)
    parser.add_argument("--topk-min-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    train_dataset = ContactAdapterTrainingDataset(
        args.dataset_root,
        split="train",
        label_kind="both",
        max_samples=args.max_train_samples,
    )
    val_dataset = ContactAdapterTrainingDataset(
        args.dataset_root,
        split="val",
        label_kind="both",
        max_samples=args.max_val_samples,
    )
    if len(train_dataset) == 0:
        raise RuntimeError("training split is empty")
    if len(val_dataset) == 0:
        raise RuntimeError("validation split is empty")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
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

    run_id, run_dir = make_run_dir(args.output_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    latest_checkpoint_path = run_dir / "latest.pt"
    best_checkpoint_path = run_dir / "best.pt"
    best_metric_name = "val_topk_recall"
    best_metric_value = float("-inf")
    best_epoch = 0

    history: list[dict[str, Any]] = []
    for epoch in tqdm(range(args.epochs), desc="epochs"):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            args=args,
            device=device,
        )
        val_metrics = evaluate(model, val_loader, args=args, device=device)
        row = {"epoch": epoch + 1, **train_metrics, **val_metrics}
        history.append(row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        checkpoint = make_checkpoint(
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
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "latest_checkpoint_path": latest_checkpoint_path.as_posix(),
        "best_checkpoint_path": best_checkpoint_path.as_posix(),
        "best_metric_name": best_metric_name,
        "best_metric_value": best_metric_value,
        "best_epoch": best_epoch,
        "train_sample_count": len(train_dataset),
        "val_sample_count": len(val_dataset),
        "history": history,
        "final": history[-1] if history else {},
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote run: {run_dir}")
    return summary


def train_one_epoch(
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
        object_points = batch["points"].to(device)
        contact_map = target_from_batch(batch, args.target_kind).to(device)
        metric_targets = batch["target_binary"].to(device)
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
        score_stats.update(output.contact_logits, metric_targets)
    return {
        "train_loss": mean_or_zero(losses),
        "train_bce_loss": mean_or_zero(bce_losses),
        "train_dice_loss": mean_or_zero(dice_losses),
        "train_kl_loss": mean_or_zero(kl_losses),
        **score_stats.metrics(prefix="train"),
    }


@torch.no_grad()
def evaluate(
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
        object_points = batch["points"].to(device)
        contact_map = target_from_batch(batch, args.target_kind).to(device)
        metric_targets = batch["target_binary"].to(device)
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
        labels.append(
            (metric_targets.detach().cpu().numpy() > 0.0)
            .astype(np.float32)
            .reshape(-1)
        )
        scores.append(torch.sigmoid(output.contact_logits).detach().cpu().numpy().reshape(-1))
        posterior_score_stats.update(output.contact_logits, metric_targets)
        prior_score_stats.update(prior_logits, metric_targets)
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
        "val_loss": mean_or_zero(losses),
        "val_bce_loss": mean_or_zero(bce_losses),
        "val_dice_loss": mean_or_zero(dice_losses),
        "val_kl_loss": mean_or_zero(kl_losses),
        "val_auprc": binary_auprc(label_array, score_array),
        "val_topk_recall": topk_recall(label_array, score_array, k=k),
        **posterior_score_stats.metrics(prefix="val_posterior"),
        **prior_score_stats.metrics(prefix="val_prior"),
        "val_posterior_prior_score_abs_diff": mean_or_zero(posterior_prior_abs_diffs),
    }


def target_from_batch(batch: dict[str, Any], target_kind: TargetKind) -> torch.Tensor:
    if target_kind == "heatmap":
        return batch["target_heatmap"]
    if target_kind == "binary":
        return batch["target_binary"]
    raise ValueError(f"unsupported target_kind: {target_kind}")


def make_checkpoint(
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
        "model_class": "dense_contact.utils.models.ContactCVAEPointNet",
    }


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def make_run_dir(output_root: Path, run_id: str | None = None) -> tuple[str, Path]:
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_id, output_root / run_id


def mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


if __name__ == "__main__":
    main()
