from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.datasets import GrabContactMapDataset
from utils.metrics import binary_auprc, pearson_correlation, topk_recall
from utils.models import LocalPatchContactRegressor
from utils.patch_dataset import GrabQueryDataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a local patch contact regressor on GRAB.")
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
        help="Path to canonical GRAB contact-map exports.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/dense_contact/train_patch_contact"),
        help="Directory used for checkpoints and metrics.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--queries-per-sample", type=int, default=2048, help="Patch queries per sample.")
    parser.add_argument("--patch-size", type=int, default=32, help="Local patch size.")
    parser.add_argument("--positive-ratio", type=float, default=0.5, help="Probability of sampling a positive query.")
    parser.add_argument("--learning-rate", type=float, default=1e-2, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden width for the patch regressor.")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation split fraction by object id.")
    parser.add_argument(
        "--split-mode",
        choices=("random-sample", "leave-object-out"),
        default="leave-object-out",
        help="How to split train and validation samples.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device.")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on train samples.")
    parser.add_argument("--max-val-samples", type=int, default=32, help="Fixed validation sample count per epoch.")
    parser.add_argument("--val-queries-per-sample", type=int, default=256, help="Validation queries sampled per validation sample.")
    parser.add_argument("--topk-ratio", type=float, default=0.05, help="Top-k ratio for evaluation.")
    parser.add_argument("--topk-min-count", type=int, default=32, help="Minimum top-k count for evaluation.")
    parser.add_argument("--use-compile", action="store_true", help="Use torch.compile when available.")
    return parser


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    print(json.dumps(run(build_arg_parser().parse_args()), indent=2))


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset = GrabContactMapDataset(args.grab_root)
    train_indices, val_indices = _split_indices(dataset, args=args)
    device = resolve_device(args.device)

    train_dataset = GrabQueryDataset(
        str(args.grab_root),
        sample_indices=train_indices,
        queries_per_sample=args.queries_per_sample,
        positive_ratio=args.positive_ratio,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    val_dataset = GrabQueryDataset(
        str(args.grab_root),
        sample_indices=val_indices,
        queries_per_sample=args.val_queries_per_sample,
        positive_ratio=args.positive_ratio,
        seed=args.seed + 10_000,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )

    model = LocalPatchContactRegressor(patch_dim=6, hidden_dim=args.hidden_dim).to(device)
    if args.use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    run_dir = _make_run_dir(args.output_root)
    run_dir.mkdir(parents=True, exist_ok=False)

    history: list[dict[str, Any]] = []
    geometry_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for epoch in tqdm(range(args.epochs), desc="epochs"):
        train_metrics = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            dataset=dataset,
            geometry_cache=geometry_cache,
            patch_size=args.patch_size,
            device=device,
            epoch=epoch + 1,
        )
        val_metrics = _evaluate_split(
            model,
            val_loader,
            dataset=dataset,
            geometry_cache=geometry_cache,
            patch_size=args.patch_size,
            device=device,
            max_val_samples=args.max_val_samples,
            topk_ratio=args.topk_ratio,
            topk_min_count=args.topk_min_count,
        )
        row = {"epoch": epoch + 1, **train_metrics, **val_metrics}
        history.append(row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    checkpoint_path = run_dir / "model.pt"
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, checkpoint_path)

    summary = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "train_sample_count": len(train_indices),
        "val_sample_count": len(val_indices),
        "history": history,
        "final": history[-1] if history else {},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    dataset: GrabContactMapDataset,
    geometry_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    patch_size: int,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    losses: list[float] = []
    progress = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for batch in progress:
        patch = _build_gpu_patches(
            batch,
            dataset=dataset,
            geometry_cache=geometry_cache,
            patch_size=patch_size,
            device=device,
        )
        target = batch["target"].reshape(-1).to(device)
        logits = model(patch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        progress.set_postfix(loss=f"{loss_value:.4f}")
    return {"train_loss": float(mean(losses)) if losses else 0.0}


def _build_gpu_patches(
    batch: dict[str, torch.Tensor],
    *,
    dataset: GrabContactMapDataset,
    geometry_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    patch_size: int,
    device: torch.device,
) -> torch.Tensor:
    sample_index = int(batch["sample_index"].reshape(-1)[0].item())
    object_id = dataset.object_id(sample_index)
    if object_id not in geometry_cache:
        sample = dataset[sample_index]
        geometry_cache[object_id] = (
            torch.as_tensor(sample.obj_points, dtype=torch.float32, device=device),
            torch.as_tensor(sample.obj_normals, dtype=torch.float32, device=device),
        )
    points, normals = geometry_cache[object_id]
    queries = batch["query_index"].reshape(-1).to(device=device, dtype=torch.long)
    query_points = points[queries]
    distances = torch.cdist(query_points.unsqueeze(0), points.unsqueeze(0)).squeeze(0)
    patch_indices = torch.topk(
        distances,
        k=min(patch_size, points.shape[0]),
        largest=False,
        dim=1,
    ).indices
    patch_points = points[patch_indices] - query_points[:, None, :]
    patch_normals = normals[patch_indices]
    return torch.cat([patch_points, patch_normals], dim=-1)


def _evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    *,
    dataset: GrabContactMapDataset,
    geometry_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    patch_size: int,
    device: torch.device,
    max_val_samples: int,
    topk_ratio: float,
    topk_min_count: int,
) -> dict[str, Any]:
    if max_val_samples <= 0:
        return {
            "val_loss": 0.0,
            "val_auprc": 0.0,
            "val_topk_recall": 0.0,
            "val_heatmap_correlation": 0.0,
        }
    model.eval()
    losses: list[float] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    progress = tqdm(loader, desc="validation", leave=False)
    with torch.no_grad():
        for step, batch in enumerate(progress):
            if step >= max_val_samples:
                break
            patch = _build_gpu_patches(
                batch,
                dataset=dataset,
                geometry_cache=geometry_cache,
                patch_size=patch_size,
                device=device,
            )
            target = batch["target"].reshape(-1).to(device)
            logits = model(patch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            prediction = torch.sigmoid(logits)
            losses.append(float(loss.detach().cpu()))
            labels.append((target.detach().cpu().numpy() > 0.0).astype(np.float32))
            scores.append(prediction.detach().cpu().numpy().astype(np.float32))
    if not losses:
        return {
            "val_loss": 0.0,
            "val_auprc": 0.0,
            "val_topk_recall": 0.0,
            "val_heatmap_correlation": 0.0,
        }
    label_array = np.concatenate(labels)
    score_array = np.concatenate(scores)
    k = max(topk_min_count, int(round(topk_ratio * score_array.shape[0])))
    return {
        "val_loss": float(mean(losses)),
        "val_auprc": binary_auprc(label_array, score_array),
        "val_topk_recall": topk_recall(label_array, score_array, k=k),
        "val_heatmap_correlation": pearson_correlation(label_array, score_array),
    }


def _split_indices(dataset: GrabContactMapDataset, *, args: argparse.Namespace) -> tuple[list[int], list[int]]:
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

    if args.max_train_samples is not None:
        train_indices = train_indices[: args.max_train_samples]
    if not train_indices:
        raise RuntimeError("Training split is empty")
    if not val_indices:
        raise RuntimeError("Validation split is empty")
    return train_indices, val_indices


def _make_run_dir(output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / timestamp


if __name__ == "__main__":
    main()
