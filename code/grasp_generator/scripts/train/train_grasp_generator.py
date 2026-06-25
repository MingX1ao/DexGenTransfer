from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from grasp_generator.datasets import DexGraspNetManoPairedDataset
from grasp_generator.models import GraspGeneratorModel
from grasp_generator.models import DDPMSchedule
from grasp_generator.training import ExponentialMovingAverage, compute_grasp_generator_loss


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the first MANO-centered grasp generator baseline."
    )
    parser.add_argument("--partial-root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--mano-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/grasp_generator/train_grasp_generator"),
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
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--wrist-weight", type=float, default=1.0)
    parser.add_argument("--mano-weight", type=float, default=1.0)
    parser.add_argument("--hand-weight", type=float, default=0.1)
    parser.add_argument("--diffusion-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1e-3)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    dataset = DexGraspNetManoPairedDataset(
        partial_root=args.partial_root,
        full_root=args.full_root,
        mano_root=args.mano_root,
        max_samples=args.max_samples,
    )
    train_dataset, val_dataset = split_dataset(
        dataset,
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
    )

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

    model = GraspGeneratorModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    ema = ExponentialMovingAverage(model)
    diffusion_schedule = DDPMSchedule.create(device=device)

    run_id, run_dir = make_run_dir(args.output_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        run_dir / "args.json",
        {
            **vars(args),
            "normalization": dataset.normalizer.config(),
        },
    )

    latest_checkpoint_path = run_dir / "latest.pt"
    best_checkpoint_path = run_dir / "best.pt"
    best_metric_name = "val_loss"
    best_metric_value = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in tqdm(range(args.epochs), desc="epochs"):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            args=args,
            device=device,
            diffusion_schedule=diffusion_schedule,
            ema=ema,
        )
        with ema.apply_to(model):
            val_metrics = evaluate(
                model,
                val_loader,
                args=args,
                device=device,
                diffusion_schedule=diffusion_schedule,
            )
        row = {"epoch": epoch + 1, **train_metrics, **val_metrics}
        history.append(row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

        checkpoint = make_checkpoint(
            model=model,
            optimizer=optimizer,
            args=args,
            epoch=epoch + 1,
            metrics=row,
            ema=ema,
            normalization=dataset.normalizer.config(),
        )
        torch.save(checkpoint, latest_checkpoint_path)
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            torch.save(checkpoint, run_dir / f"epoch_{epoch + 1:04d}.pt")
        metric_value = float(row[best_metric_name])
        if metric_value < best_metric_value:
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
    write_json(run_dir / "summary.json", summary)
    print(f"Wrote run: {run_dir}")
    return summary


def train_one_epoch(
    model: GraspGeneratorModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    args: argparse.Namespace,
    device: torch.device,
    diffusion_schedule: DDPMSchedule,
    ema: ExponentialMovingAverage,
) -> dict[str, float]:
    model.train()
    stats = MetricAccumulator()
    for batch in tqdm(loader, desc="train", leave=False):
        batch = move_tensor_batch(batch, device)
        noisy_target, diffusion_noise, timesteps = make_decoder_input(
            batch,
            diffusion_schedule,
        )
        output = model(
            batch["partial_points"],
            batch["full_points"],
            batch["grasp_target"],
            timesteps,
            noisy_grasp_target=noisy_target,
        )
        loss = compute_grasp_generator_loss(
            output,
            batch,
            wrist_weight=args.wrist_weight,
            mano_weight=args.mano_weight,
            hand_weight=args.hand_weight,
            diffusion_weight=args.diffusion_weight,
            kl_weight=args.kl_weight,
            diffusion_noise=diffusion_noise,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()
        ema.update(model)
        stats.update("loss", loss.total)
        stats.update("wrist_loss", loss.wrist)
        stats.update("mano_loss", loss.mano)
        stats.update("hand_loss", loss.hand)
        stats.update("diffusion_loss", loss.diffusion)
        stats.update("kl_loss", loss.kl)
    return stats.metrics(prefix="train")


@torch.no_grad()
def evaluate(
    model: GraspGeneratorModel,
    loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
    diffusion_schedule: DDPMSchedule,
) -> dict[str, float]:
    model.eval()
    stats = MetricAccumulator()
    for batch in tqdm(loader, desc="val", leave=False):
        batch = move_tensor_batch(batch, device)
        noisy_target, diffusion_noise, timesteps = make_decoder_input(
            batch,
            diffusion_schedule,
        )
        output = model(
            batch["partial_points"],
            batch["full_points"],
            batch["grasp_target"],
            timesteps,
            noisy_grasp_target=noisy_target,
            sample_latent=False,
        )
        loss = compute_grasp_generator_loss(
            output,
            batch,
            wrist_weight=args.wrist_weight,
            mano_weight=args.mano_weight,
            hand_weight=args.hand_weight,
            diffusion_weight=args.diffusion_weight,
            kl_weight=args.kl_weight,
            diffusion_noise=diffusion_noise,
        )
        stats.update("loss", loss.total)
        stats.update("wrist_loss", loss.wrist)
        stats.update("mano_loss", loss.mano)
        stats.update("hand_loss", loss.hand)
        stats.update("diffusion_loss", loss.diffusion)
        stats.update("kl_loss", loss.kl)
    return stats.metrics(prefix="val")


def make_decoder_input(
    batch: dict[str, Any],
    diffusion_schedule: DDPMSchedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = batch["grasp_target"]
    timesteps = diffusion_schedule.sample_timesteps(target.shape[0])
    noisy_target, noise = diffusion_schedule.add_noise(target, timesteps)
    return noisy_target, noise, timesteps


class MetricAccumulator:
    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}

    def update(self, name: str, value: torch.Tensor | float) -> None:
        if isinstance(value, torch.Tensor):
            scalar = float(value.detach().cpu())
        else:
            scalar = float(value)
        self.values.setdefault(name, []).append(scalar)

    def metrics(self, *, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}_{name}": mean_or_zero(values)
            for name, values in self.values.items()
        }


def split_dataset(
    dataset: DexGraspNetManoPairedDataset,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    if val_fraction <= 0.0 or val_fraction >= 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    total = len(dataset)
    if total < 2:
        raise ValueError("dataset must contain at least two samples for train/val split")
    val_count = max(1, int(round(total * val_fraction)))
    train_count = total - val_count
    if train_count <= 0:
        raise ValueError("train split would be empty")
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        dataset,
        [train_count, val_count],
        generator=generator,
    )
    return train_dataset, val_dataset


def move_tensor_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            output[key] = value.to(device, non_blocking=True)
        else:
            output[key] = value
    return output


def make_checkpoint(
    *,
    model: GraspGeneratorModel,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, Any],
    ema: ExponentialMovingAverage,
    normalization: dict[str, float],
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "normalization": normalization,
        "epoch": epoch,
        "metrics": metrics,
        "model_class": "grasp_generator.models.GraspGeneratorModel",
    }


def make_run_dir(output_root: Path, run_id: str | None) -> tuple[str, Path]:
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_id, output_root / run_id


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def write_json(path: Path, payload: dict[str, Any]) -> None:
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
    if args.kl_weight < 0.0:
        raise ValueError("--kl-weight must be non-negative")
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")


if __name__ == "__main__":
    main()
