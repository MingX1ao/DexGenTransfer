from __future__ import annotations

import argparse
import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, random_split
from tqdm import tqdm

from grasp_generator.datasets.packed_mano_dataset import (
    GraspTargetNormalizer,
    PackedDexGraspNetManoDataset,
)
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    FORMAT as ROBODEX_WORLD_FORMAT,
    GRAB_FORMAT as GRAB_ROBODEX_WORLD_FORMAT,
    RoboDexWorldRolloutDataset,
    is_robodex_world_rollout_dataset,
)
from grasp_generator.models import (
    DDPMSchedule,
    GraspGeneratorModel,
    PointNetPlusPlusSegmentation,
    resample_object_points,
)
from grasp_generator.retargeting.mano_model import mano_contract_from_dataset_metadata
from grasp_generator.training import ExponentialMovingAverage, compute_grasp_generator_loss


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the first MANO-centered grasp generator baseline."
    )
    parser.add_argument(
        "--packed-root",
        type=Path,
        default=Path(
            "/mnt/ceph3/wjh/outputs/grasp_generator/"
            "dexgraspnet_robodex_world_rollouts"
        ),
        help="Packed paired MANO or sharded RoboDex world-rollout dataset root.",
    )
    parser.add_argument(
        "--rollout-view",
        choices=("top", "side", "fused"),
        default="fused",
        help="World rollout view.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/grasp_generator/train_grasp_generator_packed"),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run directory name. Defaults to current time in yyyymmdd_hhmmss format.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument(
        "--partial-points-source",
        choices=("scene", "object", "segmentation", "segmentation_cache"),
        default="segmentation_cache",
        help=(
            "Input source for the prior encoder. scene uses packed partial_points; "
            "object uses object_partial_points_world (or the legacy camera field) as an oracle clutter ablation; "
            "segmentation runs a frozen point-segmentation checkpoint online; "
            "segmentation_cache reads offline predictions."
        ),
    )
    parser.add_argument(
        "--segmentation-checkpoint",
        type=Path,
        default=None,
        help="PointNet++ segmentation checkpoint required by --partial-points-source segmentation.",
    )
    parser.add_argument("--segmentation-threshold", type=float, default=0.5)
    parser.add_argument("--segmentation-point-count", type=int, default=2048)
    parser.add_argument(
        "--segmentation-cache-root",
        type=Path,
        default=Path(
            "/mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8"
        ),
        help="Offline prediction cache required by --partial-points-source segmentation_cache.",
    )
    parser.add_argument(
        "--point-translation-normalization",
        choices=("auto", "none", "object_partial_bbox"),
        default="object_partial_bbox",
        help=(
            "auto selects object_partial_bbox for world rollout v8 and none for legacy datasets. "
            "Translate point clouds and wrist targets by an object-only partial-cloud center. "
            "object_partial_bbox uses the object-only partial-cloud bbox center, matching runtime segmentation output."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--grasp-pose-weight",
        type=float,
        default=1.0,
        help="Relative weight for wrist translation + MANO global orient diffusion noise loss.",
    )
    parser.add_argument(
        "--hand-pose-weight",
        type=float,
        default=1.0,
        help="Relative weight for 45D MANO hand pose diffusion noise loss.",
    )
    parser.add_argument("--diffusion-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0e-2)
    parser.add_argument(
        "--ablation-group",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help=(
            "Module ablation: 1 uses partial cloud only without latent alignment; "
            "2 uses partial/full clouds without alignment; 3 uses both clouds and alignment."
        ),
    )
    parser.add_argument(
        "--latent-alignment-weight",
        type=float,
        default=1.0e-2,
        help="Weight for direct MSE alignment from prior mu to detached posterior mu.",
    )
    parser.add_argument(
        "--latent-logvar-alignment-weight",
        type=float,
        default=1.0e-2,
        help="Weight for direct MSE alignment from prior logvar to detached posterior logvar.",
    )
    parser.add_argument(
        "--prior-denoise-weight",
        type=float,
        default=1.0,
        help="Relative weight for denoising with prior latent during training.",
    )
    parser.add_argument(
        "--target-wrist-translation-scale-m",
        type=float,
        default=None,
        help=(
            "Scale applied to wrist translation only in diffusion target space. "
            "Defaults to dataset normalization for packed v4 and 0.3m for raw-meter v5/v6."
        ),
    )
    parser.add_argument(
        "--target-mano-pose-scale-rad",
        type=float,
        default=None,
        help=(
            "Scale applied to MANO global orient and hand pose only in diffusion target space. "
            "Defaults to dataset normalization for packed v4 and pi for raw-radian v5/v6."
        ),
    )
    parser.add_argument(
        "--posterior-conditioning",
        choices=("target_film", "full_feature_only"),
        default="target_film",
        help=(
            "Posterior encoder conditioning. target_film is the original "
            "full-cloud + GT-grasp FiLM path; full_feature_only removes GT grasp "
            "conditioning for ablation."
        ),
    )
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
        "--val-prior-sample-steps",
        type=int,
        default=100,
        help="DDPM steps for validation prior-sampling metrics. Set 0 to disable.",
    )
    parser.add_argument(
        "--val-prior-sample-batches",
        type=int,
        default=4,
        help="Maximum validation batches used for prior-sampling metrics.",
    )
    return parser


def main() -> None:
    try:
        run(build_arg_parser().parse_args())
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def run(args: argparse.Namespace) -> dict[str, Any]:
    _apply_ablation_group(args)
    _validate_args(args)
    if str(args.point_translation_normalization) == "auto":
        args.point_translation_normalization = (
            "object_partial_bbox"
            if is_robodex_world_rollout_dataset(args.packed_root)
            else "none"
        )
    if is_robodex_world_rollout_dataset(args.packed_root) and args.rollout_view is None:
        args.rollout_view = "fused"
    distributed = _distributed_requested(args)
    rank, local_rank, world_size = _distributed_info(distributed)
    device = resolve_device(args.device, local_rank=local_rank)
    if distributed:
        process_group_device = None
        if device.type == "cuda":
            torch.cuda.set_device(device)
            process_group_device = device
        if not dist.is_initialized():
            dist.init_process_group(backend=args.backend, device_id=process_group_device)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    _configure_torch_runtime(device)

    train_dataset, val_dataset, base_dataset, split_source = build_train_val_datasets(args)
    target_normalizer = build_target_normalizer(args, base_dataset)
    segmentation_model = load_segmentation_model(
        args,
        device=device,
        point_scale_m=base_dataset.normalizer.point_scale_m,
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

    pin_memory = device.type == "cuda"
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": args.num_workers > 0,
        "prefetch_factor": args.prefetch_factor if args.num_workers > 0 else None,
        "worker_init_fn": _make_worker_init_fn(args.seed, rank),
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=train_sampler is not None,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        **loader_kwargs,
    )

    model = GraspGeneratorModel(
        posterior_conditioning=str(args.posterior_conditioning),
        posterior_points_source=str(args.posterior_points_source),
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
    ema = ExponentialMovingAverage(_unwrap_model(model))
    diffusion_schedule = DDPMSchedule.create(device=device)
    amp_dtype, use_amp, use_scaler = _resolve_amp(args.amp_dtype, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    run_id, run_dir = make_run_dir(args.output_root, args.run_id)
    if distributed:
        run_id = _broadcast_object(run_id if rank == 0 else None, src=0)
    run_dir = args.output_root / run_id
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(
            run_dir / "args.json",
            {
                **vars(args),
                "normalization": base_dataset.normalizer.config(),
                "target_normalization": target_normalizer.config(),
                "dataset_format": base_dataset.metadata.get("dataset_format"),
                "mano_contract": mano_contract_from_dataset_metadata(
                    base_dataset.metadata
                ),
                "split_source": split_source,
                "distributed": distributed,
                "rank": rank,
                "world_size": world_size,
                "amp_dtype": args.amp_dtype,
            },
        )
    _barrier(device)

    latest_checkpoint_path = run_dir / "latest.pt"
    best_checkpoint_path = run_dir / "best.pt"
    best_metric_name = "val_prior_selection_score"
    best_metric_value = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in tqdm(range(args.epochs), desc="epochs", disable=rank != 0):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            args=args,
            device=device,
            diffusion_schedule=diffusion_schedule,
            target_normalizer=target_normalizer,
            ema=ema,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=scaler,
            distributed=distributed,
            segmentation_model=segmentation_model,
        )
        _barrier(device)
        with ema.apply_to(_unwrap_model(model)):
            val_metrics = evaluate(
                model,
                val_loader,
                args=args,
                device=device,
                diffusion_schedule=diffusion_schedule,
                target_normalizer=target_normalizer,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                distributed=distributed,
                segmentation_model=segmentation_model,
            )
        row = {"epoch": epoch + 1, **train_metrics, **val_metrics}
        history.append(row)
        if rank == 0:
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

            checkpoint = make_checkpoint(
                model=_unwrap_model(model),
                optimizer=optimizer,
                args=args,
                epoch=epoch + 1,
                metrics=row,
                ema=ema,
                normalization=base_dataset.normalizer.config(),
                target_normalization=target_normalizer.config(),
                dataset_metadata=base_dataset.metadata,
            )
            torch.save(checkpoint, latest_checkpoint_path)
            if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
                torch.save(checkpoint, run_dir / f"epoch_{epoch + 1:04d}.pt")
            metric_value = float(row[best_metric_name])
            if metric_value < best_metric_value:
                best_metric_value = metric_value
                best_epoch = epoch + 1
                torch.save(checkpoint, best_checkpoint_path)
        _barrier(device)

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
    if rank == 0:
        write_json(run_dir / "summary.json", summary)
        print(f"Wrote run: {run_dir}")
    _barrier(device)
    if distributed:
        dist.destroy_process_group()
    return summary


def train_one_epoch(
    model: GraspGeneratorModel | DDP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    args: argparse.Namespace,
    device: torch.device,
    diffusion_schedule: DDPMSchedule,
    target_normalizer: GraspTargetNormalizer,
    ema: ExponentialMovingAverage,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None,
    distributed: bool,
    segmentation_model: PointNetPlusPlusSegmentation | None = None,
) -> dict[str, float]:
    model.train()
    stats = MetricAccumulator()
    for batch in tqdm(loader, desc="train", leave=False):
        batch = move_tensor_batch(batch, device)
        apply_partial_points_source(batch, args=args, segmentation_model=segmentation_model)
        apply_point_translation_normalization(batch, args=args)
        batch_size = int(batch["partial_points"].shape[0])
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device=device, dtype=amp_dtype, enabled=use_amp):
            noisy_target, diffusion_noise, timesteps = make_decoder_input(
                batch,
                diffusion_schedule,
                target_normalizer=target_normalizer,
            )
            normalized_target = target_normalizer.normalize_tensor(batch["grasp_target"])
            output = model(
                batch["partial_points"],
                batch["full_points"],
                normalized_target,
                timesteps,
                noisy_grasp_target=noisy_target,
            )
            loss = compute_grasp_generator_loss(
                output,
                batch,
                grasp_pose_weight=args.grasp_pose_weight,
                hand_pose_weight=args.hand_pose_weight,
                diffusion_weight=args.diffusion_weight,
                kl_weight=args.kl_weight,
                latent_alignment_weight=args.latent_alignment_weight,
                latent_logvar_alignment_weight=args.latent_logvar_alignment_weight,
                prior_denoise_weight=args.prior_denoise_weight,
                diffusion_noise=diffusion_noise,
            )
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss.total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.total.backward()
            optimizer.step()
        ema.update(_unwrap_model(model))
        stats.update("loss", loss.total, weight=batch_size)
        stats.update("grasp_pose_loss", loss.grasp_pose, weight=batch_size)
        stats.update("hand_pose_loss", loss.hand_pose, weight=batch_size)
        stats.update("diffusion_loss", loss.diffusion, weight=batch_size)
        stats.update("grasp_pose_diffusion_loss", loss.grasp_pose_diffusion, weight=batch_size)
        stats.update("hand_pose_diffusion_loss", loss.hand_pose_diffusion, weight=batch_size)
        stats.update("posterior_denoise_loss", loss.posterior_diffusion, weight=batch_size)
        stats.update("posterior_denoise_grasp_pose_loss", loss.posterior_grasp_pose_diffusion, weight=batch_size)
        stats.update("posterior_denoise_hand_pose_loss", loss.posterior_hand_pose_diffusion, weight=batch_size)
        stats.update("prior_denoise_loss", loss.prior_diffusion, weight=batch_size)
        stats.update("prior_denoise_grasp_pose_loss", loss.prior_grasp_pose_diffusion, weight=batch_size)
        stats.update("prior_denoise_hand_pose_loss", loss.prior_hand_pose_diffusion, weight=batch_size)
        stats.update("kl_loss", loss.kl, weight=batch_size)
        stats.update("latent_alignment_loss", loss.latent_alignment, weight=batch_size)
        stats.update("latent_logvar_alignment_loss", loss.latent_logvar_alignment, weight=batch_size)
        for name, value in compute_latent_alignment_metrics(output).items():
            stats.update(name, value, weight=batch_size)
    stats.reduce(device=device, distributed=distributed)
    return stats.metrics(prefix="train")


@torch.no_grad()
def evaluate(
    model: GraspGeneratorModel | DDP,
    loader: DataLoader,
    *,
    args: argparse.Namespace,
    device: torch.device,
    diffusion_schedule: DDPMSchedule,
    target_normalizer: GraspTargetNormalizer,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    distributed: bool,
    segmentation_model: PointNetPlusPlusSegmentation | None = None,
) -> dict[str, float]:
    model.eval()
    stats = MetricAccumulator()
    prior_schedule = None
    prior_batches_done = 0
    if int(args.val_prior_sample_steps) > 0 and int(args.val_prior_sample_batches) > 0:
        prior_schedule = DDPMSchedule.create(
            num_steps=int(args.val_prior_sample_steps),
            device=device,
        )
    with torch.inference_mode():
        for batch in tqdm(loader, desc="val", leave=False):
            batch = move_tensor_batch(batch, device)
            apply_partial_points_source(batch, args=args, segmentation_model=segmentation_model)
            apply_point_translation_normalization(batch, args=args)
            batch_size = int(batch["partial_points"].shape[0])
            with _autocast_context(device=device, dtype=amp_dtype, enabled=use_amp):
                noisy_target, diffusion_noise, timesteps = make_decoder_input(
                    batch,
                    diffusion_schedule,
                    target_normalizer=target_normalizer,
                )
                normalized_target = target_normalizer.normalize_tensor(batch["grasp_target"])
                output = model(
                    batch["partial_points"],
                    batch["full_points"],
                    normalized_target,
                    timesteps,
                    noisy_grasp_target=noisy_target,
                    sample_latent=False,
                )
                loss = compute_grasp_generator_loss(
                    output,
                    batch,
                    grasp_pose_weight=args.grasp_pose_weight,
                    hand_pose_weight=args.hand_pose_weight,
                    diffusion_weight=args.diffusion_weight,
                    kl_weight=args.kl_weight,
                    latent_alignment_weight=args.latent_alignment_weight,
                    latent_logvar_alignment_weight=args.latent_logvar_alignment_weight,
                    prior_denoise_weight=args.prior_denoise_weight,
                    diffusion_noise=diffusion_noise,
                )
            stats.update("loss", loss.total, weight=batch_size)
            stats.update("grasp_pose_loss", loss.grasp_pose, weight=batch_size)
            stats.update("hand_pose_loss", loss.hand_pose, weight=batch_size)
            stats.update("diffusion_loss", loss.diffusion, weight=batch_size)
            stats.update("grasp_pose_diffusion_loss", loss.grasp_pose_diffusion, weight=batch_size)
            stats.update("hand_pose_diffusion_loss", loss.hand_pose_diffusion, weight=batch_size)
            stats.update("posterior_denoise_loss", loss.posterior_diffusion, weight=batch_size)
            stats.update("posterior_denoise_grasp_pose_loss", loss.posterior_grasp_pose_diffusion, weight=batch_size)
            stats.update("posterior_denoise_hand_pose_loss", loss.posterior_hand_pose_diffusion, weight=batch_size)
            stats.update("prior_denoise_loss", loss.prior_diffusion, weight=batch_size)
            stats.update("prior_denoise_grasp_pose_loss", loss.prior_grasp_pose_diffusion, weight=batch_size)
            stats.update("prior_denoise_hand_pose_loss", loss.prior_hand_pose_diffusion, weight=batch_size)
            stats.update("kl_loss", loss.kl, weight=batch_size)
            stats.update("latent_alignment_loss", loss.latent_alignment, weight=batch_size)
            stats.update("latent_logvar_alignment_loss", loss.latent_logvar_alignment, weight=batch_size)
            for name, value in compute_latent_alignment_metrics(output).items():
                stats.update(name, value, weight=batch_size)
            if (
                prior_schedule is not None
                and prior_batches_done < int(args.val_prior_sample_batches)
            ):
                prior_output = _unwrap_model(model).sample(
                    batch["partial_points"],
                    diffusion_schedule=prior_schedule,
                    sample_latent=False,
                )
                prior_metrics = compute_prior_sample_metrics(
                    prior_output,
                    batch,
                    target_normalizer=target_normalizer,
                )
                for name, value in prior_metrics.items():
                    stats.update(name, value, weight=batch_size)
                posterior_output = _unwrap_model(model).sample_posterior(
                    batch["partial_points"],
                    batch["full_points"],
                    normalized_target,
                    diffusion_schedule=prior_schedule,
                    sample_latent=False,
                )
                posterior_metrics = compute_sample_metrics(
                    posterior_output,
                    batch,
                    prefix="posterior",
                    target_normalizer=target_normalizer,
                )
                for name, value in posterior_metrics.items():
                    stats.update(name, value, weight=batch_size)
                prior_batches_done += 1
    stats.reduce(device=device, distributed=distributed)
    metrics = stats.metrics(prefix="val")
    if "val_prior_combined_pose_mse" in metrics and "val_prior_wrist_mse" in metrics:
        metrics["val_prior_selection_score"] = (
            metrics["val_prior_combined_pose_mse"] + metrics["val_prior_wrist_mse"]
        )
    else:
        metrics["val_prior_selection_score"] = metrics.get("val_loss", float("inf"))
    return metrics


def compute_prior_sample_metrics(
    output: Any,
    batch: dict[str, torch.Tensor],
    *,
    target_normalizer: GraspTargetNormalizer,
) -> dict[str, torch.Tensor]:
    return compute_sample_metrics(
        output,
        batch,
        prefix="prior",
        target_normalizer=target_normalizer,
    )


def compute_latent_alignment_metrics(output: Any) -> dict[str, torch.Tensor]:
    mu_error = output.prior_mu - output.posterior_mu
    prior_norm = output.prior_mu.norm(dim=-1)
    posterior_norm = output.posterior_mu.norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(
        output.prior_mu,
        output.posterior_mu,
        dim=-1,
        eps=1e-8,
    )
    return {
        "latent_mu_mse": mu_error.square().mean(),
        "latent_mu_mae": mu_error.abs().mean(),
        "latent_mu_l2": mu_error.norm(dim=-1).mean(),
        "latent_mu_cosine": cosine.mean(),
        "latent_prior_mu_norm": prior_norm.mean(),
        "latent_posterior_mu_norm": posterior_norm.mean(),
        "latent_prior_logvar_mean": output.prior_logvar.mean(),
        "latent_posterior_logvar_mean": output.posterior_logvar.mean(),
        "latent_logvar_mae": (output.prior_logvar - output.posterior_logvar).abs().mean(),
    }


def compute_sample_metrics(
    output: Any,
    batch: dict[str, torch.Tensor],
    *,
    prefix: str,
    target_normalizer: GraspTargetNormalizer,
) -> dict[str, torch.Tensor]:
    output_target = target_normalizer.denormalize_tensor(output.grasp_target)
    output_wrist, output_orient, output_hand_pose = torch.split(output_target, [3, 3, 45], dim=-1)
    wrist_error = output_wrist - batch["wrist_translation"]
    orient_error = output_orient - batch["mano_orient"]
    hand_pose_error = output_hand_pose - batch["hand_pose"]
    combined_pose_error = torch.cat([orient_error, hand_pose_error], dim=-1)
    combined_pose_rmse = combined_pose_error.square().mean().sqrt()
    hand_pose_rmse = hand_pose_error.square().mean().sqrt()
    mano_orient_rmse = orient_error.square().mean().sqrt()
    return {
        f"{prefix}_wrist_mse": wrist_error.square().mean(),
        f"{prefix}_wrist_translation_rmse_m": wrist_error.square().sum(dim=-1).sqrt().mean(),
        f"{prefix}_mano_orient_mse": orient_error.square().mean(),
        f"{prefix}_hand_pose_mse": hand_pose_error.square().mean(),
        f"{prefix}_combined_pose_mse": combined_pose_error.square().mean(),
        f"{prefix}_combined_pose_rmse_rad": combined_pose_rmse,
        f"{prefix}_combined_pose_rmse_deg": torch.rad2deg(combined_pose_rmse),
        f"{prefix}_mano_orient_rmse_rad": mano_orient_rmse,
        f"{prefix}_mano_orient_rmse_deg": torch.rad2deg(mano_orient_rmse),
        f"{prefix}_hand_pose_rmse_rad": hand_pose_rmse,
        f"{prefix}_hand_pose_rmse_deg": torch.rad2deg(hand_pose_rmse),
    }


def make_decoder_input(
    batch: dict[str, Any],
    diffusion_schedule: DDPMSchedule,
    *,
    target_normalizer: GraspTargetNormalizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = target_normalizer.normalize_tensor(batch["grasp_target"])
    timesteps = diffusion_schedule.sample_timesteps(target.shape[0])
    noisy_target, noise = diffusion_schedule.add_noise(target, timesteps)
    return noisy_target, noise, timesteps


def apply_partial_points_source(
    batch: dict[str, Any],
    *,
    args: argparse.Namespace,
    segmentation_model: PointNetPlusPlusSegmentation | None = None,
) -> None:
    source = str(args.partial_points_source)
    if source == "scene":
        return
    if source == "segmentation":
        if segmentation_model is None:
            raise RuntimeError(
                "segmentation model is required for partial-points-source segmentation"
            )
        scene_points = batch.get("partial_points")
        if not isinstance(scene_points, torch.Tensor):
            raise KeyError("segmentation input requires partial_points in the batch")
        with torch.no_grad():
            scores = segmentation_model(scene_points).scores
            object_points = resample_object_points(
                scene_points,
                scores,
                point_count=int(args.segmentation_point_count),
                threshold=float(args.segmentation_threshold),
            )
        batch["partial_points"] = object_points
        batch["object_partial_points_world"] = object_points
        batch["object_bbox_center_world"] = _bbox_center(object_points)
        return
    if source == "segmentation_cache":
        object_points = batch.get("partial_points")
        object_center = batch.get("segmentation_object_center")
        if not isinstance(object_points, torch.Tensor) or not isinstance(
            object_center, torch.Tensor
        ):
            raise KeyError(
                "segmentation_cache input requires cached object points and centers"
            )
        batch["partial_points"] = object_points
        batch["object_partial_points_world"] = object_points
        batch["object_bbox_center_world"] = object_center
        return
    if source != "object":
        raise ValueError(f"unsupported partial points source: {source}")
    object_points = batch.get("object_partial_points_world")
    if not isinstance(object_points, torch.Tensor):
        object_points = batch.get("object_partial_points_camera")
    if not isinstance(object_points, torch.Tensor):
        raise KeyError(
            "--partial-points-source object requires object_partial_points_world "
            "or the legacy object_partial_points_camera "
            "in the packed dataset"
        )
    batch["partial_points"] = object_points


def apply_point_translation_normalization(batch: dict[str, Any], *, args: argparse.Namespace) -> None:
    mode = str(args.point_translation_normalization)
    if mode == "none":
        return
    if mode != "object_partial_bbox":
        raise ValueError(f"unsupported point translation normalization: {mode}")
    center = _object_partial_center(batch)
    batch["object_bbox_center_world"] = center
    # Preserve the legacy alias for camera-frame packed checkpoints.
    if "object_partial_center_camera" in batch:
        batch["object_center_camera"] = center
    for key in (
        "partial_points",
        "full_points",
        "object_partial_points_world",
        "gt_object_partial_points_world",
        "object_partial_points_camera",
    ):
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            batch[key] = value - center.unsqueeze(1)
    for key in ("wrist_translation",):
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            batch[key] = value - center
    for key in ("grasp_pose",):
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            updated = value.clone()
            updated[..., :3] = updated[..., :3] - center
            batch[key] = updated
    grasp_target = batch.get("grasp_target")
    if isinstance(grasp_target, torch.Tensor):
        updated = grasp_target.clone()
        updated[..., :3] = updated[..., :3] - center
        batch["grasp_target"] = updated


def _object_partial_center(batch: dict[str, Any]) -> torch.Tensor:
    stored = batch.get("object_bbox_center_world")
    if isinstance(stored, torch.Tensor):
        return stored
    stored = batch.get("object_partial_center_camera")
    if isinstance(stored, torch.Tensor):
        return stored
    object_points = batch.get("object_partial_points_world")
    if not isinstance(object_points, torch.Tensor):
        object_points = batch.get("object_partial_points_camera")
    if not isinstance(object_points, torch.Tensor):
        raise KeyError(
            "object_partial_bbox normalization requires world object points/center "
            "or their legacy camera-frame equivalents"
        )
    return _bbox_center(object_points)


def _bbox_center(points: torch.Tensor) -> torch.Tensor:
    return (points.amin(dim=1) + points.amax(dim=1)) * 0.5


def load_segmentation_model(
    args: argparse.Namespace,
    *,
    device: torch.device,
    point_scale_m: float | None = None,
) -> PointNetPlusPlusSegmentation | None:
    if str(args.partial_points_source) != "segmentation":
        return None
    checkpoint = torch.load(
        args.segmentation_checkpoint,
        map_location=device,
        weights_only=False,
    )
    checkpoint_normalization = checkpoint.get("normalization", {})
    checkpoint_point_scale = checkpoint_normalization.get("point_scale_m")
    if point_scale_m is not None and checkpoint_point_scale is not None:
        if not np.isclose(float(checkpoint_point_scale), float(point_scale_m)):
            raise ValueError(
                "segmentation checkpoint point_scale_m does not match the training dataset: "
                f"{checkpoint_point_scale} != {point_scale_m}"
            )
    config = dict(checkpoint.get("model_config", {}))
    allowed = {
        "point_dim",
        "hidden_dim",
        "first_center_count",
        "second_center_count",
        "dropout",
    }
    model = PointNetPlusPlusSegmentation(
        **{key: value for key, value in config.items() if key in allowed}
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    return model


def build_training_dataset(
    args: argparse.Namespace,
) -> torch.utils.data.Dataset:
    if is_robodex_world_rollout_dataset(args.packed_root):
        return RoboDexWorldRolloutDataset(
            args.packed_root,
            view=args.rollout_view,
            max_samples=args.max_samples,
            include_debug_fields=_requires_debug_fields(args),
            segmentation_cache_root=args.segmentation_cache_root,
        )
    return PackedDexGraspNetManoDataset(
        args.packed_root,
        max_samples=args.max_samples,
        include_debug_fields=_requires_debug_fields(args),
        segmentation_cache_root=args.segmentation_cache_root,
    )


def build_train_val_datasets(
    args: argparse.Namespace,
) -> tuple[
    torch.utils.data.Dataset,
    torch.utils.data.Dataset,
    PackedDexGraspNetManoDataset | RoboDexWorldRolloutDataset,
    str,
]:
    if is_robodex_world_rollout_dataset(args.packed_root):
        common = {
            "view": args.rollout_view,
            "max_samples": args.max_samples,
            "include_debug_fields": _requires_debug_fields(args),
            "segmentation_cache_root": args.segmentation_cache_root,
        }
        train_dataset = RoboDexWorldRolloutDataset(args.packed_root, split="train", **common)
        val_dataset = RoboDexWorldRolloutDataset(args.packed_root, split="val", **common)
        return train_dataset, val_dataset, train_dataset, "packed_split_id"
    split_path = args.packed_root / "arrays" / "split_id.npy"
    if split_path.is_file():
        train_dataset = PackedDexGraspNetManoDataset(
            args.packed_root,
            max_samples=args.max_samples,
            split="train",
            include_debug_fields=_requires_debug_fields(args),
            segmentation_cache_root=args.segmentation_cache_root,
        )
        val_dataset = PackedDexGraspNetManoDataset(
            args.packed_root,
            max_samples=args.max_samples,
            split="val",
            include_debug_fields=_requires_debug_fields(args),
            segmentation_cache_root=args.segmentation_cache_root,
        )
        return train_dataset, val_dataset, train_dataset, "packed_split_id"

    dataset = build_training_dataset(args)
    train_dataset, val_dataset = split_dataset(
        dataset,
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
    )
    return train_dataset, val_dataset, dataset, "random_val_fraction"


def _requires_debug_fields(args: argparse.Namespace) -> bool:
    return (
        str(args.partial_points_source) == "object"
        or (
            str(args.point_translation_normalization) == "object_partial_bbox"
            and str(args.partial_points_source) not in ("segmentation", "segmentation_cache")
        )
    )


def build_target_normalizer(
    args: argparse.Namespace,
    dataset: PackedDexGraspNetManoDataset | RoboDexWorldRolloutDataset,
) -> GraspTargetNormalizer:
    dataset_format = str(dataset.metadata.get("dataset_format", ""))
    is_raw_meter_v5 = dataset_format in {
        "grasp_generator_paired_mano_wrist_scene_contact_packed_v5",
        "grasp_generator_paired_mano_wrist_scene_contact_packed_v6",
        "grasp_generator_paired_mano_world_scene_contact_packed_v7",
        ROBODEX_WORLD_FORMAT,
        GRAB_ROBODEX_WORLD_FORMAT,
    }
    default_wrist_scale = 0.3 if is_raw_meter_v5 else dataset.normalizer.wrist_translation_scale_m
    default_pose_scale = float(np.pi) if is_raw_meter_v5 else dataset.normalizer.mano_pose_scale_rad
    wrist_scale = (
        float(args.target_wrist_translation_scale_m)
        if args.target_wrist_translation_scale_m is not None
        else float(default_wrist_scale)
    )
    pose_scale = (
        float(args.target_mano_pose_scale_rad)
        if args.target_mano_pose_scale_rad is not None
        else float(default_pose_scale)
    )
    return GraspTargetNormalizer(
        wrist_translation_scale_m=wrist_scale,
        mano_pose_scale_rad=pose_scale,
        hand_pose_scale_rad=pose_scale,
    )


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


def split_dataset(
    dataset: PackedDexGraspNetManoDataset,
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
    target_normalization: dict[str, Any],
    dataset_metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "normalization": normalization,
        "target_normalization": target_normalization,
        "dataset_format": dataset_metadata.get("dataset_format"),
        "mano_contract": mano_contract_from_dataset_metadata(dataset_metadata),
        "coordinate_contract": dataset_metadata.get("coordinate_contract"),
        "pointcloud_view": getattr(args, "rollout_view", None),
        "epoch": epoch,
        "metrics": metrics,
        "model_class": "grasp_generator.models.GraspGeneratorModel",
        "ablation_group": int(args.ablation_group),
        "posterior_points_source": str(args.posterior_points_source),
    }


def make_run_dir(output_root: Path, run_id: str | None) -> tuple[str, Path]:
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_id, output_root / run_id


def resolve_device(spec: str, *, local_rank: int = 0) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cpu")
    if spec == "cuda" and torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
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
    if args.grasp_pose_weight < 0.0 or args.hand_pose_weight < 0.0:
        raise ValueError("loss weights must be non-negative")
    if args.kl_weight < 0.0:
        raise ValueError("--kl-weight must be non-negative")
    if args.latent_alignment_weight < 0.0:
        raise ValueError("--latent-alignment-weight must be non-negative")
    if args.latent_logvar_alignment_weight < 0.0:
        raise ValueError("--latent-logvar-alignment-weight must be non-negative")
    if args.prior_denoise_weight < 0.0:
        raise ValueError("--prior-denoise-weight must be non-negative")
    if args.posterior_conditioning not in ("target_film", "full_feature_only"):
        raise ValueError("--posterior-conditioning must be target_film or full_feature_only")
    if args.posterior_points_source not in ("partial", "full"):
        raise ValueError("posterior_points_source must be partial or full")
    if args.partial_points_source == "segmentation":
        if args.segmentation_checkpoint is None:
            raise ValueError(
                "--segmentation-checkpoint is required when --partial-points-source segmentation"
            )
        if not args.segmentation_checkpoint.is_file():
            raise FileNotFoundError(
                f"--segmentation-checkpoint does not exist: {args.segmentation_checkpoint}"
            )
    elif args.segmentation_checkpoint is not None:
        raise ValueError(
            "--segmentation-checkpoint requires --partial-points-source segmentation"
        )
    if args.partial_points_source == "segmentation_cache":
        if args.segmentation_cache_root is None:
            raise ValueError(
                "--segmentation-cache-root is required when "
                "--partial-points-source segmentation_cache"
            )
        if not args.segmentation_cache_root.is_dir():
            raise FileNotFoundError(
                f"--segmentation-cache-root does not exist: {args.segmentation_cache_root}"
            )
    elif args.segmentation_cache_root is not None:
        raise ValueError(
            "--segmentation-cache-root requires --partial-points-source segmentation_cache"
        )
    if not 0.0 <= args.segmentation_threshold <= 1.0:
        raise ValueError("--segmentation-threshold must be in [0, 1]")
    if args.segmentation_point_count <= 0:
        raise ValueError("--segmentation-point-count must be positive")
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be positive")
    if args.val_prior_sample_steps < 0:
        raise ValueError("--val-prior-sample-steps must be non-negative")
    if args.val_prior_sample_batches < 0:
        raise ValueError("--val-prior-sample-batches must be non-negative")


def _apply_ablation_group(args: argparse.Namespace) -> None:
    group = int(args.ablation_group)
    args.posterior_points_source = "partial" if group == 1 else "full"
    if group in (1, 2):
        args.latent_alignment_weight = 0.0
        args.latent_logvar_alignment_weight = 0.0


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


def _unwrap_model(model: GraspGeneratorModel | DDP) -> GraspGeneratorModel:
    return model.module if isinstance(model, DDP) else model


if __name__ == "__main__":
    main()
