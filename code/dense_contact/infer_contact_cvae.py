from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from utils.common import binary_auprc, pearson_correlation, topk_recall
from utils.datasets import make_contact_dataset
from utils.models import ContactCVAEPointNet


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export dense contact maps from ContactCVAE.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--contact-root",
        "--grab-root",
        dest="contact_root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dense_contact/infer_contact_cvae"),
    )
    parser.add_argument(
        "--decode-mode",
        choices=("posterior", "prior-mean", "prior-sample"),
        default="prior-mean",
    )
    parser.add_argument("--local-feature-dim", type=int, default=None)
    parser.add_argument("--global-feature-dim", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--topk-ratio", type=float, default=None)
    parser.add_argument("--topk-min-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint.get("args", {})
    config = _resolve_config(args, train_args)

    sample_dataset = make_contact_dataset(args.contact_root)
    if args.sample_index < 0 or args.sample_index >= len(sample_dataset):
        raise ValueError(f"sample_index out of range for dataset length {len(sample_dataset)}")
    sample = sample_dataset[args.sample_index]

    model = ContactCVAEPointNet(
        local_feature_dim=config["local_feature_dim"],
        global_feature_dim=config["global_feature_dim"],
        latent_dim=config["latent_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    center, scale = _normalization_params(sample.obj_points)
    normalized_points = _normalize_points(sample.obj_points, center, scale)
    scores = _predict_full_surface_scores(
        model,
        normalized_points,
        sample.target_heatmap,
        decode_mode=args.decode_mode,
        batch_size=args.batch_size,
        device=device,
    )

    export_dir = args.output_dir / f"{args.sample_index:06d}_{sample.object_id}_{sample.sample_id}"
    export_dir.mkdir(parents=True, exist_ok=True)
    ply_path = export_dir / "contact_cvae_heatmap.ply"
    npz_path = export_dir / "contact_cvae_affordance.npz"
    metadata_path = export_dir / "metadata.json"
    _write_heatmap_point_cloud(ply_path, sample.obj_points, scores)
    np.savez_compressed(
        npz_path,
        points=sample.obj_points.astype(np.float32, copy=False),
        normals=sample.obj_normals.astype(np.float32, copy=False),
        faces=sample.obj_faces.astype(np.int64, copy=False),
        affordance=scores.astype(np.float32, copy=False),
        target_heatmap=sample.target_heatmap.astype(np.float32, copy=False),
        normalization_center=center.astype(np.float32, copy=False),
        normalization_scale=np.asarray(scale, dtype=np.float32),
    )
    topk_ratio = config["topk_ratio"] if args.topk_ratio is None else args.topk_ratio
    metrics = _compute_metrics(sample.target_heatmap, scores, topk_ratio, args.topk_min_count)
    metadata = {
        "checkpoint": str(args.checkpoint),
        "contact_root": str(args.contact_root),
        "sample_index": args.sample_index,
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "decode_mode": args.decode_mode,
        "point_count": int(sample.obj_points.shape[0]),
        "config": config,
        "metrics": metrics,
        "exports": {
            "affordance_heatmap": ply_path.name,
            "affordance_npz": npz_path.name,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"export_dir": str(export_dir), **metadata}


@torch.no_grad()
def _predict_full_surface_scores(
    model: ContactCVAEPointNet,
    normalized_points: np.ndarray,
    target_heatmap: np.ndarray,
    *,
    decode_mode: str,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    points = torch.from_numpy(normalized_points).unsqueeze(0).to(device)
    local_features, global_feature = model.encode_condition(points)
    if decode_mode == "posterior":
        target = torch.from_numpy(target_heatmap.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        posterior_mu, _ = model.encode_posterior(points, target)
        latent = posterior_mu
    else:
        latent = torch.zeros(
            1,
            model.latent_dim,
            dtype=points.dtype,
            device=device,
        )
        if decode_mode == "prior-sample":
            latent = torch.randn_like(latent)

    all_scores: list[np.ndarray] = []
    for start in tqdm(range(0, normalized_points.shape[0], batch_size), desc="decode surface"):
        stop = min(normalized_points.shape[0], start + batch_size)
        logits = model.decode_features(
            local_features[:, start:stop],
            global_feature,
            latent,
        )
        all_scores.append(torch.sigmoid(logits).squeeze(0).cpu().numpy())
    return np.concatenate(all_scores, axis=0).astype(np.float32, copy=False)


def _resolve_config(args: argparse.Namespace, train_args: dict[str, Any]) -> dict[str, Any]:
    return {
        "local_feature_dim": _arg_or_checkpoint(
            args.local_feature_dim,
            train_args,
            "local_feature_dim",
        ),
        "global_feature_dim": _arg_or_checkpoint(
            args.global_feature_dim,
            train_args,
            "global_feature_dim",
        ),
        "latent_dim": _arg_or_checkpoint(args.latent_dim, train_args, "latent_dim"),
        "topk_ratio": args.topk_ratio if args.topk_ratio is not None else train_args.get(
            "topk_ratio",
            0.05,
        ),
    }


def _arg_or_checkpoint(value: Any, train_args: dict[str, Any], key: str) -> Any:
    if value is not None:
        return value
    if key not in train_args:
        raise KeyError(f"Missing {key} in checkpoint args; pass --{key.replace('_', '-')}")
    return train_args[key]


def _compute_metrics(
    target: np.ndarray,
    scores: np.ndarray,
    topk_ratio: float,
    topk_min_count: int,
) -> dict[str, float]:
    labels = (target > 0.0).astype(np.float32)
    k = max(topk_min_count, int(round(topk_ratio * scores.shape[0])))
    return {
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "target_mean": float(np.mean(target)),
        "auprc": binary_auprc(labels, scores),
        "topk_recall": topk_recall(labels, scores, k=k),
        "heatmap_correlation": pearson_correlation(target, scores),
    }


def _write_heatmap_point_cloud(path: Path, points: np.ndarray, scores: np.ndarray) -> None:
    colors = _heatmap_to_rgba(scores)
    trimesh.points.PointCloud(vertices=points.astype(np.float32, copy=False), colors=colors).export(path)


def _heatmap_to_rgba(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float32), 0.0, 1.0)
    red = np.round(255.0 * clipped).astype(np.uint8)
    green = np.round(180.0 * clipped).astype(np.uint8)
    blue = np.round(255.0 * (1.0 - clipped)).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    return np.stack([red, green, blue, alpha], axis=1)


def _normalization_params(points: np.ndarray) -> tuple[np.ndarray, float]:
    bbox_min = np.min(points, axis=0)
    bbox_max = np.max(points, axis=0)
    center = ((bbox_min + bbox_max) * 0.5).astype(np.float32, copy=False)
    scale = float(np.max(bbox_max - bbox_min))
    if scale <= 0.0:
        raise ValueError("Cannot normalize a degenerate point cloud")
    return center, scale


def _normalize_points(points: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return ((points - center[None, :]) / scale).astype(np.float32, copy=False)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


if __name__ == "__main__":
    main()
