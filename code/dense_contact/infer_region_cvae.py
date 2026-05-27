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
from utils.datasets import GrabContactMapDataset, GrabContactRegionSetDataset
from utils.models import RegionConditionedAffordanceCVAE


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export dense affordance from a trained region CVAE.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--grab-root", type=Path, default=Path("data/contactmap/GRAB/data_extract"))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dense_contact/infer_region_cvae"))
    parser.add_argument(
        "--region-cache-dir",
        type=Path,
        default=Path("outputs/dense_contact/cache/grab_region_sets"),
    )
    parser.add_argument("--object-point-count", type=int, default=None)
    parser.add_argument("--max-regions-per-sample", type=int, default=None)
    parser.add_argument("--region-point-count", type=int, default=None)
    parser.add_argument("--topk-ratio", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-region-vertices", type=int, default=None)
    parser.add_argument("--feature-dim", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--local-neighbor-count", type=int, default=None)
    parser.add_argument("--local-feature-dim", type=int, default=None)
    parser.add_argument("--decode-mode", choices=("posterior", "prior"), default="posterior")
    parser.add_argument("--batch-size", type=int, default=8192)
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

    sample_dataset = GrabContactMapDataset(args.grab_root)
    if args.sample_index < 0 or args.sample_index >= len(sample_dataset):
        raise ValueError(f"sample_index out of range for dataset length {len(sample_dataset)}")
    sample = sample_dataset[args.sample_index]

    region_dataset = GrabContactRegionSetDataset(
        str(args.grab_root),
        sample_indices=[args.sample_index],
        topk_ratio=config["topk_ratio"],
        threshold=config["threshold"],
        min_region_vertices=config["min_region_vertices"],
        max_regions_per_sample=config["max_regions_per_sample"],
        object_point_count=config["object_point_count"],
        region_point_count=config["region_point_count"],
        query_point_count=1,
        positive_query_ratio=1.0,
        far_query_ratio=0.0,
        region_cache_dir=args.region_cache_dir,
        seed=args.seed,
    )
    condition = region_dataset[0]
    model = RegionConditionedAffordanceCVAE(
        point_dim=6,
        feature_dim=config["feature_dim"],
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        local_neighbor_count=config["local_neighbor_count"],
        local_feature_dim=config["local_feature_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scores = _predict_full_surface_scores(
        model,
        condition,
        sample.obj_points,
        sample.obj_normals,
        decode_mode=args.decode_mode,
        batch_size=args.batch_size,
        device=device,
    )
    export_dir = args.output_dir / f"{args.sample_index:06d}_{sample.object_id}_{sample.sample_id}"
    export_dir.mkdir(parents=True, exist_ok=True)
    ply_path = export_dir / "affordance_heatmap.ply"
    npz_path = export_dir / "affordance.npz"
    metadata_path = export_dir / "metadata.json"
    _write_heatmap_point_cloud(ply_path, sample.obj_points, scores)
    np.savez_compressed(
        npz_path,
        points=sample.obj_points.astype(np.float32, copy=False),
        normals=sample.obj_normals.astype(np.float32, copy=False),
        faces=sample.obj_faces.astype(np.int64, copy=False),
        affordance=scores.astype(np.float32, copy=False),
        target_heatmap=sample.target_heatmap.astype(np.float32, copy=False),
        region_vertex_indices=condition["region_vertex_indices"].numpy().astype(np.int64, copy=False),
        normalization_center=condition["normalization_center"].numpy().astype(np.float32, copy=False),
        normalization_scale=np.asarray(condition["normalization_scale"].item(), dtype=np.float32),
    )
    metrics = _compute_metrics(sample.target_heatmap, scores, config["topk_ratio"], args.topk_min_count)
    metadata = {
        "checkpoint": str(args.checkpoint),
        "grab_root": str(args.grab_root),
        "sample_index": args.sample_index,
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "decode_mode": args.decode_mode,
        "region_count": int(condition["region_count"]),
        "point_count": int(sample.obj_points.shape[0]),
        "config": config,
        "metrics": metrics,
        "exports": {
            "affordance_heatmap": ply_path.name,
            "affordance_npz": npz_path.name,
        },
        "region_metadata": condition["region_metadata"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"export_dir": str(export_dir), **metadata}


@torch.no_grad()
def _predict_full_surface_scores(
    model: RegionConditionedAffordanceCVAE,
    condition: dict[str, Any],
    points: np.ndarray,
    normals: np.ndarray,
    *,
    decode_mode: str,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    object_points = condition["object_points"].unsqueeze(0).to(device)
    object_normals = condition["object_normals"].unsqueeze(0).to(device)
    region_points = condition["region_points"].unsqueeze(0).to(device)
    region_normals = condition["region_normals"].unsqueeze(0).to(device)
    region_mask = condition["region_mask"].unsqueeze(0).to(device)
    center = condition["normalization_center"].numpy()
    scale = float(condition["normalization_scale"])
    normalized_points = ((points - center[None, :]) / scale).astype(np.float32)
    all_scores: list[np.ndarray] = []
    use_posterior = decode_mode == "posterior"
    for start in tqdm(range(0, points.shape[0], batch_size), desc="decode surface"):
        stop = min(points.shape[0], start + batch_size)
        query_points = torch.from_numpy(normalized_points[start:stop]).unsqueeze(0).to(device)
        query_normals = torch.from_numpy(normals[start:stop]).unsqueeze(0).to(device)
        output = model(
            object_points,
            object_normals,
            region_points,
            region_normals,
            region_mask,
            query_points,
            query_normals,
            sample_latent=False,
            use_posterior=use_posterior,
        )
        all_scores.append(torch.sigmoid(output.query_logits).squeeze(0).cpu().numpy())
    return np.concatenate(all_scores, axis=0).astype(np.float32, copy=False)


def _resolve_config(args: argparse.Namespace, train_args: dict[str, Any]) -> dict[str, Any]:
    return {
        "object_point_count": _arg_or_checkpoint(args.object_point_count, train_args, "object_point_count"),
        "max_regions_per_sample": _arg_or_checkpoint(
            args.max_regions_per_sample,
            train_args,
            "max_regions_per_sample",
        ),
        "region_point_count": _arg_or_checkpoint(args.region_point_count, train_args, "region_point_count"),
        "topk_ratio": _arg_or_checkpoint(args.topk_ratio, train_args, "topk_ratio"),
        "threshold": args.threshold if args.threshold is not None else train_args.get("threshold"),
        "min_region_vertices": _arg_or_checkpoint(
            args.min_region_vertices,
            train_args,
            "min_region_vertices",
        ),
        "feature_dim": _arg_or_checkpoint(args.feature_dim, train_args, "feature_dim"),
        "latent_dim": _arg_or_checkpoint(args.latent_dim, train_args, "latent_dim"),
        "hidden_dim": _arg_or_checkpoint(args.hidden_dim, train_args, "hidden_dim"),
        "local_neighbor_count": _arg_or_checkpoint(
            args.local_neighbor_count,
            train_args,
            "local_neighbor_count",
        ),
        "local_feature_dim": _arg_or_checkpoint(
            args.local_feature_dim,
            train_args,
            "local_feature_dim",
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


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


if __name__ == "__main__":
    main()
