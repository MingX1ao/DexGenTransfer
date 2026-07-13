from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.datasets.ply import write_colored_point_cloud_ply
from grasp_generator.models import ContactMapHead, GraspGeneratorModel
from grasp_generator.scripts.train.train_grasp_generator import (
    apply_partial_points_source,
    apply_point_translation_normalization,
)


PARTIAL_COLOR = (80, 170, 255)
FULL_COLOR = (180, 180, 180)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export contact-head prediction PLYs for validation."
    )
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        default=None,
        help="Override backbone checkpoint. Defaults to the path stored in contact checkpoint.",
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="val",
        help="Packed dataset split to export. Defaults to val.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--backbone-weights",
        choices=("ema", "model"),
        default=None,
        help="Backbone weights to load. Defaults to contact checkpoint training args.",
    )
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_contact_predictions(build_arg_parser().parse_args())


@torch.no_grad()
def export_contact_predictions(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    device = _resolve_device(str(args.device))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    contact_checkpoint = torch.load(args.contact_checkpoint, map_location=device, weights_only=False)
    backbone_checkpoint_path = _resolve_backbone_checkpoint_path(args, contact_checkpoint)
    backbone_checkpoint = torch.load(backbone_checkpoint_path, map_location=device, weights_only=False)
    posterior_conditioning = _resolve_posterior_conditioning(
        contact_checkpoint,
        backbone_checkpoint,
        requested=str(args.posterior_conditioning),
    )
    backbone_weights = _resolve_backbone_weights(args, contact_checkpoint)
    partial_points_source = _checkpoint_contract(contact_checkpoint, "partial_points_source")
    point_translation_normalization = _checkpoint_contract(
        contact_checkpoint,
        "point_translation_normalization",
    )

    dataset = PackedDexGraspNetManoDataset(
        args.packed_root,
        include_metadata=True,
        include_debug_fields=True,
        include_contact_fields=True,
        split=None if args.split == "all" else str(args.split),
    )
    backbone = GraspGeneratorModel(posterior_conditioning=posterior_conditioning).to(device)
    _load_backbone_checkpoint(backbone, backbone_checkpoint, weights=backbone_weights)
    backbone.eval()

    head = _make_contact_head(contact_checkpoint).to(device)
    head.load_state_dict(contact_checkpoint["contact_head_state_dict"])
    head.eval()

    selected = _select_indices(
        len(dataset),
        start_index=int(args.start_index),
        max_samples=int(args.max_samples),
    )
    records = []
    iterator = tqdm(
        selected,
        desc="contact exports",
        unit="sample",
        disable=bool(args.no_progress),
    )
    for index in iterator:
        sample = dataset[index]
        records.append(
            _export_one_sample(
                sample=sample,
                sample_index=index,
                backbone=backbone,
                head=head,
                output_dir=output_dir / _sample_dir_name(index, sample),
                device=device,
                partial_points_source=partial_points_source,
                point_translation_normalization=point_translation_normalization,
            )
        )

    manifest = {
        "contact_checkpoint": args.contact_checkpoint.resolve().as_posix(),
        "backbone_checkpoint": backbone_checkpoint_path.resolve().as_posix(),
        "packed_root": args.packed_root.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": str(args.split),
        "start_index": int(args.start_index),
        "start_index_note": "Index is relative to the selected packed split.",
        "max_samples": int(args.max_samples),
        "device": str(device),
        "backbone_weights": backbone_weights,
        "posterior_conditioning": posterior_conditioning,
        "partial_points_source": partial_points_source,
        "point_translation_normalization": point_translation_normalization,
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    return manifest


def _export_one_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    backbone: GraspGeneratorModel,
    head: ContactMapHead,
    output_dir: Path,
    device: torch.device,
    partial_points_source: str,
    point_translation_normalization: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    batch = {
        key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    contact_points = batch["partial_points"]
    apply_partial_points_source(
        batch,
        args=argparse.Namespace(partial_points_source=partial_points_source),
    )
    if point_translation_normalization != "none":
        apply_point_translation_normalization(
            batch,
            args=argparse.Namespace(
                point_translation_normalization=point_translation_normalization,
            ),
        )
        contact_points = contact_points - batch["object_center_camera"].unsqueeze(1)
    backbone_points = batch["partial_points"].to(device)
    contact_points = contact_points.to(device)
    with torch.inference_mode():
        encoded = backbone.encoder(backbone_points)
        prior = backbone.prior_encoder(
            partial_feature=encoded.latent_input,
            sample_latent=False,
        )
        output = head(
            points=contact_points,
            condition_feature=encoded.latent_input,
            prior_mu=prior.mu,
        )
    scores = output.scores.squeeze(0).detach().cpu().numpy().astype(np.float32)
    logits = output.logits.squeeze(0).detach().cpu().numpy().astype(np.float32)
    target = sample["contact_target"].detach().cpu().numpy().astype(np.float32)
    distance = sample["contact_distance_m"].detach().cpu().numpy().astype(np.float32)
    partial_camera = sample["partial_points_raw"].detach().cpu().numpy().astype(np.float32)
    full_camera = sample["full_points_raw"].detach().cpu().numpy().astype(np.float32)
    object_t_camera = sample["object_T_camera"].detach().cpu().numpy().astype(np.float32)
    partial_object = _transform_points(object_t_camera, partial_camera)
    full_object = sample["full_points_object"].detach().cpu().numpy().astype(np.float32)

    paths = {
        "partial_camera": output_dir / "scene_partial_points_camera.ply",
        "full_camera": output_dir / "object_full_points_camera.ply",
        "partial_object": output_dir / "scene_partial_points_object.ply",
        "full_object": output_dir / "object_full_points_object.ply",
        "gt_contact_camera": output_dir / "contact_gt_camera.ply",
        "gt_contact_object": output_dir / "contact_gt_object.ply",
        "pred_contact_camera": output_dir / "contact_pred_camera.ply",
        "pred_contact_object": output_dir / "contact_pred_object.ply",
        "abs_error_camera": output_dir / "contact_abs_error_camera.ply",
        "abs_error_object": output_dir / "contact_abs_error_object.ply",
    }
    write_colored_point_cloud_ply(
        paths["partial_camera"],
        partial_camera,
        _solid_colors(partial_camera.shape[0], PARTIAL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["full_camera"],
        full_camera,
        _solid_colors(full_camera.shape[0], FULL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["partial_object"],
        partial_object,
        _solid_colors(partial_object.shape[0], PARTIAL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["full_object"],
        full_object,
        _solid_colors(full_object.shape[0], FULL_COLOR),
    )
    write_colored_point_cloud_ply(paths["gt_contact_camera"], partial_camera, _heatmap_colors(target))
    write_colored_point_cloud_ply(paths["gt_contact_object"], partial_object, _heatmap_colors(target))
    write_colored_point_cloud_ply(paths["pred_contact_camera"], partial_camera, _heatmap_colors(scores))
    write_colored_point_cloud_ply(paths["pred_contact_object"], partial_object, _heatmap_colors(scores))
    abs_error = np.abs(scores - target)
    write_colored_point_cloud_ply(paths["abs_error_camera"], partial_camera, _heatmap_colors(abs_error))
    write_colored_point_cloud_ply(paths["abs_error_object"], partial_object, _heatmap_colors(abs_error))

    metrics = _contact_metrics(scores=scores, target=target, distance=distance)
    metadata = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample.get("dataset_index", sample_index)),
        "object_code": str(sample.get("object_code", "")),
        "grasp_index": int(sample.get("grasp_index", -1)),
        "partial_points_source": partial_points_source,
        "point_translation_normalization": point_translation_normalization,
        "backbone_point_count": int(backbone_points.shape[1]),
        "contact_point_count": int(contact_points.shape[1]),
        "score_min": float(np.min(scores)) if scores.size else 0.0,
        "score_max": float(np.max(scores)) if scores.size else 0.0,
        "score_mean": float(np.mean(scores)) if scores.size else 0.0,
        "logit_min": float(np.min(logits)) if logits.size else 0.0,
        "logit_max": float(np.max(logits)) if logits.size else 0.0,
        "target_max": float(np.max(target)) if target.size else 0.0,
        "target_mean": float(np.mean(target)) if target.size else 0.0,
        "distance_min_m": float(np.min(distance)) if distance.size else 0.0,
        "distance_mean_m": float(np.mean(distance)) if distance.size else 0.0,
        "metrics": metrics,
        "ply_files": {key: path.as_posix() for key, path in sorted(paths.items())},
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _make_contact_head(checkpoint: dict[str, Any]) -> ContactMapHead:
    config = dict(checkpoint.get("contact_head_config", {}))
    allowed = {
        "point_dim",
        "condition_dim",
        "latent_dim",
        "hidden_dim",
        "num_layers",
        "dropout",
    }
    return ContactMapHead(**{key: value for key, value in config.items() if key in allowed})


def _resolve_backbone_checkpoint_path(
    args: argparse.Namespace,
    contact_checkpoint: dict[str, Any],
) -> Path:
    if args.backbone_checkpoint is not None:
        path = args.backbone_checkpoint
    else:
        stored = contact_checkpoint.get("backbone_checkpoint")
        if not stored:
            checkpoint_args = contact_checkpoint.get("args", {})
            if isinstance(checkpoint_args, dict):
                stored = checkpoint_args.get("backbone_checkpoint")
        if not stored:
            raise ValueError(
                "contact checkpoint does not store a backbone checkpoint; "
                "pass --backbone-checkpoint"
            )
        path = Path(str(stored))
    if not path.is_file():
        raise FileNotFoundError(f"backbone checkpoint does not exist: {path}")
    return path


def _resolve_backbone_weights(
    args: argparse.Namespace,
    contact_checkpoint: dict[str, Any],
) -> str:
    if args.backbone_weights is not None:
        return str(args.backbone_weights)
    checkpoint_args = contact_checkpoint.get("args", {})
    if isinstance(checkpoint_args, dict):
        value = checkpoint_args.get("weights")
        if value in ("ema", "model"):
            return str(value)
    return "ema"


def _checkpoint_contract(checkpoint: dict[str, Any], key: str) -> str:
    value = checkpoint.get(key)
    if value is None:
        checkpoint_args = checkpoint.get("args", {})
        if isinstance(checkpoint_args, dict):
            value = checkpoint_args.get(key)
    if value is None:
        raise KeyError(f"contact checkpoint does not store {key}")
    return str(value)


def _resolve_posterior_conditioning(
    contact_checkpoint: dict[str, Any],
    backbone_checkpoint: dict[str, Any],
    *,
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    value = contact_checkpoint.get("posterior_conditioning")
    if value in ("target_film", "full_feature_only"):
        return str(value)
    for checkpoint in (contact_checkpoint, backbone_checkpoint):
        checkpoint_args = checkpoint.get("args", {})
        if isinstance(checkpoint_args, dict):
            value = checkpoint_args.get("posterior_conditioning")
            if value in ("target_film", "full_feature_only"):
                return str(value)
    return "target_film"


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


def _contact_metrics(
    *,
    scores: np.ndarray,
    target: np.ndarray,
    distance: np.ndarray,
) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    distance = np.asarray(distance, dtype=np.float32).reshape(-1)
    if scores.shape != target.shape:
        raise ValueError("scores and target must share shape")
    if distance.shape != target.shape:
        raise ValueError("distance and target must share shape")
    centered_scores = scores - float(np.mean(scores))
    centered_target = target - float(np.mean(target))
    denominator = float(np.linalg.norm(centered_scores) * np.linalg.norm(centered_target))
    correlation = 0.0 if denominator <= 1e-12 else float(np.dot(centered_scores, centered_target) / denominator)
    k = max(1, int(round(scores.shape[0] * 0.05)))
    topk = np.argpartition(-scores, kth=k - 1)[:k]
    positives = target > 0.5
    positive_count = int(np.count_nonzero(positives))
    topk_recall = (
        float(np.count_nonzero(positives[topk]) / max(positive_count, 1))
        if scores.size
        else 0.0
    )
    return {
        "mse": float(np.mean(np.square(scores - target))) if scores.size else 0.0,
        "mae": float(np.mean(np.abs(scores - target))) if scores.size else 0.0,
        "heatmap_correlation": correlation,
        "top5pct_recall_at_target_gt_0_5": topk_recall,
        "top5pct_distance_m": float(np.mean(distance[topk])) if scores.size else 0.0,
        "target_positive_count_gt_0_5": float(positive_count),
    }


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    values = np.clip(values, 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], count, axis=0)


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _sample_dir_name(index: int, sample: dict[str, Any]) -> str:
    object_code = str(sample.get("object_code", "object")).replace("/", "_")
    grasp_index = int(sample.get("grasp_index", -1))
    return f"sample_{index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _select_indices(dataset_size: int, *, start_index: int, max_samples: int) -> list[int]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if start_index >= dataset_size:
        raise IndexError(f"--start-index {start_index} out of range for {dataset_size} samples")
    return list(range(start_index, min(dataset_size, start_index + max_samples)))


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.contact_checkpoint.is_file():
        raise FileNotFoundError(f"--contact-checkpoint does not exist: {args.contact_checkpoint}")
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")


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


if __name__ == "__main__":
    main()
