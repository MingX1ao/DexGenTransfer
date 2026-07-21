from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset, RoboDexWorldRolloutDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import is_robodex_world_rollout_dataset
from grasp_generator.datasets.ply import write_colored_point_cloud_ply
from grasp_generator.models import PointNetPlusPlusSegmentation, resample_object_points
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)


OBJECT_COLOR = (235, 95, 60)
BACKGROUND_COLOR = (95, 145, 230)
RESAMPLED_COLOR = (80, 220, 130)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export point segmentation prediction PLYs.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--resample-points", type=int, default=2048)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_predictions(build_arg_parser().parse_args())


@torch.no_grad()
def export_predictions(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    device = _resolve_device(str(args.device))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    world_dataset = is_robodex_world_rollout_dataset(args.packed_root)
    dataset_class = RoboDexWorldRolloutDataset if world_dataset else PackedDexGraspNetManoDataset
    dataset = dataset_class(
        args.packed_root,
        **({"view": "fused"} if world_dataset else {}),
        include_debug_fields=True,
        include_semantic_fields=True,
        split=None if args.split == "all" else str(args.split),
    )
    model = _make_model(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    selected = select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )
    records = []
    iterator = tqdm(selected, desc="segmentation exports", unit="sample", disable=bool(args.no_progress))
    for index in iterator:
        sample = dataset[index]
        records.append(
            _export_one_sample(
                sample=sample,
                sample_index=index,
                model=model,
                output_dir=output_dir / _sample_dir_name(index, sample),
                device=device,
                threshold=float(args.threshold),
                resample_points=int(args.resample_points),
            )
        )
    manifest = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "packed_root": args.packed_root.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": str(args.split),
        "num_objects": int(args.num_objects),
        "grasps_per_object": int(args.grasps_per_object),
        "seed": int(args.seed),
        "threshold": float(args.threshold),
        "resample_points": int(args.resample_points),
        "device": str(device),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    return manifest


def _export_one_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    model: PointNetPlusPlusSegmentation,
    output_dir: Path,
    device: torch.device,
    threshold: float,
    resample_points: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    points = sample["partial_points"].unsqueeze(0).to(device)
    output = model(points)
    scores = output.scores.squeeze(0).detach().cpu().numpy().astype(np.float32)
    labels = (sample["point_semantic"].detach().cpu().numpy().astype(np.int64) == 1)
    predictions = scores >= float(threshold)
    scene_points = sample["partial_points_raw"].detach().cpu().numpy().astype(np.float32)
    object_oracle = sample[
        "gt_object_partial_points_world"
        if "gt_object_partial_points_world" in sample
        else "object_partial_points_camera"
    ].detach().cpu().numpy().astype(np.float32)
    resampled = resample_object_points(
        points,
        output.scores,
        point_count=int(resample_points),
        threshold=float(threshold),
    ).squeeze(0).detach().cpu().numpy().astype(np.float32)

    paths = {
        "gt_mask": output_dir / "scene_gt_object_mask.ply",
        "pred_mask": output_dir / "scene_pred_object_mask.ply",
        "probability": output_dir / "scene_object_probability.ply",
        "oracle_object_partial": output_dir / "oracle_object_partial.ply",
        "pred_object_resampled": output_dir / "pred_object_partial_resampled.ply",
    }
    write_colored_point_cloud_ply(paths["gt_mask"], scene_points, _mask_colors(labels))
    write_colored_point_cloud_ply(paths["pred_mask"], scene_points, _mask_colors(predictions))
    write_colored_point_cloud_ply(paths["probability"], scene_points, _heatmap_colors(scores))
    write_colored_point_cloud_ply(
        paths["oracle_object_partial"],
        object_oracle,
        _solid_colors(object_oracle.shape[0], OBJECT_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["pred_object_resampled"],
        resampled,
        _solid_colors(resampled.shape[0], RESAMPLED_COLOR),
    )

    metrics = _metrics(predictions=predictions, labels=labels, scores=scores)
    metadata = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample.get("dataset_index", sample_index)),
        "object_code": str(sample.get("object_code", "")),
        "grasp_index": int(sample.get("grasp_index", -1)),
        "score_min": float(np.min(scores)) if scores.size else 0.0,
        "score_max": float(np.max(scores)) if scores.size else 0.0,
        "score_mean": float(np.mean(scores)) if scores.size else 0.0,
        "object_ratio": float(np.mean(labels.astype(np.float32))) if labels.size else 0.0,
        "predicted_object_ratio": float(np.mean(predictions.astype(np.float32))) if predictions.size else 0.0,
        "metrics": metrics,
        "pointcloud_view": "fused" if "partial_points_world" in sample else "legacy",
        "ply_files": {key: path.as_posix() for key, path in sorted(paths.items())},
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _make_model(checkpoint: dict[str, Any]) -> PointNetPlusPlusSegmentation:
    config = dict(checkpoint.get("model_config", {}))
    allowed = {"point_dim", "hidden_dim", "first_center_count", "second_center_count", "dropout"}
    return PointNetPlusPlusSegmentation(**{key: value for key, value in config.items() if key in allowed})


def _metrics(*, predictions: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=bool).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    tp = int(np.count_nonzero(predictions & labels))
    fp = int(np.count_nonzero(predictions & ~labels))
    fn = int(np.count_nonzero(~predictions & labels))
    tn = int(np.count_nonzero(~predictions & ~labels))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    iou = float(tp / max(tp + fp + fn, 1))
    accuracy = float((tp + tn) / max(predictions.size, 1))
    k = min(max(1, int(np.count_nonzero(labels))), scores.shape[0])
    topk = np.argpartition(-scores, kth=k - 1)[:k] if scores.size else np.array([], dtype=np.int64)
    topk_purity = float(np.mean(labels[topk].astype(np.float32))) if topk.size else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "top_object_count_purity": topk_purity,
        "true_positive": float(tp),
        "false_positive": float(fp),
        "false_negative": float(fn),
        "true_negative": float(tn),
    }


def _mask_colors(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    colors = np.empty((mask.shape[0], 3), dtype=np.uint8)
    colors[mask] = np.asarray(OBJECT_COLOR, dtype=np.uint8)
    colors[~mask] = np.asarray(BACKGROUND_COLOR, dtype=np.uint8)
    return colors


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


def _sample_dir_name(index: int, sample: dict[str, Any]) -> str:
    object_code = str(sample.get("object_code", "object")).replace("/", "_")
    grasp_index = int(sample.get("grasp_index", -1))
    return f"sample_{index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"--checkpoint does not exist: {args.checkpoint}")
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if args.num_objects <= 0:
        raise ValueError("--num-objects must be positive")
    if args.grasps_per_object <= 0:
        raise ValueError("--grasps-per-object must be positive")
    if not (0.0 <= float(args.threshold) <= 1.0):
        raise ValueError("--threshold must be in [0, 1]")
    if args.resample_points <= 0:
        raise ValueError("--resample-points must be positive")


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
