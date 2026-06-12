from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from contact_adapter.dataset.training_dataset import ContactAdapterTrainingDataset
from dense_contact.utils.common import binary_auprc, pearson_correlation, topk_recall
from dense_contact.utils.models import ContactCVAEPointNet


DecodeMode = Literal["prior-mean", "prior-sample", "posterior"]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a dense_contact ContactCVAE checkpoint on contact_adapter "
            "derived local-contact samples."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/contact_adapter/eval_contact_cvae_baseline"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="Dataset splits to evaluate. Use 'all' to evaluate every manifest row.",
    )
    parser.add_argument(
        "--decode-mode",
        choices=("prior-mean", "prior-sample", "posterior"),
        default="prior-mean",
        help=(
            "prior-mean is the label-free generator used at inference time; "
            "posterior uses target labels and is only a reconstruction diagnostic."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--topk-ratio", type=float, default=None)
    parser.add_argument("--topk-min-count", type=int, default=32)
    parser.add_argument("--export-visualizations", type=int, default=24)
    parser.add_argument(
        "--visualize-splits",
        nargs="+",
        default=["val", "test", "train"],
        help="Splits eligible for PLY export. Use 'all' to export from any split.",
    )
    parser.add_argument("--local-feature-dim", type=int, default=None)
    parser.add_argument("--global-feature-dim", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    run(build_arg_parser().parse_args())


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive when set")
    if args.export_visualizations < 0:
        raise ValueError("--export-visualizations must be non-negative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint.get("args", {})
    model_config = resolve_model_config(args, train_args)
    topk_ratio = (
        float(args.topk_ratio)
        if args.topk_ratio is not None
        else float(train_args.get("topk_ratio", 0.05))
    )
    if topk_ratio <= 0.0:
        raise ValueError("--topk-ratio must be positive")

    split_arg = normalize_split_arg(args.splits)
    dataset = ContactAdapterTrainingDataset(
        args.dataset_root,
        split=split_arg,
        label_kind="both",
        include_world_points=True,
        max_samples=args.max_samples,
    )
    if len(dataset) == 0:
        raise RuntimeError("selected evaluation dataset is empty")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    model = ContactCVAEPointNet(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    run_id, run_dir = make_run_dir(args.output_root, args.checkpoint)
    run_dir.mkdir(parents=True, exist_ok=False)
    predictions_dir = run_dir / "predictions"
    visualizations_dir = run_dir / "visualizations"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    if args.export_visualizations > 0:
        visualizations_dir.mkdir(parents=True, exist_ok=True)

    evaluator = EvaluationAccumulator(
        topk_ratio=topk_ratio,
        topk_min_count=args.topk_min_count,
    )
    visualize_splits = normalize_visualize_splits(args.visualize_splits)
    exported_visualizations = 0
    exported_visualization_objects: set[str] = set()
    prediction_rows: list[dict[str, Any]] = []

    for batch_index, batch in enumerate(tqdm(loader, desc="evaluate")):
        points = batch["points"].to(device)
        target_heatmap = batch["target_heatmap"].to(device)
        target_binary = batch["target_binary"].to(device)
        scores = predict_scores(
            model,
            points,
            target_heatmap,
            decode_mode=args.decode_mode,
        )
        scores_np = scores.detach().cpu().numpy().astype(np.float32, copy=False)
        labels_np = target_binary.detach().cpu().numpy().astype(np.float32, copy=False)
        heatmap_np = target_heatmap.detach().cpu().numpy().astype(np.float32, copy=False)
        points_np = batch["points"].detach().cpu().numpy().astype(np.float32, copy=False)
        world_points_np = (
            batch["points_world"].detach().cpu().numpy().astype(np.float32, copy=False)
        )

        batch_rows = write_prediction_npz(
            predictions_dir,
            batch,
            scores_np,
            topk_ratio=topk_ratio,
            topk_min_count=args.topk_min_count,
        )
        prediction_rows.extend(batch_rows)

        for sample_index in range(scores_np.shape[0]):
            sample_metrics = sample_metrics_from_arrays(
                labels_np[sample_index],
                heatmap_np[sample_index],
                scores_np[sample_index],
                points_np[sample_index],
                topk_ratio=topk_ratio,
                topk_min_count=args.topk_min_count,
            )
            split = str(batch["split"][sample_index])
            object_id = str(batch["object_id"][sample_index])
            evaluator.update(
                split=split,
                object_id=object_id,
                labels=labels_np[sample_index],
                heatmap=heatmap_np[sample_index],
                scores=scores_np[sample_index],
                sample_metrics=sample_metrics,
            )
            if should_export_visualization(
                split,
                object_id,
                exported_visualizations,
                exported_objects=exported_visualization_objects,
                max_exports=args.export_visualizations,
                visualize_splits=visualize_splits,
            ):
                row = batch_rows[sample_index]
                export_sample_visualization(
                    visualizations_dir / safe_name(row["sample_id"]),
                    world_points_np[sample_index],
                    heatmap_np[sample_index],
                    scores_np[sample_index],
                    metadata={
                        **row,
                        "metrics": sample_metrics,
                    },
                )
                exported_visualizations += 1
                exported_visualization_objects.add(object_id)

    manifest_path = run_dir / "prediction_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "dataset_root": args.dataset_root.as_posix(),
        "decode_mode": args.decode_mode,
        "splits": args.splits,
        "num_samples": len(dataset),
        "model_config": model_config,
        "topk_ratio": topk_ratio,
        "topk_min_count": int(args.topk_min_count),
        "exports": {
            "prediction_manifest": manifest_path.relative_to(run_dir).as_posix(),
            "predictions_dir": predictions_dir.relative_to(run_dir).as_posix(),
            "visualizations_dir": (
                visualizations_dir.relative_to(run_dir).as_posix()
                if args.export_visualizations > 0
                else None
            ),
            "num_visualizations": exported_visualizations,
        },
        "overall": evaluator.metrics(),
        "by_split": evaluator.metrics_by_split(),
        "by_object": evaluator.metrics_by_object(),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_group_json(run_dir / "by_split.json", summary["by_split"])
    write_group_json(run_dir / "by_object.json", summary["by_object"])
    print(f"Wrote evaluation: {run_dir}")
    return summary


@torch.no_grad()
def predict_scores(
    model: ContactCVAEPointNet,
    points: torch.Tensor,
    target_heatmap: torch.Tensor,
    *,
    decode_mode: DecodeMode,
) -> torch.Tensor:
    if decode_mode == "posterior":
        output = model(points, target_heatmap, sample_latent=False)
        logits = output.contact_logits
    elif decode_mode == "prior-mean":
        logits = model.decode_prior(points, sample_latent=False)
    elif decode_mode == "prior-sample":
        logits = model.decode_prior(points, sample_latent=True)
    else:
        raise ValueError(f"unsupported decode mode: {decode_mode}")
    return torch.sigmoid(logits)


def write_prediction_npz(
    predictions_dir: Path,
    batch: dict[str, Any],
    scores: np.ndarray,
    *,
    topk_ratio: float,
    topk_min_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch_size = scores.shape[0]
    for index in range(batch_size):
        object_id = str(batch["object_id"][index])
        split = str(batch["split"][index])
        source_episode = str(batch["source_episode"][index])
        sample_path = Path(str(batch["sample_path"][index]))
        sample_id = f"{split}_{object_id}_{sample_path.stem}"
        rel_path = Path(split) / safe_name(object_id) / f"{safe_name(sample_path.stem)}.npz"
        path = predictions_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        sample_scores = scores[index].astype(np.float32, copy=False)
        k = topk_count(sample_scores.shape[0], topk_ratio, topk_min_count)
        topk_indices = np.argpartition(-sample_scores, k - 1)[:k].astype(np.int32)
        np.savez_compressed(
            path,
            predicted_contact_score=sample_scores,
            topk_indices=topk_indices,
        )
        rows.append(
            {
                "prediction_path": rel_path.as_posix(),
                "split": split,
                "object_id": object_id,
                "sample_id": sample_id,
                "source_episode": source_episode,
                "sample_path": sample_path.as_posix(),
                "num_points": int(sample_scores.shape[0]),
                "topk_count": int(k),
            }
        )
    return rows


def sample_metrics_from_arrays(
    labels: np.ndarray,
    heatmap: np.ndarray,
    scores: np.ndarray,
    points: np.ndarray,
    *,
    topk_ratio: float,
    topk_min_count: int,
) -> dict[str, float]:
    labels = (np.asarray(labels, dtype=np.float32).reshape(-1) > 0.0).astype(np.float32)
    heatmap = np.asarray(heatmap, dtype=np.float32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    points = np.asarray(points, dtype=np.float32)
    k = topk_count(scores.shape[0], topk_ratio, topk_min_count)
    topk_indices = np.argpartition(-scores, k - 1)[:k]
    positives = np.flatnonzero(labels > 0.0)
    distances = nearest_distances(points[topk_indices], points[positives])
    positive_scores = scores[positives] if positives.size else np.asarray([], dtype=np.float32)
    unlabeled_scores = scores[labels <= 0.0]
    return {
        "auprc": binary_auprc(labels, scores),
        "topk_recall": topk_recall(labels, scores, k=k),
        "heatmap_correlation": pearson_correlation(heatmap, scores),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "positive_score_mean": float(np.mean(positive_scores)) if positives.size else 0.0,
        "unlabeled_score_mean": (
            float(np.mean(unlabeled_scores)) if unlabeled_scores.size else 0.0
        ),
        "positive_unlabeled_score_gap": (
            float(np.mean(positive_scores) - np.mean(unlabeled_scores))
            if positives.size and unlabeled_scores.size
            else 0.0
        ),
        "target_positive_rate": float(np.mean(labels)),
        "target_heatmap_mean": float(np.mean(heatmap)),
        "topk_count": float(k),
        "topk_positive_count": float(np.sum(labels[topk_indices] > 0.0)),
        "topk_positive_rate": float(np.mean(labels[topk_indices] > 0.0)),
        "topk_to_positive_min_distance_m": float(np.min(distances)) if distances.size else 0.0,
        "topk_to_positive_mean_distance_m": (
            float(np.mean(distances)) if distances.size else 0.0
        ),
        "topk_to_positive_median_distance_m": (
            float(np.median(distances)) if distances.size else 0.0
        ),
    }


@dataclass
class GroupAccumulator:
    topk_ratio: float
    topk_min_count: int
    labels: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)
    heatmaps: list[np.ndarray] = field(default_factory=list)
    sample_metrics: list[dict[str, float]] = field(default_factory=list)
    sample_count: int = 0
    point_count: int = 0

    def update(
        self,
        labels: np.ndarray,
        heatmap: np.ndarray,
        scores: np.ndarray,
        sample_metrics: dict[str, float],
    ) -> None:
        labels = (np.asarray(labels, dtype=np.float32).reshape(-1) > 0.0).astype(np.float32)
        heatmap = np.asarray(heatmap, dtype=np.float32).reshape(-1)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        self.labels.append(labels)
        self.heatmaps.append(heatmap)
        self.scores.append(scores)
        self.sample_metrics.append(sample_metrics)
        self.sample_count += 1
        self.point_count += int(labels.shape[0])

    def metrics(self) -> dict[str, Any]:
        if self.sample_count == 0:
            return {}
        labels = np.concatenate(self.labels, axis=0)
        heatmap = np.concatenate(self.heatmaps, axis=0)
        scores = np.concatenate(self.scores, axis=0)
        k = topk_count(scores.shape[0], self.topk_ratio, self.topk_min_count)
        metrics = {
            "num_samples": int(self.sample_count),
            "num_points": int(self.point_count),
            "binary_positive_rate": float(np.mean(labels > 0.0)),
            "heatmap_mean": float(np.mean(heatmap)),
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "auprc": binary_auprc(labels, scores),
            "topk_recall": topk_recall(labels, scores, k=k),
            "heatmap_correlation": pearson_correlation(heatmap, scores),
        }
        for key in SAMPLE_MEAN_KEYS:
            metrics[f"mean_sample_{key}"] = mean_or_zero(
                [float(row[key]) for row in self.sample_metrics if key in row]
            )
        return metrics


class EvaluationAccumulator:
    def __init__(self, *, topk_ratio: float, topk_min_count: int) -> None:
        self.topk_ratio = topk_ratio
        self.topk_min_count = topk_min_count
        self.overall = self._new_group()
        self.by_split: dict[str, GroupAccumulator] = {}
        self.by_object: dict[str, GroupAccumulator] = {}

    def update(
        self,
        *,
        split: str,
        object_id: str,
        labels: np.ndarray,
        heatmap: np.ndarray,
        scores: np.ndarray,
        sample_metrics: dict[str, float],
    ) -> None:
        self.overall.update(labels, heatmap, scores, sample_metrics)
        self.by_split.setdefault(split, self._new_group()).update(
            labels,
            heatmap,
            scores,
            sample_metrics,
        )
        self.by_object.setdefault(object_id, self._new_group()).update(
            labels,
            heatmap,
            scores,
            sample_metrics,
        )

    def metrics(self) -> dict[str, Any]:
        return self.overall.metrics()

    def metrics_by_split(self) -> dict[str, Any]:
        return {key: group.metrics() for key, group in sorted(self.by_split.items())}

    def metrics_by_object(self) -> dict[str, Any]:
        return {key: group.metrics() for key, group in sorted(self.by_object.items())}

    def _new_group(self) -> GroupAccumulator:
        return GroupAccumulator(
            topk_ratio=self.topk_ratio,
            topk_min_count=self.topk_min_count,
        )


SAMPLE_MEAN_KEYS = (
    "auprc",
    "topk_recall",
    "heatmap_correlation",
    "positive_unlabeled_score_gap",
    "topk_positive_rate",
    "topk_to_positive_min_distance_m",
    "topk_to_positive_mean_distance_m",
    "topk_to_positive_median_distance_m",
)


def nearest_distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if query.size == 0 or reference.size == 0:
        return np.asarray([], dtype=np.float32)
    nearest_sq = np.full((query.shape[0],), np.inf, dtype=np.float32)
    chunk_size = 4096
    for start in range(0, query.shape[0], chunk_size):
        stop = min(start + chunk_size, query.shape[0])
        diff = query[start:stop, None, :] - reference[None, :, :]
        nearest_sq[start:stop] = np.min(np.sum(diff * diff, axis=2), axis=1)
    return np.sqrt(nearest_sq).astype(np.float32, copy=False)


def export_sample_visualization(
    export_dir: Path,
    points_world: np.ndarray,
    target_heatmap: np.ndarray,
    scores: np.ndarray,
    *,
    metadata: dict[str, Any],
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    write_ascii_ply(
        export_dir / "predicted_heatmap_world.ply",
        points_world,
        heatmap_colors(scores),
    )
    write_ascii_ply(
        export_dir / "target_heatmap_world.ply",
        points_world,
        heatmap_colors(target_heatmap),
    )
    (export_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if colors.shape != (points.shape[0], 3):
        raise ValueError(f"colors must have shape ({points.shape[0]}, 3), got {colors.shape}")
    valid = np.all(np.isfinite(points), axis=1)
    points = points[valid]
    colors = colors[valid]
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {points.shape[0]}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(points, colors):
            handle.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("heatmap contains non-finite values")
    values = np.clip(values, 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(80.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def should_export_visualization(
    split: str,
    object_id: str,
    current_count: int,
    *,
    exported_objects: set[str],
    max_exports: int,
    visualize_splits: set[str] | None,
) -> bool:
    if current_count >= max_exports:
        return False
    if object_id in exported_objects:
        return False
    if visualize_splits is None:
        return True
    return split in visualize_splits


def resolve_model_config(args: argparse.Namespace, train_args: dict[str, Any]) -> dict[str, int]:
    return {
        "local_feature_dim": int(
            arg_or_checkpoint(args.local_feature_dim, train_args, "local_feature_dim")
        ),
        "global_feature_dim": int(
            arg_or_checkpoint(args.global_feature_dim, train_args, "global_feature_dim")
        ),
        "latent_dim": int(arg_or_checkpoint(args.latent_dim, train_args, "latent_dim")),
    }


def arg_or_checkpoint(value: Any, train_args: dict[str, Any], key: str) -> Any:
    if value is not None:
        return value
    if key not in train_args:
        raise KeyError(f"missing {key} in checkpoint args; pass --{key.replace('_', '-')}")
    return train_args[key]


def normalize_split_arg(values: Sequence[str]) -> str | list[str] | None:
    normalized = [str(value) for value in values]
    if "all" in normalized:
        return None
    return normalized


def normalize_visualize_splits(values: Sequence[str]) -> set[str] | None:
    normalized = {str(value) for value in values}
    if "all" in normalized:
        return None
    return normalized


def topk_count(num_points: int, topk_ratio: float, topk_min_count: int) -> int:
    if num_points <= 0:
        return 0
    return max(1, min(int(num_points), max(int(topk_min_count), int(round(topk_ratio * num_points)))))


def mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def make_run_dir(output_root: Path, checkpoint_path: Path) -> tuple[str, Path]:
    run_id = checkpoint_path.resolve().parent.name
    if not run_id:
        raise ValueError(f"cannot infer checkpoint run_id from {checkpoint_path}")
    return run_id, output_root / run_id


def write_group_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in value)


if __name__ == "__main__":
    main()
