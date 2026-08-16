"""Export finger-semantic contact maps queried from generated MANO geometry."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from grasp_generator.datasets import RoboDexWorldRolloutDataset
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    is_robodex_world_rollout_dataset,
)
from grasp_generator.datasets.packed_mano_dataset import (
    GraspDataNormalizer,
    GraspTargetNormalizer,
)
from grasp_generator.models import (
    DDPMSchedule,
    GraspGeneratorModel,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.retargeting.mano_model import (
    MANO_FINGER_NAMES,
    ManoModel,
    ManoModelConfig,
    flat_hand_mean_from_contract,
)
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)
from grasp_generator.scripts.train.train_grasp_generator import (
    apply_partial_points_source,
    apply_point_translation_normalization,
)


OBJECT_COLOR = (180, 180, 180)
MANO_COLOR = (230, 90, 45)
GT_MANO_COLOR = (80, 170, 255)
FINGER_COLORS = np.asarray(
    [
        (120, 120, 120),
        (230, 70, 70),
        (70, 170, 255),
        (80, 200, 110),
        (245, 180, 55),
        (180, 90, 220),
    ],
    dtype=np.uint8,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--segmentation-cache-root", type=Path, default=None)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--sample-indices", type=int, nargs="+", default=None)
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=2)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--weights", choices=("ema", "model"), default="ema")
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.005)
    parser.add_argument(
        "--finger-segments",
        nargs="+",
        default=("proximal", "middle", "distal", "fingertip"),
        choices=("proximal", "middle", "distal", "fingertip"),
    )
    parser.add_argument(
        "--mano-betas",
        choices=("zero", "gt"),
        default="zero",
        help="Use zero betas for runtime parity or GT betas for reconstruction diagnostics.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_mano_geometric_contacts(build_arg_parser().parse_args())


@torch.no_grad()
def export_mano_geometric_contacts(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = _resolve_device(str(args.device))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    training_args = _training_args_from_checkpoint(checkpoint)
    cache_root = _resolve_segmentation_cache_root(args, training_args)
    dataset = RoboDexWorldRolloutDataset(
        args.packed_root,
        include_metadata=True,
        include_debug_fields=True,
        include_contact_fields=True,
        segmentation_cache_root=cache_root,
        split=None if args.split == "all" else str(args.split),
    )
    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    model = GraspGeneratorModel(
        posterior_conditioning=posterior_conditioning,
        posterior_points_source=posterior_points_source_from_checkpoint(checkpoint),
    ).to(device)
    _load_checkpoint(model, checkpoint, weights=str(args.weights))
    model.eval()
    schedule = DDPMSchedule.create(num_steps=int(args.diffusion_steps), device=device)
    target_normalizer = _target_normalizer_from_checkpoint(checkpoint)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
            flat_hand_mean=flat_hand_mean_from_contract(checkpoint),
        )
    )
    finger_indices = mano_model.finger_vertex_indices(tuple(args.finger_segments))
    selected = _select_indices(args, dataset)
    records = []
    confusion = np.zeros((6, 6), dtype=np.int64)
    iterator = tqdm(
        selected,
        desc="MANO geometric contacts",
        unit="sample",
        disable=bool(args.no_progress),
    )
    for index in iterator:
        sample = dataset[index]
        record, sample_confusion = _export_sample(
            sample=sample,
            sample_index=index,
            model=model,
            schedule=schedule,
            target_normalizer=target_normalizer,
            training_args=training_args,
            mano_model=mano_model,
            finger_indices=finger_indices,
            output_dir=output_dir / _sample_dir_name(index, sample),
            device=device,
            sigma_m=float(args.contact_sigma_m),
            d_max_m=float(args.contact_d_max_m),
            binary_threshold_m=float(args.contact_binary_threshold_m),
            use_gt_betas=str(args.mano_betas) == "gt",
        )
        records.append(record)
        confusion += sample_confusion

    summary = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "packed_root": args.packed_root.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": str(args.split),
        "sample_indices": [int(index) for index in selected],
        "diffusion_steps": int(args.diffusion_steps),
        "weights": str(args.weights),
        "posterior_conditioning": posterior_conditioning,
        "mano_betas": str(args.mano_betas),
        "finger_segments": list(args.finger_segments),
        "contact_contract": {
            "sigma_m": float(args.contact_sigma_m),
            "d_max_m": float(args.contact_d_max_m),
            "binary_threshold_m": float(args.contact_binary_threshold_m),
            "finger_names": list(MANO_FINGER_NAMES),
        },
        "aggregate_confusion_gt_rows_pred_columns": confusion.tolist(),
        "aggregate_metrics": _metrics_from_confusion(confusion),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", summary)
    return summary


def _export_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    model: GraspGeneratorModel,
    schedule: DDPMSchedule,
    target_normalizer: GraspTargetNormalizer,
    training_args: argparse.Namespace,
    mano_model: ManoModel,
    finger_indices: dict[str, np.ndarray],
    output_dir: Path,
    device: torch.device,
    sigma_m: float,
    d_max_m: float,
    binary_threshold_m: float,
    use_gt_betas: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    output_dir.mkdir(parents=True)
    batch = {
        key: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    apply_partial_points_source(batch, args=training_args)
    apply_point_translation_normalization(batch, args=training_args)
    prediction = model.sample(
        batch["partial_points"],
        diffusion_schedule=schedule,
        sample_latent=False,
    )
    wrist, global_orient, hand_pose = _denormalized_prediction(
        prediction,
        target_normalizer=target_normalizer,
    )
    center = _sample_numpy(sample, "object_bbox_center_world").reshape(3)
    wrist = wrist + center
    betas = (
        _sample_numpy(sample, "mano_betas").astype(np.float32)
        if use_gt_betas
        else np.zeros(10, dtype=np.float32)
    )
    translation = _mano_translation_for_wrist(
        mano_model=mano_model,
        wrist=wrist,
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
    )
    mano_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=translation,
    )
    vertices = mano_output["vertices"][0]
    gt_mano_output = mano_model.forward(
        global_orient=_sample_numpy(sample, "mano_orient_world"),
        hand_pose=_sample_numpy(sample, "hand_pose_raw"),
        betas=_sample_numpy(sample, "mano_betas"),
        transl=_sample_numpy(sample, "mano_root_translation_world"),
    )
    gt_vertices = gt_mano_output["vertices"][0]
    object_points = _sample_numpy(sample, "gt_object_partial_points_world").astype(np.float32)
    per_finger_distances = _finger_distances(
        object_points,
        vertices,
        finger_indices,
    )
    scores, distances, binary, labels = _contact_map_from_distances(
        per_finger_distances,
        sigma_m=sigma_m,
        d_max_m=d_max_m,
        binary_threshold_m=binary_threshold_m,
    )
    gt_scores = _sample_numpy(sample, "contact_target_finger").astype(np.float32)
    gt_binary = _sample_numpy(sample, "contact_binary_finger").astype(np.float32) > 0.5
    gt_labels = _sample_numpy(sample, "contact_finger").astype(np.int64)
    confusion = _confusion_matrix(gt_labels, labels)
    metrics = _contact_metrics(
        scores=scores,
        binary=binary,
        labels=labels,
        gt_scores=gt_scores,
        gt_binary=gt_binary,
        gt_labels=gt_labels,
        confusion=confusion,
    )

    paths = {
        "object": output_dir / "object_points_world.ply",
        "mano": output_dir / "mano_generated_world.ply",
        "mano_gt": output_dir / "mano_gt_world.ply",
        "scores_gt": output_dir / "contact_scores_gt_world.ply",
        "scores_geometric": output_dir / "contact_scores_geometric_world.ply",
        "scores_abs_error": output_dir / "contact_scores_abs_error_world.ply",
        "fingers_gt": output_dir / "contact_fingers_gt_world.ply",
        "fingers_geometric": output_dir / "contact_fingers_geometric_world.ply",
        "arrays": output_dir / "geometric_contacts.npz",
    }
    write_point_cloud_ply(paths["object"], object_points, rgb=OBJECT_COLOR)
    write_colored_mesh_ply(
        paths["mano"],
        vertices,
        mano_model.faces,
        _solid_colors(vertices.shape[0], MANO_COLOR),
    )
    write_colored_mesh_ply(
        paths["mano_gt"],
        gt_vertices,
        mano_model.faces,
        _solid_colors(gt_vertices.shape[0], GT_MANO_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["scores_gt"], object_points, _heatmap_colors(gt_scores)
    )
    write_colored_point_cloud_ply(
        paths["scores_geometric"], object_points, _heatmap_colors(scores)
    )
    write_colored_point_cloud_ply(
        paths["scores_abs_error"], object_points, _heatmap_colors(np.abs(scores - gt_scores))
    )
    write_colored_point_cloud_ply(
        paths["fingers_gt"], object_points, FINGER_COLORS[gt_labels]
    )
    write_colored_point_cloud_ply(
        paths["fingers_geometric"], object_points, FINGER_COLORS[labels]
    )
    np.savez_compressed(
        paths["arrays"],
        object_points=object_points,
        contact_scores=scores,
        contact_distances_m=distances,
        contact_binary=binary.astype(np.float32),
        contact_finger_labels=labels.astype(np.uint8),
        per_finger_distances_m=per_finger_distances,
        gt_contact_scores=gt_scores,
        gt_contact_binary=gt_binary.astype(np.float32),
        gt_contact_finger_labels=gt_labels.astype(np.uint8),
    )
    record = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample.get("dataset_index", sample_index)),
        "object_code": str(sample.get("object_code", "")),
        "grasp_index": int(sample.get("grasp_index", -1)),
        "generated_wrist_translation_world": wrist.tolist(),
        "generated_mano_global_orient_world": global_orient.tolist(),
        "generated_mano_translation_world": translation.tolist(),
        "predicted_counts_by_label": np.bincount(labels, minlength=6).tolist(),
        "target_counts_by_label": np.bincount(gt_labels, minlength=6).tolist(),
        "active_predicted_fingers": [
            finger for finger_id, finger in enumerate(MANO_FINGER_NAMES, start=1)
            if np.any(labels == finger_id)
        ],
        "metrics": metrics,
        "files": {key: value.as_posix() for key, value in paths.items()},
    }
    _write_json(output_dir / "metadata.json", record)
    return record, confusion


def _finger_distances(
    object_points: np.ndarray,
    mano_vertices: np.ndarray,
    finger_indices: dict[str, np.ndarray],
) -> np.ndarray:
    distances = np.empty((len(MANO_FINGER_NAMES), len(object_points)), dtype=np.float32)
    for finger_id, finger in enumerate(MANO_FINGER_NAMES):
        surface = mano_vertices[finger_indices[finger]]
        distances[finger_id] = cKDTree(surface).query(object_points, workers=1)[0]
    return distances


def _contact_map_from_distances(
    per_finger_distances: np.ndarray,
    *,
    sigma_m: float,
    d_max_m: float,
    binary_threshold_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(per_finger_distances, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(MANO_FINGER_NAMES):
        raise ValueError("per_finger_distances must have shape (5, N)")
    nearest_finger = values.argmin(axis=0)
    nearest = values[nearest_finger, np.arange(values.shape[1])]
    scores = np.where(
        nearest <= d_max_m,
        np.exp(-np.square(nearest / sigma_m)),
        0.0,
    ).astype(np.float32)
    binary = nearest <= binary_threshold_m
    labels = np.where(binary, nearest_finger + 1, 0).astype(np.int64)
    return scores, nearest.astype(np.float32), binary, labels


def _contact_metrics(
    *,
    scores: np.ndarray,
    binary: np.ndarray,
    labels: np.ndarray,
    gt_scores: np.ndarray,
    gt_binary: np.ndarray,
    gt_labels: np.ndarray,
    confusion: np.ndarray,
) -> dict[str, Any]:
    score_centered = scores - scores.mean()
    target_centered = gt_scores - gt_scores.mean()
    denominator = np.linalg.norm(score_centered) * np.linalg.norm(target_centered)
    correlation = float(np.dot(score_centered, target_centered) / denominator) if denominator else 0.0
    true_positive = int(np.count_nonzero(binary & gt_binary))
    predicted_positive = int(np.count_nonzero(binary))
    target_positive = int(np.count_nonzero(gt_binary))
    union = int(np.count_nonzero(binary | gt_binary))
    result = {
        "score_mae": float(np.mean(np.abs(scores - gt_scores))),
        "score_mse": float(np.mean(np.square(scores - gt_scores))),
        "score_correlation": correlation,
        "binary_precision": true_positive / max(predicted_positive, 1),
        "binary_recall": true_positive / max(target_positive, 1),
        "binary_iou": true_positive / max(union, 1),
        "semantic_accuracy_on_gt_contacts": float(
            np.mean(labels[gt_binary] == gt_labels[gt_binary])
        ) if target_positive else 0.0,
        "confusion_gt_rows_pred_columns": confusion.tolist(),
    }
    result.update(_metrics_from_confusion(confusion))
    return result


def _metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    per_finger = {}
    for finger_id, finger in enumerate(MANO_FINGER_NAMES, start=1):
        true_positive = int(confusion[finger_id, finger_id])
        predicted = int(confusion[:, finger_id].sum())
        target = int(confusion[finger_id].sum())
        per_finger[finger] = {
            "precision": true_positive / max(predicted, 1),
            "recall": true_positive / max(target, 1),
            "predicted_count": predicted,
            "target_count": target,
        }
    return {"per_finger": per_finger}


def _confusion_matrix(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    confusion = np.zeros((6, 6), dtype=np.int64)
    np.add.at(confusion, (target.reshape(-1), prediction.reshape(-1)), 1)
    return confusion


def _select_indices(
    args: argparse.Namespace,
    dataset: RoboDexWorldRolloutDataset,
) -> list[int]:
    if args.sample_indices is not None:
        selected = [int(index) for index in args.sample_indices]
        invalid = [index for index in selected if index < 0 or index >= len(dataset)]
        if invalid:
            raise IndexError(f"sample indices out of range: {invalid}")
        return selected
    return select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )


def _mano_translation_for_wrist(
    *,
    mano_model: ManoModel,
    wrist: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=np.zeros(3, dtype=np.float32),
    )
    wrist_at_zero = zero_output["joints"][0, 0]
    return (np.asarray(wrist, dtype=np.float32).reshape(3) - wrist_at_zero).astype(np.float32)


def _denormalized_prediction(
    prediction: Any,
    *,
    target_normalizer: GraspTargetNormalizer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wrist = prediction.wrist_translation[0].detach().cpu().numpy().astype(np.float32)
    orient = prediction.mano_orient[0].detach().cpu().numpy().astype(np.float32)
    pose = prediction.hand_pose[0].detach().cpu().numpy().astype(np.float32)
    return (
        target_normalizer.denormalize_wrist_translation(wrist),
        target_normalizer.denormalize_mano_orient(orient),
        target_normalizer.denormalize_hand_pose(pose),
    )


def _load_checkpoint(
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


def _training_args_from_checkpoint(checkpoint: dict[str, Any]) -> argparse.Namespace:
    values = checkpoint.get("args")
    if not isinstance(values, dict):
        raise KeyError("checkpoint does not contain training args")
    return argparse.Namespace(**values)


def _target_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspTargetNormalizer:
    target_config = checkpoint.get("target_normalization")
    if isinstance(target_config, dict):
        return GraspTargetNormalizer.from_config(target_config)
    data_config = checkpoint.get("normalization")
    normalizer = GraspDataNormalizer(**data_config) if isinstance(data_config, dict) else GraspDataNormalizer()
    return GraspTargetNormalizer.from_data_normalizer(normalizer)


def _resolve_posterior_conditioning(
    checkpoint: dict[str, Any],
    *,
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    values = checkpoint.get("args", {})
    value = values.get("posterior_conditioning", "target_film") if isinstance(values, dict) else "target_film"
    return str(value)


def _resolve_segmentation_cache_root(
    args: argparse.Namespace,
    training_args: argparse.Namespace,
) -> Path | None:
    if str(training_args.partial_points_source) != "segmentation_cache":
        if args.segmentation_cache_root is not None:
            raise ValueError("--segmentation-cache-root requires a segmentation_cache checkpoint")
        return None
    root = args.segmentation_cache_root
    if root is None:
        stored = getattr(training_args, "segmentation_cache_root", None)
        root = Path(str(stored)) if stored is not None else None
    if root is None or not root.is_dir():
        raise FileNotFoundError("segmentation cache is required and must exist")
    return root


def _sample_dir_name(sample_index: int, sample: dict[str, Any]) -> str:
    return (
        f"sample_{sample_index:06d}_{sample['object_code']}_"
        f"grasp_{int(sample['grasp_index']):06d}"
    )


def _sample_numpy(sample: dict[str, Any], key: str) -> np.ndarray:
    value = sample.get(key)
    if value is None:
        raise KeyError(f"sample does not provide {key}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None], count, axis=0)


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), 0.0, 1.0)
    colors = np.empty((len(values), 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _resolve_device(spec: str) -> torch.device:
    return torch.device("cuda" if spec == "auto" and torch.cuda.is_available() else "cpu" if spec == "auto" else spec)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {args.checkpoint}")
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"packed root does not exist: {args.packed_root}")
    if not is_robodex_world_rollout_dataset(args.packed_root):
        raise ValueError("geometric contact baseline requires a RoboDex world rollout dataset")
    if min(args.contact_sigma_m, args.contact_d_max_m, args.contact_binary_threshold_m) <= 0:
        raise ValueError("contact distances must be positive")
    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")
    if args.num_objects <= 0 or args.grasps_per_object <= 0:
        raise ValueError("selection counts must be positive")


if __name__ == "__main__":
    main()
