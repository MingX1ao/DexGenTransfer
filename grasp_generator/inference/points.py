"""World-frame object selection and model point-cloud preparation."""
from __future__ import annotations

import numpy as np
import torch

from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer


def segment_points_above_world_z(
    points_world: np.ndarray,
    *,
    point_count: int,
    min_world_z_m: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Select world-frame points above the tabletop with a noise margin."""

    if min_world_z_m < 0.0:
        raise ValueError("min_world_z_m must be non-negative")
    scores = (points_world[:, 2] > min_world_z_m).astype(np.float32)
    if not np.any(scores):
        raise ValueError(
            "world-z segmentation found no scene points with "
            f"z > {min_world_z_m:g} m"
        )
    points_t = torch.as_tensor(
        points_world, dtype=torch.float32, device=device
    ).unsqueeze(0)
    scores_t = torch.as_tensor(scores, dtype=torch.float32, device=device).unsqueeze(0)
    object_points_t = interpolate_object_points(
        points_t,
        scores_t,
        point_count=point_count,
        threshold=1.0,
    )
    return (
        object_points_t[0].detach().cpu().numpy().astype(np.float32),
        scores,
    )


def interpolate_object_points(
    points: torch.Tensor,
    scores: torch.Tensor,
    *,
    point_count: int,
    threshold: float,
    neighbor_count: int = 8,
) -> torch.Tensor:
    """Resize segmented clouds, filling deficits along local point-to-point edges."""

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape (B, N, 3), got {tuple(points.shape)}")
    if scores.shape != points.shape[:2]:
        raise ValueError("scores must have shape (B, N)")
    if point_count <= 0:
        raise ValueError("point_count must be positive")
    if neighbor_count <= 0:
        raise ValueError("neighbor_count must be positive")

    resized = []
    for sample_points, sample_scores in zip(points, scores):
        selected_indices = torch.nonzero(
            sample_scores >= float(threshold), as_tuple=False
        ).flatten()
        if selected_indices.numel() == 0:
            selected_indices = torch.argmax(sample_scores).reshape(1)
        selected = sample_points[selected_indices]

        if selected.shape[0] >= point_count:
            order = torch.randperm(selected.shape[0], device=selected.device)[:point_count]
            resized.append(selected[order])
            continue
        if selected.shape[0] == 1:
            resized.append(selected.expand(point_count, -1))
            continue

        missing = point_count - selected.shape[0]
        distances = torch.cdist(selected.unsqueeze(0), selected.unsqueeze(0))[0]
        distances.fill_diagonal_(torch.inf)
        k = min(int(neighbor_count), int(selected.shape[0]) - 1)
        neighbor_indices = torch.topk(
            distances, k=k, dim=1, largest=False
        ).indices

        anchor_indices = torch.randperm(selected.shape[0], device=selected.device)
        anchor_indices = anchor_indices.repeat(
            (missing + selected.shape[0] - 1) // selected.shape[0]
        )[:missing]
        neighbor_slots = torch.randint(k, (missing,), device=selected.device)
        partner_indices = neighbor_indices[anchor_indices, neighbor_slots]
        weights = torch.rand(
            (missing, 1), dtype=selected.dtype, device=selected.device
        )
        interpolated = torch.lerp(
            selected[anchor_indices], selected[partner_indices], weights
        )
        resized.append(torch.cat([selected, interpolated], dim=0))

    return torch.stack(resized, dim=0)


def prepare_backbone_points(
    *,
    scene_points: np.ndarray,
    object_points: np.ndarray,
    normalizer: GraspDataNormalizer,
    source: str,
    translation: str,
    object_center: np.ndarray,
) -> np.ndarray:
    raw = select_runtime_points(
        scene_points=scene_points,
        object_points=object_points,
        source=source,
        role="generator backbone",
    )
    points = normalizer.normalize_points(raw)
    if translation == "object_partial_bbox":
        points = points - normalizer.normalize_points(object_center)[None, :]
    elif translation != "none":
        raise ValueError(f"unsupported point translation normalization: {translation}")
    return points.astype(np.float32)


def select_runtime_points(
    *,
    scene_points: np.ndarray,
    object_points: np.ndarray,
    source: str,
    role: str,
) -> np.ndarray:
    if source == "scene":
        return scene_points
    if source in {"object", "segmentation", "segmentation_cache"}:
        return object_points
    raise ValueError(f"unsupported {role} points source: {source}")


def validate_points(points: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError(f"{name} must have shape (N, 3), got {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} contains non-finite values")
    return points


def bbox_center(points: np.ndarray) -> np.ndarray:
    points = validate_points(points, "object_points")
    return ((points.min(axis=0) + points.max(axis=0)) * np.float32(0.5)).astype(np.float32)
