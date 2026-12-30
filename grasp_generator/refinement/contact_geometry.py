"""Point-cloud normals, contact losses and penetration metrics."""

import numpy as np
import torch
import torch.nn.functional as F


def _weighted_contact_losses(
    hand_points: torch.Tensor,
    hand_normals: torch.Tensor,
    points: torch.Tensor,
    point_normals: torch.Tensor,
    scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    distances = torch.cdist(points.unsqueeze(0), hand_points.unsqueeze(0), p=2)[0]
    nearest, nearest_indices = distances.min(dim=1)
    matched_hand_normals = hand_normals[nearest_indices]
    normal_cosine = torch.sum(point_normals * matched_hand_normals, dim=1)
    normal_error = 0.5 * (1.0 + torch.clamp(normal_cosine, min=-1.0, max=1.0))
    return (
        torch.sum(scores * nearest.square()),
        torch.sum(scores * normal_error.square()),
    )


def _validate_sdf_points(object_points: np.ndarray) -> np.ndarray:
    points = np.asarray(object_points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"sdf_object_points must have shape (N, 3), got {points.shape}")
    if points.shape[0] < 3:
        raise ValueError("sdf_object_points must contain at least 3 points")
    if not np.all(np.isfinite(points)):
        raise ValueError("sdf_object_points must contain only finite values")
    return points


def _estimate_outward_normals(
    points: torch.Tensor,
    *,
    neighbors: int,
) -> torch.Tensor:
    if neighbors < 3:
        raise ValueError("sdf_normal_neighbors must be at least 3")
    neighbor_count = min(int(neighbors), int(points.shape[0]) - 1)
    distances = torch.cdist(points.unsqueeze(0), points.unsqueeze(0))[0]
    indices = torch.topk(distances, k=neighbor_count + 1, largest=False).indices[:, 1:]
    neighborhoods = points[indices]
    centered = neighborhoods - neighborhoods.mean(dim=1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered / float(neighbor_count)
    normals = torch.linalg.eigh(covariance).eigenvectors[:, :, 0]
    orientation_reference = points - points.mean(dim=0, keepdim=True)
    reference_norm = torch.linalg.vector_norm(
        orientation_reference,
        dim=1,
        keepdim=True,
    )
    fallback = orientation_reference / torch.clamp(reference_norm, min=1e-8)
    normal_norm = torch.linalg.vector_norm(normals, dim=1, keepdim=True)
    normals = torch.where(normal_norm > 1e-8, normals / normal_norm, fallback)
    orientation = torch.sum(normals * orientation_reference, dim=1, keepdim=True)
    normals = torch.where(orientation < 0.0, -normals, normals)
    return normals.detach()


def _point_cloud_sdf(
    query_points: torch.Tensor,
    surface_points: torch.Tensor,
    surface_normals: torch.Tensor,
) -> torch.Tensor:
    distances = torch.cdist(
        query_points.unsqueeze(0),
        surface_points.unsqueeze(0),
    )[0]
    nearest_indices = distances.argmin(dim=1)
    nearest_points = surface_points[nearest_indices]
    nearest_normals = surface_normals[nearest_indices]
    return torch.sum((query_points - nearest_points) * nearest_normals, dim=1)


def _penetration_loss(
    signed_distances: torch.Tensor,
    *,
    margin_m: float,
) -> torch.Tensor:
    if margin_m < 0.0:
        raise ValueError("penetration_margin_m must be non-negative")
    margin_violation = F.relu(float(margin_m) - signed_distances)
    return torch.mean(margin_violation.square())


def _penetration_metrics(signed_distances: torch.Tensor) -> dict[str, float]:
    penetration_depth = F.relu(-signed_distances)
    metrics = {
        "penetrating_collision_sample_count": float(
            torch.count_nonzero(penetration_depth > 0).cpu()
        ),
        "max_penetration_depth_m": float(penetration_depth.max().detach().cpu()),
        "mean_penetration_depth_m": float(penetration_depth.mean().detach().cpu()),
        "min_signed_distance_m": float(signed_distances.min().detach().cpu()),
    }
    return metrics
