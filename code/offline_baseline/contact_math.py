from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.validation import (
    validate_batched_points,
    validate_finite_scalar,
    validate_same_device,
)


def compute_aligned_distance(
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    hand_points: torch.Tensor,
    *,
    gamma: float,
    eps: float = 1e-8,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Compute aligned distance from object points to a set of hand points."""

    validate_batched_points("obj_points", obj_points)
    validate_batched_points("obj_normals", obj_normals)
    validate_batched_points("hand_points", hand_points)
    validate_same_device(
        ("obj_points", obj_points),
        ("obj_normals", obj_normals),
        ("hand_points", hand_points),
    )
    validate_finite_scalar("gamma", gamma)
    validate_finite_scalar("eps", eps, positive=True)

    batch_size, num_obj_points, _ = obj_points.shape
    if chunk_size is None:
        chunk_size = num_obj_points
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    normals = F.normalize(obj_normals, dim=-1, eps=eps)
    aligned_chunks: list[torch.Tensor] = []

    for start in range(0, num_obj_points, chunk_size):
        stop = min(start + chunk_size, num_obj_points)
        obj_chunk = obj_points[:, start:stop, :]
        normal_chunk = normals[:, start:stop, :]

        offsets = obj_chunk[:, :, None, :] - hand_points[:, None, :, :]
        distances = torch.sqrt(torch.clamp(offsets.square().sum(dim=-1), min=eps))
        directions = offsets / distances.unsqueeze(-1)

        alignment = torch.exp(
            gamma * (1.0 - (directions * normal_chunk[:, :, None, :]).sum(dim=-1))
        )
        aligned = alignment * distances
        aligned_chunks.append(aligned.min(dim=-1).values)

    aligned_distance = torch.cat(aligned_chunks, dim=1)
    if aligned_distance.shape != (batch_size, num_obj_points):
        raise RuntimeError(
            "Aligned distance has unexpected shape: "
            f"{aligned_distance.shape}, expected {(batch_size, num_obj_points)}"
        )
    return aligned_distance


def compute_contact_heatmap(
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    hand_points: torch.Tensor,
    *,
    gamma: float,
    tau: float,
    eps: float = 1e-8,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Convert aligned distance into an object-side contact heatmap."""

    validate_finite_scalar("tau", tau, positive=True)

    aligned_distance = compute_aligned_distance(
        obj_points,
        obj_normals,
        hand_points,
        gamma=gamma,
        eps=eps,
        chunk_size=chunk_size,
    )
    heatmap = torch.exp(-aligned_distance / tau)
    if heatmap.shape != aligned_distance.shape:
        raise RuntimeError(
            f"Heatmap shape {heatmap.shape} does not match distance shape {aligned_distance.shape}"
        )
    return heatmap
