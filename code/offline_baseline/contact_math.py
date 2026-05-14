from __future__ import annotations

import math

import torch
import torch.nn.functional as F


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

    _validate_inputs(obj_points, obj_normals, hand_points, gamma=gamma, eps=eps)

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

    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau must be finite and positive, got {tau}")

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


def _validate_inputs(
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    hand_points: torch.Tensor,
    *,
    gamma: float,
    eps: float,
) -> None:
    tensors = {
        "obj_points": obj_points,
        "obj_normals": obj_normals,
        "hand_points": hand_points,
    }

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.ndim != 3:
            raise ValueError(f"{name} must have shape (B, N, 3), got {tuple(tensor.shape)}")
        if tensor.shape[-1] != 3:
            raise ValueError(f"{name} must have last dimension 3, got {tuple(tensor.shape)}")
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")

    if obj_points.shape != obj_normals.shape:
        raise ValueError(
            f"obj_points and obj_normals must have identical shapes, got "
            f"{tuple(obj_points.shape)} and {tuple(obj_normals.shape)}"
        )
    if obj_points.shape[0] != hand_points.shape[0]:
        raise ValueError(
            "obj_points and hand_points must share the same batch size, got "
            f"{obj_points.shape[0]} and {hand_points.shape[0]}"
        )

    device = obj_points.device
    if obj_normals.device != device or hand_points.device != device:
        raise ValueError(
            "obj_points, obj_normals, and hand_points must be on the same device"
        )

    if not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite, got {gamma}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
