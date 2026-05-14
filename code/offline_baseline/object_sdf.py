from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from utils.validation import validate_batched_points, validate_finite_scalar, validate_same_device


@dataclass(frozen=True)
class SDFVolume:
    sdf_grid: torch.Tensor
    grid_min: torch.Tensor
    grid_max: torch.Tensor
    resolution: int


def resolve_grab_mesh_path(
    mesh_source: str,
    *,
    grab_root: str | Path = "data/contactmap/GRAB",
) -> Path:
    grab_root = Path(grab_root)
    if not grab_root.exists():
        raise FileNotFoundError(f"GRAB root does not exist: {grab_root}")
    mesh_path = grab_root / mesh_source
    if not mesh_path.exists():
        raise FileNotFoundError(
            f"Resolved GRAB mesh path does not exist: {mesh_path} from mesh_source={mesh_source}"
        )
    return mesh_path


def build_sdf_volume(
    mesh_path: str | Path,
    *,
    resolution: int = 32,
    padding: float = 0.01,
) -> SDFVolume:
    mesh_path = Path(mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh path does not exist: {mesh_path}")
    if resolution <= 1:
        raise ValueError(f"resolution must be > 1, got {resolution}")
    validate_finite_scalar("padding", padding)
    if padding < 0.0:
        raise ValueError(f"padding must be >= 0, got {padding}")

    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a single mesh in {mesh_path}, got {type(mesh).__name__}")
    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise RuntimeError(f"Mesh is empty: {mesh_path}")

    bounds = mesh.bounds.astype(np.float32)
    grid_min_np = bounds[0] - padding
    grid_max_np = bounds[1] + padding

    xs = np.linspace(grid_min_np[0], grid_max_np[0], resolution, dtype=np.float32)
    ys = np.linspace(grid_min_np[1], grid_max_np[1], resolution, dtype=np.float32)
    zs = np.linspace(grid_min_np[2], grid_max_np[2], resolution, dtype=np.float32)
    meshgrid = np.meshgrid(xs, ys, zs, indexing="ij")
    query_points = np.stack(meshgrid, axis=-1).reshape(-1, 3)

    signed_distance = trimesh.proximity.signed_distance(mesh, query_points).astype(np.float32)
    sdf_grid = signed_distance.reshape(resolution, resolution, resolution)

    return SDFVolume(
        sdf_grid=torch.from_numpy(sdf_grid).unsqueeze(0).unsqueeze(0),
        grid_min=torch.from_numpy(grid_min_np),
        grid_max=torch.from_numpy(grid_max_np),
        resolution=resolution,
    )


def query_sdf(
    sdf_volume: SDFVolume,
    hand_points: torch.Tensor,
) -> torch.Tensor:
    validate_batched_points("hand_points", hand_points)

    sdf_grid = sdf_volume.sdf_grid.to(device=hand_points.device, dtype=hand_points.dtype)
    grid_min = sdf_volume.grid_min.to(device=hand_points.device, dtype=hand_points.dtype)
    grid_max = sdf_volume.grid_max.to(device=hand_points.device, dtype=hand_points.dtype)
    validate_same_device(
        ("hand_points", hand_points),
        ("sdf_grid", sdf_grid),
        ("grid_min", grid_min),
        ("grid_max", grid_max),
    )

    scale = grid_max - grid_min
    if torch.any(scale <= 0):
        raise RuntimeError(f"SDF bounds are invalid: grid_min={grid_min}, grid_max={grid_max}")

    normalized = 2.0 * (hand_points - grid_min.view(1, 1, 3)) / scale.view(1, 1, 3) - 1.0
    normalized = normalized[..., [2, 1, 0]]
    sample_grid = normalized.view(hand_points.shape[0], hand_points.shape[1], 1, 1, 3)

    sampled = F.grid_sample(
        sdf_grid.expand(hand_points.shape[0], -1, -1, -1, -1),
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[:, 0, :, 0, 0]
