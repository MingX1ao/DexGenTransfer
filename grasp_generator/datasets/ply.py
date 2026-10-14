from __future__ import annotations

from pathlib import Path

import numpy as np


def write_point_cloud_ply(path: Path, points: np.ndarray, rgb: tuple[int, int, int]) -> None:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if len(rgb) != 3 or any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"rgb must be three values in [0, 255], got {rgb}")
    colors = np.repeat(np.asarray(rgb, dtype=np.uint8)[None, :], points.shape[0], axis=0)
    write_colored_point_cloud_ply(path, points, colors)


def write_colored_point_cloud_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if colors.shape != points.shape:
        raise ValueError(f"colors must have shape {points.shape}, got {colors.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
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
        for (x, y, z), (red, green, blue) in zip(points, colors):
            handle.write(f"{float(x):.8f} {float(y):.8f} {float(z):.8f} {red} {green} {blue}\n")


def write_colored_mesh_ply(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
) -> None:
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.uint8)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {faces.shape}")
    if colors.shape != vertices.shape:
        raise ValueError(f"colors must have shape {vertices.shape}, got {colors.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {vertices.shape[0]}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write(f"element face {faces.shape[0]}\n")
        handle.write("property list uchar int vertex_indices\n")
        handle.write("end_header\n")
        for (x, y, z), (red, green, blue) in zip(vertices, colors):
            handle.write(f"{float(x):.8f} {float(y):.8f} {float(z):.8f} {red} {green} {blue}\n")
        for i, j, k in faces:
            handle.write(f"3 {int(i)} {int(j)} {int(k)}\n")
