"""URDF geometry shared by collision sampling and visual mesh export."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def resolve_urdf_mesh_path(urdf_path: Path, filename: str) -> Path:
    if filename.startswith("package://"):
        relative = filename.removeprefix("package://")
        parts = Path(relative).parts
        if len(parts) >= 2 and parts[0] == urdf_path.parent.name:
            relative = str(Path(*parts[1:]))
        return (urdf_path.parent / relative).resolve()
    path = Path(filename)
    if path.is_absolute():
        return path
    return (urdf_path.parent / path).resolve()


def origin_matrix(origin_element: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    if origin_element is None:
        return matrix
    xyz = parse_vector(origin_element.attrib.get("xyz", "0 0 0"), size=3)
    rpy = parse_vector(origin_element.attrib.get("rpy", "0 0 0"), size=3)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix().astype(np.float32)
    matrix[:3, 3] = xyz
    return matrix


def parse_vector(text: str, *, size: int) -> np.ndarray:
    values = np.asarray([float(value) for value in text.split()], dtype=np.float32)
    if values.shape != (size,):
        raise ValueError(f"expected {size} values, got {text!r}")
    return values
