from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import transforms3d.euler


TRANSLATION_NAMES = ("WRJTx", "WRJTy", "WRJTz")
ROTATION_NAMES = ("WRJRx", "WRJRy", "WRJRz")
JOINT_NAMES = (
    "robot0:FFJ3",
    "robot0:FFJ2",
    "robot0:FFJ1",
    "robot0:FFJ0",
    "robot0:MFJ3",
    "robot0:MFJ2",
    "robot0:MFJ1",
    "robot0:MFJ0",
    "robot0:RFJ3",
    "robot0:RFJ2",
    "robot0:RFJ1",
    "robot0:RFJ0",
    "robot0:LFJ4",
    "robot0:LFJ3",
    "robot0:LFJ2",
    "robot0:LFJ1",
    "robot0:LFJ0",
    "robot0:THJ4",
    "robot0:THJ3",
    "robot0:THJ2",
    "robot0:THJ1",
    "robot0:THJ0",
)

DEXGRASPNET_Y_UP_TO_Z = np.asarray(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)
DEXGRASPNET_Z_UP_IDENTITY = np.eye(3, dtype=np.float32)


def dexgraspnet_up_alignment(object_code: str) -> np.ndarray:
    """Map a source-specific DexGraspNet up axis onto world +Z."""
    prefix = str(object_code).partition("-")[0]
    if prefix == "core":
        return DEXGRASPNET_Y_UP_TO_Z
    if prefix in {"sem", "mujoco", "ddg"}:
        return DEXGRASPNET_Z_UP_IDENTITY
    raise ValueError(
        f"unknown DexGraspNet object prefix {prefix!r}; inspect its up axis first"
    )


@dataclass(frozen=True)
class DexGraspNetRoots:
    repo_root: Path

    @property
    def grasp_root(self) -> Path:
        return self.repo_root / "dexgraspnet"

    @property
    def mesh_root(self) -> Path:
        return self.repo_root / "meshdata"


@dataclass(frozen=True)
class DexGraspTarget:
    object_code: str
    grasp_index: int
    scale: float
    wrist_translation: np.ndarray
    wrist_rotation_matrix: np.ndarray
    wrist_rot6d: np.ndarray
    hand_joint_positions: np.ndarray

    @property
    def hand_pose(self) -> np.ndarray:
        return np.concatenate(
            [
                self.wrist_translation.astype(np.float32),
                self.wrist_rot6d.astype(np.float32),
                self.hand_joint_positions.astype(np.float32),
            ],
            axis=0,
        )


def list_grasp_files(grasp_root: Path) -> list[Path]:
    grasp_files = sorted(Path(grasp_root).glob("*.npy"))
    if not grasp_files:
        raise FileNotFoundError(f"no DexGraspNet .npy files found in {grasp_root}")
    return grasp_files


def mesh_path_for_object(mesh_root: Path, object_code: str) -> Path:
    mesh_path = Path(mesh_root) / object_code / "coacd" / "decomposed.obj"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"missing DexGraspNet mesh: {mesh_path}")
    return mesh_path


def load_coacd_mesh(
    mesh_root: Path,
    object_code: str,
) -> tuple[np.ndarray, np.ndarray]:
    coacd_root = Path(mesh_root) / object_code / "coacd"
    paths = sorted(coacd_root.glob("coacd_convex_piece_*.obj"))
    if not paths:
        raise FileNotFoundError(f"missing COACD convex pieces: {coacd_root}")
    vertices = []
    faces = []
    offset = 0
    for path in paths:
        part_vertices, part_faces = load_obj_mesh(path)
        vertices.append(part_vertices)
        faces.append(part_faces + offset)
        offset += part_vertices.shape[0]
    return np.concatenate(vertices, axis=0), np.concatenate(faces, axis=0)


def load_grasp_entries(grasp_path: Path) -> np.ndarray:
    entries = np.load(grasp_path, allow_pickle=True)
    if entries.ndim != 1 or entries.dtype != object:
        raise ValueError(f"expected 1-D object array in {grasp_path}, got {entries.shape} {entries.dtype}")
    return entries


def parse_grasp_entry(object_code: str, grasp_index: int, entry: Any) -> DexGraspTarget:
    if not isinstance(entry, dict):
        raise TypeError(f"{object_code}[{grasp_index}] is not a dict")
    if set(entry.keys()) != {"qpos", "scale"}:
        raise ValueError(f"{object_code}[{grasp_index}] keys must be exactly qpos, scale")
    qpos = entry["qpos"]
    if not isinstance(qpos, dict):
        raise TypeError(f"{object_code}[{grasp_index}].qpos is not a dict")
    expected = set(TRANSLATION_NAMES + ROTATION_NAMES + JOINT_NAMES)
    if set(qpos.keys()) != expected:
        missing = sorted(expected - set(qpos.keys()))
        extra = sorted(set(qpos.keys()) - expected)
        raise ValueError(f"{object_code}[{grasp_index}].qpos mismatch missing={missing} extra={extra}")
    translation = np.asarray([float(qpos[name]) for name in TRANSLATION_NAMES], dtype=np.float32)
    euler_xyz = [float(qpos[name]) for name in ROTATION_NAMES]
    rotation = np.asarray(transforms3d.euler.euler2mat(*euler_xyz), dtype=np.float32)
    rot6d = rotation[:, :2].T.reshape(-1).astype(np.float32)
    joints = np.asarray([float(qpos[name]) for name in JOINT_NAMES], dtype=np.float32)
    scale = float(entry["scale"])
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{object_code}[{grasp_index}].scale must be positive")
    return DexGraspTarget(
        object_code=object_code,
        grasp_index=int(grasp_index),
        scale=scale,
        wrist_translation=translation,
        wrist_rotation_matrix=rotation,
        wrist_rot6d=rot6d,
        hand_joint_positions=joints,
    )


def load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    raise ValueError(f"invalid vertex at {path}:{line_number}")
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) != 3:
                    raise ValueError(f"non-triangle face at {path}:{line_number}")
                faces.append([_parse_obj_index(token, len(vertices), path, line_number) for token in parts])
    if not vertices or not faces:
        raise ValueError(f"mesh must contain vertices and triangular faces: {path}")
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def sample_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float,
    num_points: int,
    seed: int,
) -> np.ndarray:
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    scaled_vertices = np.asarray(vertices, dtype=np.float32) * np.float32(scale)
    triangles = scaled_vertices[np.asarray(faces, dtype=np.int64)]
    triangles, areas = _filter_degenerate_triangles(triangles)
    if not np.all(np.isfinite(areas)) or float(areas.sum()) <= 0.0:
        raise ValueError("mesh surface area must be positive")
    rng = np.random.default_rng(seed)
    face_indices = rng.choice(len(triangles), size=num_points, p=areas / areas.sum())
    selected = triangles[face_indices]
    u = rng.random(num_points, dtype=np.float32)
    v = rng.random(num_points, dtype=np.float32)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    points = selected[:, 0] + u[:, None] * (selected[:, 1] - selected[:, 0]) + v[:, None] * (
        selected[:, 2] - selected[:, 0]
    )
    return points.astype(np.float32)


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**32)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _parse_obj_index(token: str, vertex_count: int, path: Path, line_number: int) -> int:
    raw = token.split("/")[0]
    index = int(raw)
    if index < 0:
        index = vertex_count + index + 1
    if index <= 0 or index > vertex_count:
        raise ValueError(f"face index out of range at {path}:{line_number}")
    return index - 1


def _triangle_areas(triangles: np.ndarray) -> np.ndarray:
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return (0.5 * np.linalg.norm(cross, axis=1)).astype(np.float64)


def _filter_degenerate_triangles(triangles: np.ndarray, *, area_eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    areas = _triangle_areas(triangles)
    valid = np.isfinite(areas) & (areas > area_eps)
    if not np.any(valid):
        return triangles[:0], areas[:0]
    return triangles[valid], areas[valid]
