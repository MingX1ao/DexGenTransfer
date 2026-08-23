"""Adapters for the native DexGrasp-Anything Shadow-Hand output."""
from __future__ import annotations

import pickle
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


# DGA's Shadow URDF is rooted directly at ``forearm``. The standalone Shadow
# URDF used by this project has an additional world -> forearm fixed joint with
# +90 degrees about z. Cancel that local-frame rotation before applying a DGA
# global pose, otherwise the whole hand is rotated twice around its root.
_DGA_TO_LOCAL_SHADOW_ROTATION = Rotation.from_euler("z", -np.pi / 2.0)


def load_results(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        result = pickle.load(handle)
    if not isinstance(result, dict) or "sample_qpos" not in result:
        raise ValueError(f"{path} is not a DGA result (missing sample_qpos)")
    return result


def load_policy_object_points(dataset_root: Path, object_name: str, *,
                              seed: int = 0, num_points: int = 2048) -> np.ndarray:
    """Load an official DGA ``object_pcds_nors.pkl`` object and subsample it."""
    dataset_root = Path(dataset_root).expanduser().resolve()
    with (dataset_root / "object_pcds_nors.pkl").open("rb") as handle:
        objects = pickle.load(handle)
    if object_name not in objects:
        available = sorted(str(k) for k in objects)[:8]
        raise KeyError(f"{object_name!r} is absent from {dataset_root}; examples={available}")
    points = np.asarray(objects[object_name], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 6 or len(points) < num_points:
        raise ValueError(f"invalid DGA point cloud for {object_name}: {points.shape}")
    # Match the official Dataset: test uses seed 0, permutation, first 2048.
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(points))[:num_points]
    return points[indices]


def infer_direct(*, points_with_normals: np.ndarray, repo: Path,
                 checkpoint: Path, python: Path, output: Path,
                 gpu: int = 0, seed: int = 0) -> np.ndarray:
    """Run one object directly, without DGA dataset-container files."""
    repo = Path(repo).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    python = Path(python).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    input_path = output.with_suffix(".input.npy")
    np.save(input_path, np.asarray(points_with_normals, dtype=np.float32))
    worker = Path(__file__).with_name("dga_direct_worker.py")
    subprocess.run([str(python), str(worker), "--repo", str(repo),
                    "--checkpoint", str(checkpoint), "--input", str(input_path),
                    "--output", str(output), "--gpu", str(gpu),
                    "--seed", str(seed)], check=True)
    input_path.unlink(missing_ok=True)
    return np.asarray(np.load(output), dtype=np.float32).reshape(-1)


def shadow_pose_from_q(q: np.ndarray, *, object_translation_world: np.ndarray | None = None,
                       object_rotation_world: np.ndarray | None = None,
                       translation_scale: float = 1.0,
                       object_local_offset: np.ndarray | None = None) -> dict[str, Any]:
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    if q.size != 33:
        raise ValueError(f"DGA qpos must contain 33 values, got {q.size}")
    first, second = q[3:6], q[6:9]
    rotation = np.zeros((3, 3), dtype=np.float32)
    rotation[:, 0], rotation[:, 1] = first, second
    rotation[:, 0] /= max(np.linalg.norm(rotation[:, 0]), 1e-8)
    rotation[:, 1] -= rotation[:, 0] * np.dot(rotation[:, 0], rotation[:, 1])
    if np.linalg.norm(rotation[:, 1]) < 1e-8:
        rotation[:, :2] = np.eye(3, dtype=np.float32)[:, :2]
    else:
        rotation[:, 1] /= np.linalg.norm(rotation[:, 1])
    rotation[:, 2] = np.cross(rotation[:, 0], rotation[:, 1])
    local_rotation = (
        Rotation.from_matrix(rotation) * _DGA_TO_LOCAL_SHADOW_ROTATION
    )
    local_trans = q[:3].astype(np.float32) * float(translation_scale)
    if object_local_offset is not None:
        local_trans = local_trans + np.asarray(object_local_offset, dtype=np.float32).reshape(3)
    if object_translation_world is None:
        trans = local_trans
        world_rotation = local_rotation
    else:
        if object_rotation_world is None:
            raise ValueError("object_rotation_world is required with object_translation_world")
        object_translation_world = np.asarray(object_translation_world, dtype=np.float32).reshape(3)
        object_rotation_world = np.asarray(object_rotation_world, dtype=np.float32).reshape(3, 3)
        trans = object_rotation_world @ local_trans + object_translation_world
        world_rotation = Rotation.from_matrix(object_rotation_world) * local_rotation
    return {"robot_trans": trans.astype(np.float32),
            "robot_global_orient": world_rotation.as_rotvec().astype(np.float32),
            "robot_joints": q[9:], "robot_joint_names": None,
            "local_trans": local_trans, "local_global_orient": local_rotation.as_rotvec().astype(np.float32),
            "source": "DexGrasp-Anything"}


def _array(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _lookup(mapping: dict[str, Any], object_id: str) -> Any:
    candidates = (object_id, str(object_id), Path(object_id).stem)
    for key in candidates:
        if key in mapping:
            return mapping[key]
    # DGA names sometimes include a dataset prefix.
    matches = [value for key, value in mapping.items() if str(key).endswith(object_id)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"object {object_id!r} is absent from DGA sample_qpos")


def shadow_pose(results: dict[str, Any], object_id: str, *, sample: int = 0,
                translation_scale: float = 1.0) -> dict[str, Any]:
    rows = _lookup(results["sample_qpos"], object_id)
    rows = _array(rows)
    if rows.ndim == 1:
        rows = rows[None, :]
    if not 0 <= sample < rows.shape[0]:
        raise IndexError(f"sample {sample} outside DGA proposals for {object_id}")
    q = np.asarray(rows[sample], dtype=np.float32)
    if q.size != 33:
        raise ValueError(f"DGA qpos must contain 33 values (3+6+24), got {q.size}")
    # DGA stores rotation as 6D columns, matching its rot_to_orthod6d helper.
    first, second = q[3:6], q[6:9]
    rotation = np.zeros((3, 3), dtype=np.float32)
    rotation[:, 0], rotation[:, 1] = first, second
    rotation[:, 0] /= max(np.linalg.norm(rotation[:, 0]), 1e-8)
    rotation[:, 1] -= rotation[:, 0] * np.dot(rotation[:, 0], rotation[:, 1])
    second_norm = np.linalg.norm(rotation[:, 1])
    if second_norm < 1e-8:
        rotation[:, 0] = (1.0, 0.0, 0.0)
        rotation[:, 1] = (0.0, 1.0, 0.0)
    else:
        rotation[:, 1] /= second_norm
    rotation[:, 2] = np.cross(rotation[:, 0], rotation[:, 1])
    local_rotation = (
        Rotation.from_matrix(rotation) * _DGA_TO_LOCAL_SHADOW_ROTATION
    )
    return {
        "robot_trans": (q[:3] * float(translation_scale)).astype(np.float32),
        "robot_global_orient": local_rotation.as_rotvec().astype(np.float32),
        "robot_joints": q[9:].astype(np.float32),
        "robot_joint_names": None,
        "source": "DexGrasp-Anything",
        "sample": int(sample),
    }
