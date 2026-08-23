"""Adapters for the native DexGrasp-Anything Shadow-Hand output."""
from __future__ import annotations

import pickle
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def load_results(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        result = pickle.load(handle)
    if not isinstance(result, dict) or "sample_qpos" not in result:
        raise ValueError(f"{path} is not a DGA result (missing sample_qpos)")
    return result


def infer_direct(*, points_with_normals: np.ndarray, repo: Path,
                 checkpoint: Path, python: Path, output: Path,
                 gpu: int = 0) -> np.ndarray:
    """Run one object directly, without DGA dataset-container files."""
    input_path = output.with_suffix(".input.npy")
    np.save(input_path, np.asarray(points_with_normals, dtype=np.float32))
    worker = Path(__file__).with_name("dga_direct_worker.py")
    subprocess.run([str(python), str(worker), "--repo", str(repo),
                    "--checkpoint", str(checkpoint), "--input", str(input_path),
                    "--output", str(output), "--gpu", str(gpu)], check=True)
    input_path.unlink(missing_ok=True)
    return np.asarray(np.load(output), dtype=np.float32).reshape(-1)


def shadow_pose_from_q(q: np.ndarray) -> dict[str, Any]:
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
    return {"robot_trans": q[:3], "robot_global_orient": Rotation.from_matrix(rotation).as_rotvec().astype(np.float32), "robot_joints": q[9:], "robot_joint_names": None, "source": "DexGrasp-Anything"}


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
    return {
        "robot_trans": (q[:3] * float(translation_scale)).astype(np.float32),
        "robot_global_orient": Rotation.from_matrix(rotation).as_rotvec().astype(np.float32),
        "robot_joints": q[9:].astype(np.float32),
        "robot_joint_names": None,
        "source": "DexGrasp-Anything",
        "sample": int(sample),
    }
