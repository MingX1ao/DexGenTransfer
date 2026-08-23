"""Bridge for running the external DexDiffuser policy in its own environment.

The local evaluation programs use this module from the project environment.  The
worker is executed with DexDiffuser's Python interpreter and returns the native
Allegro vector ``[translation(3), rot6d(6), joints(16)]``.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("dexdiffuser_worker.py")
DEFAULT_PYTHON = Path("/data/home/wjh/miniforge3/envs/dexdiff/bin/python")
DEFAULT_REPO = ROOT / "data/githubRepo/DexDiffuser"


def run_dexdiffuser(
    points: np.ndarray,
    *,
    python: Path = DEFAULT_PYTHON,
    repo: Path = DEFAULT_REPO,
    checkpoint: Path | None = None,
    steps: int = 100,
    seed: int = 0,
    num_samples: int = 1,
) -> np.ndarray:
    """Generate one or more native DexDiffuser Allegro grasps for ``points``."""
    repo = Path(repo).expanduser().resolve()
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    checkpoint = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint
        else repo / "ckpts/sampler/model_200.pth"
    )
    with tempfile.TemporaryDirectory(prefix="dexdiffuser_bridge_") as td:
        td = Path(td)
        input_path, output_path = td / "input.npz", td / "output.npy"
        np.savez(input_path, points=points)
        command = [
            str(python), str(WORKER), "--repo", str(repo), "--input", str(input_path),
            "--output", str(output_path), "--checkpoint", str(checkpoint),
            "--steps", str(int(steps)), "--seed", str(int(seed)),
            "--num-samples", str(int(num_samples)),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(command, cwd=repo, env=env, check=True)
        result = np.asarray(np.load(output_path), dtype=np.float32)
    if result.ndim == 1:
        result = result[None, :]
    if result.ndim != 2 or result.shape[1] != 25:
        raise RuntimeError(f"DexDiffuser returned {result.shape}; expected (K, 25)")
    return result


def allegro_grasp_to_robot(
    qpos: np.ndarray,
    points: np.ndarray | None = None,
    joint_names=None,
    object_translation_world: np.ndarray | None = None,
    object_rotation_world: np.ndarray | None = None,
    local_translation_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Convert the native vector to this project's robot pose fields.

    DexDiffuser outputs an object-local pose. Transform it into world frame
    when the object's world pose is supplied.
    """
    qpos = np.asarray(qpos, dtype=np.float32).reshape(25)
    if local_translation_scale <= 0.0:
        raise ValueError("local_translation_scale must be positive")
    local_trans = qpos[:3] / float(local_translation_scale)
    local_rotation = Rotation.from_matrix(_rot6d_matrix(qpos[3:9]))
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
    matrix = world_rotation.as_rotvec()
    joints = _angle_denormalize(qpos[9:])
    return {
        "robot_trans": trans.astype(np.float32),
        "robot_global_orient": matrix.astype(np.float32),
        "robot_joints": joints.astype(np.float32),
        "robot_joint_names": (
            list(joint_names)
            if joint_names is not None
            else [f"allegro_joint_{i}" for i in range(16)]
        ),
        "native_qpos": qpos,
    }


def _rot6d_matrix(values: np.ndarray) -> np.ndarray:
    """Decode 6D rotation exactly as DexDiffuser's robust implementation.

    The checkpoint was trained/evaluated with
    ``robust_compute_rotation_matrix_from_ortho6d``. A conventional
    Gram-Schmidt decoder is numerically valid but produces a different pose
    for the same network output.
    """
    values = np.asarray(values, dtype=np.float32).reshape(2, 3)

    def normalize(vector: np.ndarray) -> np.ndarray:
        return vector / max(float(np.linalg.norm(vector)), 1e-8)

    x_raw, y_raw = values
    x = normalize(x_raw)
    y = normalize(y_raw)
    middle = normalize(x + y)
    orthmid = normalize(x - y)
    x = normalize(middle + orthmid)
    y = normalize(middle - orthmid)
    z = normalize(np.cross(x, y))
    return np.stack((x, y, z), axis=1)


def _angle_denormalize(values: np.ndarray) -> np.ndarray:
    lower = np.array(
        [-.47, -.196, -.174, -.227, -.47, -.196, -.174, -.227,
         -.47, -.196, -.174, -.227, .263, -.105, -.189, -.162], np.float32)
    upper = np.array(
        [.47, 1.61, 1.709, 1.618, .47, 1.61, 1.709, 1.618,
         .47, 1.61, 1.709, 1.618, 1.396, 1.163, 1.644, 1.719], np.float32)
    return ((np.asarray(values) + 1.0) * 0.5) * (upper - lower) + lower
