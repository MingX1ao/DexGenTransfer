"""Bridge from common evaluators to DRO-Grasp's native inference pipeline."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("dro_worker.py")
DEFAULT_PYTHON = Path("/data/home/wjh/miniforge3/envs/grasp-generator/bin/python")
DEFAULT_REPO = ROOT / "data/githubRepo/DRO-Grasp"
DEFAULT_PARTIAL_CHECKPOINT = DEFAULT_REPO / "ckpt/model/model_3robots_partial.pth"


def checkpoint_path(repo: Path, hand: str) -> Path:
    if hand not in {"allegro", "shadowhand"}:
        raise ValueError(f"unsupported DRO hand: {hand}")
    return Path(repo) / f"ckpt/model/model_{hand}.pth"


def validate_dro_runtime(repo: Path, python: Path, hand: str) -> None:
    repo = Path(repo).resolve()
    required = [
        Path(python), checkpoint_path(repo, hand),
        repo / f"data/PointCloud/robot/{hand}.pt",
        repo / "data/data_urdf/robot/urdf_assets_meta.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("DRO-Grasp inference files are missing:\n  " + "\n  ".join(missing))


def run_dro(
    points: np.ndarray,
    *,
    hand: str,
    python: Path = DEFAULT_PYTHON,
    repo: Path = DEFAULT_REPO,
    checkpoint: Path | None = None,
    seed: int = 0,
    num_samples: int = 1,
    optimization_steps: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    """Return native rows ``translation(3), intrinsic XYZ Euler(3), joints``."""
    repo, python = Path(repo).resolve(), Path(python).resolve()
    validate_dro_runtime(repo, python, hand)
    checkpoint = Path(checkpoint).resolve() if checkpoint else checkpoint_path(repo, hand)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DRO-Grasp checkpoint not found: {checkpoint}")
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (512, 3) or not np.isfinite(points).all():
        raise ValueError(f"points must be finite with shape (512, 3), got {points.shape}")
    if num_samples < 1 or optimization_steps < 1:
        raise ValueError("num_samples and optimization_steps must be positive")
    with tempfile.TemporaryDirectory(prefix="dro_bridge_") as temporary:
        temporary = Path(temporary)
        input_path, output_path = temporary / "input.npy", temporary / "output.npy"
        np.save(input_path, points)
        command = [
            str(python), str(WORKER), "--repo", str(repo), "--input", str(input_path),
            "--output", str(output_path), "--checkpoint", str(checkpoint), "--hand", hand,
            "--seed", str(seed), "--num-samples", str(num_samples),
            "--optimization-steps", str(optimization_steps), "--device", device,
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("MPLCONFIGDIR", str(temporary / "matplotlib"))
        subprocess.run(command, cwd=repo, env=env, check=True)
        result = np.asarray(np.load(output_path), dtype=np.float32)
    expected = 22 if hand == "allegro" else 30
    if result.ndim == 1:
        result = result[None]
    if result.ndim != 2 or result.shape[1] != expected:
        raise RuntimeError(f"DRO-Grasp returned {result.shape}; expected (K, {expected})")
    return result


def dro_pose_to_robot(
    q: np.ndarray,
    *,
    hand: str,
    object_translation_world: np.ndarray | None = None,
    object_rotation_world: np.ndarray | None = None,
) -> dict:
    """Convert the native object-local pose without changing hand embodiment."""
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    expected = 22 if hand == "allegro" else 30
    if q.size != expected:
        raise ValueError(f"{hand} DRO pose has {q.size} values, expected {expected}")
    translation = q[:3].copy()
    rotation = Rotation.from_euler("XYZ", q[3:6])
    joints = q[6:].copy()
    if hand == "allegro":
        joint_names = [f"joint_{index}.0" for index in range(16)]
        hand_type = "allegro_hand_left"
    elif hand == "shadowhand":
        # DRO optimizes against an extended URDF whose virtual root attaches
        # to the forearm with identity rotation. The local hand-only Shadow
        # URDF has a fixed +90 degree world-to-forearm rotation, so cancel it
        # in the predicted root frame before applying the object world pose.
        rotation = rotation * Rotation.from_euler("z", -np.pi / 2.0)
        joint_names = [
            "WRJ2", "WRJ1", "FFJ4", "FFJ3", "FFJ2", "FFJ1",
            "MFJ4", "MFJ3", "MFJ2", "MFJ1", "RFJ4", "RFJ3", "RFJ2", "RFJ1",
            "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
            "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
        ]
        hand_type = "shadow_hand_right"
    else:
        raise ValueError(f"unsupported DRO hand: {hand}")
    local_translation = translation.copy()
    local_rotation = rotation
    if object_translation_world is not None:
        if object_rotation_world is None:
            raise ValueError("object_rotation_world is required with object_translation_world")
        object_rotation_world = np.asarray(object_rotation_world, np.float32).reshape(3, 3)
        translation = object_rotation_world @ translation + np.asarray(
            object_translation_world, np.float32
        ).reshape(3)
        rotation = Rotation.from_matrix(object_rotation_world) * rotation
    return {
        "robot_trans": translation.astype(np.float32),
        "robot_global_orient": rotation.as_rotvec().astype(np.float32),
        "robot_joints": joints.astype(np.float32),
        "robot_joint_names": joint_names,
        "local_trans": local_translation,
        "local_global_orient": local_rotation.as_rotvec().astype(np.float32),
        "native_qpos": q,
        "hand_type": hand_type,
        "source": "DRO-Grasp",
    }
