"""Bridge between local evaluators and GOAG's native inference code."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("goag_worker.py")
DEFAULT_PYTHON = Path("/data/home/wjh/miniforge3/envs/grasp-generator/bin/python")
DEFAULT_REPO = ROOT / "data/githubRepo/GOAG"
DEFAULT_DATA_ROOT = ROOT / "data/githubRepo/GOAG_DATA"
DEFAULT_HAND_ASSETS_ROOT = ROOT / "data/HandsAndObejects/hands"


class GoagPolicyFailure(RuntimeError):
    """GOAG exhausted its proposal budget without producing a usable grasp."""


def validate_goag_runtime(repo: Path, data_root: Path, hand: str,
                          hand_assets_root: Path = DEFAULT_HAND_ASSETS_ROOT) -> None:
    repo, data_root = Path(repo), Path(data_root)
    local_urdf = (Path(hand_assets_root) / "allegro_hand/allegro_hand_right.urdf"
                  if hand == "allegro" else
                  Path(hand_assets_root) / "shadow_hand/shadow_hand_right.urdf")
    required = [
        repo / f"logs/{hand}_cvae_0801/ckpts_dir/{hand}_cvae_0801_state_dict.pth",
        repo / f"logs/{hand}_pointnet_0801/ckpts_dir/{hand}_pointnet_0801_state_dict.pth",
        data_root / f"workspaces/{hand}_workspace.pt",
        local_urdf,
    ]
    if hand == "shadowhand":
        required.append(data_root / "urdf/robot/shadowhand/handprint/palm_filtered.pt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "GOAG inference data is incomplete. Extract the official GOAG_DATA "
            "release and pass --goag-data-root. Missing:\n  " + "\n  ".join(missing)
        )


def run_goag(points_with_normals: np.ndarray, *, hand: str,
             data_root: Path = DEFAULT_DATA_ROOT,
             hand_assets_root: Path = DEFAULT_HAND_ASSETS_ROOT,
             python: Path = DEFAULT_PYTHON, repo: Path = DEFAULT_REPO,
             seed: int = 0, num_samples: int = 1, radius: float = 0.01,
             max_iterations: int = 150, max_contact_tries: int = 20,
             min_palm_height_above_bottom: float = 0.005) -> np.ndarray:
    """Return native GOAG rows: translation(3), XYZ Euler(3), hand joints."""
    if hand not in {"allegro", "shadowhand"}:
        raise ValueError(f"unsupported GOAG hand: {hand}")
    repo, data_root = Path(repo).resolve(), Path(data_root).resolve()
    hand_assets_root = Path(hand_assets_root).resolve()
    validate_goag_runtime(repo, data_root, hand, hand_assets_root)
    points = np.asarray(points_with_normals, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 6 or len(points) < 4:
        raise ValueError(f"points_with_normals must have shape (N, 6), got {points.shape}")
    normal_norm = np.linalg.norm(points[:, 3:], axis=1)
    if np.any(~np.isfinite(points)) or float(normal_norm.min()) < 0.5:
        raise ValueError("GOAG input must contain finite points and unit surface normals")
    with tempfile.TemporaryDirectory(prefix="goag_bridge_") as temporary:
        temporary = Path(temporary)
        input_path, output_path = temporary / "input.npy", temporary / "output.npy"
        np.save(input_path, points)
        command = [str(python), str(WORKER), "--repo", str(repo),
                   "--data-root", str(data_root), "--hand-assets-root", str(hand_assets_root),
                   "--input", str(input_path),
                   "--output", str(output_path), "--hand", hand,
                   "--seed", str(seed), "--num-samples", str(num_samples),
                   "--radius", str(radius), "--max-iterations", str(max_iterations),
                   "--max-contact-tries", str(max_contact_tries),
                   "--min-palm-height-above-bottom", str(min_palm_height_above_bottom)]
        env = os.environ.copy()
        env["PYTHON_HOME_PATH"] = str(repo.parent) + os.sep
        env["PYTHON_DATA_PATH"] = str(data_root.parent) + os.sep
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        try:
            subprocess.run(command, cwd=repo, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 20:
                raise GoagPolicyFailure(
                    "GOAG found no force-closure proposal within its sampling budget"
                ) from None
            raise
        result = np.asarray(np.load(output_path), dtype=np.float32)
    expected = 22 if hand == "allegro" else 28
    if result.ndim == 1:
        result = result[None]
    if result.ndim != 2 or result.shape[1] != expected:
        raise RuntimeError(f"GOAG returned {result.shape}; expected (K, {expected})")
    return result


def goag_pose_to_robot(q: np.ndarray, *, hand: str,
                       object_translation_world: np.ndarray | None = None,
                       object_rotation_world: np.ndarray | None = None) -> dict:
    """Convert GOAG's object-local native pose to the local URDF convention."""
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    rotation = Rotation.from_euler("XYZ", q[3:6])
    translation = q[:3].copy()
    joints = q[6:].copy()
    if hand == "allegro":
        if joints.size != 16:
            raise ValueError(f"Allegro GOAG pose has {joints.size} joints, expected 16")
        # Local optimizer chain order is already joint_0.0 ... joint_15.0.
        joint_names = [f"joint_{index}.0" for index in range(16)]
    elif hand == "shadowhand":
        if joints.size != 22:
            raise ValueError(f"Shadow GOAG pose has {joints.size} joints, expected 22")
        palm_rotation = rotation
        translation -= palm_rotation.apply([0.0, -0.010, 0.24701])
        rotation = palm_rotation * Rotation.from_euler("z", -np.pi / 2.0)
        joints = np.concatenate((np.zeros(2, np.float32), joints))
        joint_names = [
            "WRJ2", "WRJ1", "FFJ4", "FFJ3", "FFJ2", "FFJ1", "MFJ4", "MFJ3", "MFJ2", "MFJ1",
            "RFJ4", "RFJ3", "RFJ2", "RFJ1", "LFJ5", "LFJ4", "LFJ3", "LFJ2",
            "LFJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
        ]
    else:
        raise ValueError(f"unsupported GOAG hand: {hand}")
    local_translation = translation.copy()
    local_rotation = rotation
    if object_translation_world is not None:
        if object_rotation_world is None:
            raise ValueError("object_rotation_world is required with object_translation_world")
        object_rotation_world = np.asarray(object_rotation_world, np.float32).reshape(3, 3)
        translation = object_rotation_world @ translation + np.asarray(object_translation_world)
        rotation = Rotation.from_matrix(object_rotation_world) * rotation
    return {"robot_trans": translation.astype(np.float32),
            "robot_global_orient": rotation.as_rotvec().astype(np.float32),
            "robot_joints": joints.astype(np.float32), "robot_joint_names": joint_names,
            "local_trans": local_translation, "local_global_orient": local_rotation.as_rotvec(),
            "native_qpos": q, "source": "GOAG"}
