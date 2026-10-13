from __future__ import annotations

import os
import subprocess
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name('dexgraspnet2_worker.py')
DEFAULT_PYTHON = Path('/data/home/wjh/miniforge3/envs/dgn2/bin/python')
DEFAULT_REPO = ROOT / 'data/githubRepo/DexGraspNet2'
DEFAULT_CHECKPOINT = DEFAULT_REPO / 'ckpt/ckpt/ckpt_50000.pth'

# Official poses are rooted at ``hand_base_link``. RoboDex adds a fixed
# ``base -> palm_lower`` joint before that link.
_PALM_FROM_BASE_TRANSLATION = np.asarray((0.0, 0.038, 0.098), np.float32)
_PALM_FROM_BASE_ROTATION = Rotation.from_euler("y", -np.pi / 2.0)
def run_dexgraspnet2(
    points, *, python=DEFAULT_PYTHON, repo=DEFAULT_REPO,
    checkpoint=DEFAULT_CHECKPOINT, device="cuda:0", grasp_num=128, seed=0,
    edge=None,
):
    python = Path(python).expanduser().resolve()
    repo = Path(repo).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    points = np.asarray(points, np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    with tempfile.TemporaryDirectory(prefix='dgn2_') as td:
        td = Path(td)
        inp = td / ("points.npz" if edge is not None else "points.npy")
        out = td / "pose.npz"
        if edge is None:
            np.save(inp, points)
        else:
            np.savez(inp, points=points, edge=np.asarray(edge, dtype=np.int64))
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([
            str(python), str(WORKER), "--repo", str(repo), "--checkpoint", str(checkpoint),
            "--input", str(inp), "--output", str(out), "--device", device,
            "--grasp-num", str(grasp_num), "--seed", str(seed),
        ], cwd=repo, env=env, check=True)
        result = np.load(out)
        return (
            np.asarray(result["rotation"], np.float32),
            np.asarray(result["translation"], np.float32),
            np.asarray(result["joints"], np.float32),
            float(result["score"]),
        )


def leap_pose_to_robot(
    rotation, translation, joints, *, object_translation_world=None,
    object_rotation_world=None,
):
    r = Rotation.from_matrix(np.asarray(rotation, np.float32).reshape(3, 3))
    t = np.asarray(translation, np.float32).reshape(3)
    if object_translation_world is not None:
        if object_rotation_world is None:
            raise ValueError("object_rotation_world is required with object_translation_world")
        ow = np.asarray(object_rotation_world, np.float32).reshape(3, 3)
        t = ow @ t + np.asarray(object_translation_world, np.float32).reshape(3)
        r = Rotation.from_matrix(ow) * r
    base_rotation = r * _PALM_FROM_BASE_ROTATION.inv()
    base_translation = t - base_rotation.apply(_PALM_FROM_BASE_TRANSLATION)
    return {
        "robot_trans": base_translation.astype(np.float32),
        "robot_global_orient": base_rotation.as_rotvec().astype(np.float32),
        "robot_joints": np.asarray(joints, np.float32).reshape(16),
        "robot_joint_names": None,
    }


def build_policy_observation(vertices, faces, args, seed):
    """Fuse base and side visible clouds, expressed in the base-camera frame."""
    rng = np.random.default_rng(args.seed + seed)
    base = _camera_view(vertices, faces, args.camera_eye, args.camera_target,
                        args.observation, 20000, rng)
    side = _camera_view(vertices, faces, args.side_camera_eye, args.side_camera_target,
                        args.observation, 20000, rng)
    base_points, base_edge, base_rotation, base_eye = base
    side_points, side_edge, side_rotation, side_eye = side
    world_side = side_rotation @ side_points.T + side_eye[:, None]
    base_points_side = (world_side - base_eye[:, None]).T @ base_rotation
    points = np.concatenate((base_points, base_points_side), axis=0)
    edge = np.concatenate((base_edge, side_edge), axis=0)
    count = 40000
    indices = rng.choice(len(points), count, replace=len(points) < count)
    return points[indices].astype(np.float32), edge[indices], base_rotation, base_eye


def _camera_view(vertices, faces, eye, target, observation, count, rng):
    import trimesh

    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-8)
    world_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward), axis=1).astype(np.float32)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    sampled, face_ids = mesh.sample(max(count, 40000), return_index=True)
    normals = mesh.face_normals[face_ids]
    if observation == "partial":
        toward_camera = eye[None] - sampled
        visible = np.sum(normals * toward_camera, axis=1) > 0.0
        sampled, normals = sampled[visible], normals[visible]
    indices = rng.choice(len(sampled), count, replace=len(sampled) < count)
    sampled, normals = sampled[indices], normals[indices]
    points = (sampled - eye) @ rotation
    edge = np.zeros(count, dtype=np.int64)
    if observation == "partial":
        toward_camera = eye[None] - sampled
        edge[np.abs(np.sum(normals * toward_camera, axis=1)) <
             0.2 * np.linalg.norm(toward_camera, axis=1)] = 255
    return points.astype(np.float32), edge, rotation, eye
