from __future__ import annotations

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame


def camera_cv_point_to_world(frame: RgbdFrame, point_cam: np.ndarray) -> np.ndarray:
    if point_cam.shape != (3,):
        raise ValueError(f"Expected point_cam shape (3,), got {point_cam.shape}")
    r = frame.extrinsic_cv[:, :3]
    t = frame.extrinsic_cv[:, 3]
    return r.T @ (point_cam - t)


def camera_cv_rotation_to_world(frame: RgbdFrame, rotation_cam: np.ndarray) -> np.ndarray:
    if rotation_cam.shape != (3, 3):
        raise ValueError(f"Expected rotation_cam shape (3, 3), got {rotation_cam.shape}")
    return frame.extrinsic_cv[:, :3].T @ rotation_cam


def transform_between_camera_cv_frames(source_frame: RgbdFrame, target_frame: RgbdFrame) -> np.ndarray:
    source_to_world = np.eye(4, dtype=np.float32)
    source_to_world[:3, :3] = source_frame.extrinsic_cv[:, :3].T
    source_to_world[:3, 3] = -source_frame.extrinsic_cv[:, :3].T @ source_frame.extrinsic_cv[:, 3]

    world_to_target = np.eye(4, dtype=np.float32)
    world_to_target[:3, :4] = target_frame.extrinsic_cv
    return world_to_target @ source_to_world


def anygrasp_rotation_to_panda_tcp_world(rotation_world: np.ndarray) -> np.ndarray:
    if rotation_world.shape != (3, 3):
        raise ValueError(f"Expected rotation_world shape (3, 3), got {rotation_world.shape}")
    approach = _normalize(rotation_world[:, 0])
    binormal = _normalize(rotation_world[:, 1])

    tcp_z = approach
    tcp_y = binormal - np.dot(binormal, tcp_z) * tcp_z
    tcp_y = _normalize(tcp_y)
    tcp_x = _normalize(np.cross(tcp_y, tcp_z))
    tcp_y = _normalize(np.cross(tcp_z, tcp_x))
    rotation = np.stack([tcp_x, tcp_y, tcp_z], axis=1)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    return rotation.astype(np.float32)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"Cannot normalize near-zero vector {vector}")
    return vector / norm
