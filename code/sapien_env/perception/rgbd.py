from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RgbdFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsic_cv: np.ndarray
    extrinsic_cv: np.ndarray
    cam2world_gl: np.ndarray


def to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def remove_single_batch(value: np.ndarray, name: str) -> np.ndarray:
    if value.shape[0] != 1:
        raise ValueError(f"{name} must have batch size 1, got shape {value.shape}")
    return value[0]


def extract_base_camera_rgbd(obs: dict, camera_name: str = "base_camera") -> RgbdFrame:
    sensor_data = obs["sensor_data"][camera_name]
    sensor_param = obs["sensor_param"][camera_name]

    rgb = remove_single_batch(to_numpy(sensor_data["rgb"]), "rgb")
    depth = remove_single_batch(to_numpy(sensor_data["depth"]), "depth")
    intrinsic_cv = remove_single_batch(to_numpy(sensor_param["intrinsic_cv"]), "intrinsic_cv")
    extrinsic_cv = remove_single_batch(to_numpy(sensor_param["extrinsic_cv"]), "extrinsic_cv")
    cam2world_gl = remove_single_batch(to_numpy(sensor_param["cam2world_gl"]), "cam2world_gl")

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected rgb uint8 HxWx3, got {rgb.shape} {rgb.dtype}")
    if depth.ndim != 3 or depth.shape[2] != 1 or not np.issubdtype(depth.dtype, np.integer):
        raise ValueError(f"Expected integer depth HxWx1 in millimeters, got {depth.shape} {depth.dtype}")
    if intrinsic_cv.shape != (3, 3):
        raise ValueError(f"Expected intrinsic_cv shape (3, 3), got {intrinsic_cv.shape}")
    if extrinsic_cv.shape != (3, 4):
        raise ValueError(f"Expected extrinsic_cv shape (3, 4), got {extrinsic_cv.shape}")
    if cam2world_gl.shape != (4, 4):
        raise ValueError(f"Expected cam2world_gl shape (4, 4), got {cam2world_gl.shape}")

    return RgbdFrame(
        rgb=rgb.astype(np.float32) / 255.0,
        depth_m=depth[..., 0].astype(np.float32) / 1000.0,
        intrinsic_cv=intrinsic_cv.astype(np.float32),
        extrinsic_cv=extrinsic_cv.astype(np.float32),
        cam2world_gl=cam2world_gl.astype(np.float32),
    )


def copy_rgbd_frame(frame: RgbdFrame) -> RgbdFrame:
    return RgbdFrame(
        rgb=np.array(frame.rgb, copy=True),
        depth_m=np.array(frame.depth_m, copy=True),
        intrinsic_cv=np.array(frame.intrinsic_cv, copy=True),
        extrinsic_cv=np.array(frame.extrinsic_cv, copy=True),
        cam2world_gl=np.array(frame.cam2world_gl, copy=True),
    )
