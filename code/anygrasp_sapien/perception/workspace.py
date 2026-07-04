from __future__ import annotations

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame


def world_point_to_camera_cv(frame: RgbdFrame, point_world: np.ndarray) -> np.ndarray:
    if point_world.shape != (3,):
        raise ValueError(f"Expected point_world shape (3,), got {point_world.shape}")
    return frame.extrinsic_cv[:, :3] @ point_world + frame.extrinsic_cv[:, 3]


def workspace_around_camera_point(
    center_cam: np.ndarray,
    radius_xy_m: float,
    radius_z_m: float,
) -> list[float]:
    if center_cam.shape != (3,):
        raise ValueError(f"Expected center_cam shape (3,), got {center_cam.shape}")
    return [
        float(center_cam[0] - radius_xy_m),
        float(center_cam[0] + radius_xy_m),
        float(center_cam[1] - radius_xy_m),
        float(center_cam[1] + radius_xy_m),
        float(max(0.0, center_cam[2] - radius_z_m)),
        float(center_cam[2] + radius_z_m),
    ]
