from __future__ import annotations

import numpy as np

from anygrasp_sapien.perception.rgbd import RgbdFrame


def build_anygrasp_pointcloud(
    frame: RgbdFrame,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = frame.depth_m.shape
    fx = float(frame.intrinsic_cv[0, 0])
    fy = float(frame.intrinsic_cv[1, 1])
    cx = float(frame.intrinsic_cv[0, 2])
    cy = float(frame.intrinsic_cv[1, 2])

    xmap, ymap = np.meshgrid(np.arange(width), np.arange(height))
    z = frame.depth_m
    x = (xmap.astype(np.float32) - cx) / fx * z
    y = (ymap.astype(np.float32) - cy) / fy * z
    points = np.stack([x, y, z], axis=-1)

    valid = np.isfinite(z) & (z > min_depth_m) & (z < max_depth_m)
    return points[valid].astype(np.float32), frame.rgb[valid].astype(np.float32)
