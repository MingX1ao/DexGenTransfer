"""RGB-D, metadata, and video export."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from sapien_env.perception import RgbdFrame


def save_rgbd_images(
    frame: RgbdFrame,
    output_dir: str | Path,
    summary: dict,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rgb_u8 = np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgb_u8).save(out / "rgb.png")
    Image.fromarray(depth_vis(frame.depth_m)).save(out / "depth_vis.png")

    camera_params = {
        "intrinsic_cv": frame.intrinsic_cv.tolist(),
        "extrinsic_cv": frame.extrinsic_cv.tolist(),
        "cam2world_gl": frame.cam2world_gl.tolist(),
    }
    write_json(out / "camera_params.json", camera_params)
    write_json(out / "summary.json", summary)


def depth_vis(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(valid):
        return np.zeros(depth_m.shape, dtype=np.uint8)
    lo = float(depth_m[valid].min())
    hi = float(depth_m[valid].max())
    scaled = (depth_m - lo) / max(hi - lo, 1e-6)
    scaled[~valid] = 0.0
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_mp4(frames_rgb: np.ndarray, path: str | Path, fps: int = 10) -> None:
    import imageio.v3 as iio

    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T, H, W, 3), got {frames_rgb.shape}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_u8 = np.clip(frames_rgb, 0, 255).astype(np.uint8)
    iio.imwrite(out, frames_u8, fps=fps, codec="libx264", quality=8)
