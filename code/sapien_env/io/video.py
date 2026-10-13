from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np


def save_mp4(frames_rgb: np.ndarray, path: str | Path, fps: int = 10) -> None:
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T, H, W, 3), got {frames_rgb.shape}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_u8 = np.clip(frames_rgb, 0, 255).astype(np.uint8)
    iio.imwrite(out, frames_u8, fps=fps, codec="libx264", quality=8)
