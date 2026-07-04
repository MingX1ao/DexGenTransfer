from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from anygrasp_sapien.perception.rgbd import RgbdFrame


def save_rgb_image(frame: RgbdFrame, output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb_u8 = np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgb_u8).save(out)


def save_rgbd_debug(
    frame: RgbdFrame,
    output_dir: str | Path,
    summary: dict,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rgb_u8 = np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgb_u8).save(out / "rgb.png")

    np.save(out / "depth.npy", frame.depth_m)
    Image.fromarray(depth_vis(frame.depth_m)).save(out / "depth_vis.png")

    camera_params = {
        "intrinsic_cv": frame.intrinsic_cv.tolist(),
        "extrinsic_cv": frame.extrinsic_cv.tolist(),
        "cam2world_gl": frame.cam2world_gl.tolist(),
    }
    write_json(out / "camera_params.json", camera_params)
    write_json(out / "summary.json", summary)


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


def save_pointcloud_debug(
    output_dir: str | Path,
    points_cam: np.ndarray,
    colors: np.ndarray,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "points_cam.npy", points_cam)
    np.save(out / "colors.npy", colors)


def save_grasp_debug(
    output_dir: str | Path,
    grasps,
    max_grasps: int,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    count = min(len(grasps), max_grasps)
    matrices = np.zeros((count, 4, 4), dtype=np.float32)
    scores = np.zeros((count,), dtype=np.float32)
    widths = np.zeros((count,), dtype=np.float32)
    for index in range(count):
        grasp = grasps[index]
        matrices[index] = np.eye(4, dtype=np.float32)
        matrices[index, :3, :3] = grasp.rotation_matrix.astype(np.float32)
        matrices[index, :3, 3] = grasp.translation.astype(np.float32)
        scores[index] = float(grasp.score)
        widths[index] = float(grasp.width)

    np.save(out / "grasps_cam.npy", matrices)
    np.save(out / "grasp_scores.npy", scores)
    np.save(out / "grasp_widths.npy", widths)
    return {
        "saved_grasp_count": int(count),
        "top_grasp_score": None if count == 0 else float(scores[0]),
        "top_grasp_width": None if count == 0 else float(widths[0]),
        "top_grasp_translation_cam": None if count == 0 else matrices[0, :3, 3].tolist(),
    }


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
