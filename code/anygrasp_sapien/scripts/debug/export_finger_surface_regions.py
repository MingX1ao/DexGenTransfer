from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.rl.contact_surface_regions import (
    FingerSurfaceRegions,
    build_sharpa_finger_surface_regions,
)
from grasp_generator.datasets.ply import write_colored_point_cloud_ply
from grasp_generator.retargeting.robot_hand_model import RobotHandModel


INNER_COLOR = np.asarray((40, 210, 90), dtype=np.uint8)
OUTER_COLOR = np.asarray((225, 55, 70), dtype=np.uint8)
OUTER_CONTEXT_COLOR = np.asarray((75, 75, 75), dtype=np.uint8)
SEGMENT_COLORS = {
    "fingertip": np.asarray((255, 215, 45), dtype=np.uint8),
    "distal": np.asarray((245, 130, 35), dtype=np.uint8),
    "middle": np.asarray((30, 190, 210), dtype=np.uint8),
    "proximal": np.asarray((65, 115, 230), dtype=np.uint8),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Sharpa finger inner/outer surface annotations as PLY point clouds."
    )
    parser.add_argument("--hand-type", default="sharpa_wave_right")
    parser.add_argument(
        "--hand-assets-root",
        type=Path,
        default=Path("data/HandsAndObejects/hands"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/anygrasp_sapien/finger_surface_regions"),
    )
    parser.add_argument("--samples-per-geometry", type=int, default=2048)
    parser.add_argument("--reference-flexion", type=float, default=0.55)
    parser.add_argument("--inner-max-angle-deg", type=float, default=60.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter = get_hand_adapter(args.hand_type)
    model = RobotHandModel(adapter.create_spec(args.hand_assets_root))
    regions = build_sharpa_finger_surface_regions(
        model,
        samples_per_geometry=args.samples_per_geometry,
        reference_flexion=args.reference_flexion,
        inner_max_angle_deg=args.inner_max_angle_deg,
    )
    paths = export_region_clouds(args.output_dir, regions)
    print(json.dumps({name: path.as_posix() for name, path in paths.items()}, indent=2))


def export_region_clouds(
    output_dir: Path,
    regions: FingerSurfaceRegions,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    points = np.concatenate([patch.points for patch in regions.patches], axis=0)
    inner = np.concatenate([patch.inner_mask for patch in regions.patches], axis=0)

    inner_outer_colors = np.where(
        inner[:, None], INNER_COLOR[None, :], OUTER_COLOR[None, :]
    ).astype(np.uint8)
    segment_colors = np.concatenate(
        [
            np.repeat(
                SEGMENT_COLORS[patch.segment][None, :],
                patch.points.shape[0],
                axis=0,
            )
            for patch in regions.patches
        ],
        axis=0,
    )
    inner_segments_colors = np.where(
        inner[:, None], segment_colors, OUTER_CONTEXT_COLOR[None, :]
    ).astype(np.uint8)

    paths = {
        "inner_outer": output_dir / "finger_surface_inner_outer.ply",
        "inner_segments": output_dir / "finger_surface_inner_segments.ply",
        "inner_only": output_dir / "finger_surface_inner_only.ply",
        "outer_only": output_dir / "finger_surface_outer_only.ply",
        "directions": output_dir / "finger_surface_inner_directions.ply",
        "direction_overlay": (
            output_dir / "finger_surface_inner_direction_overlay.ply"
        ),
        "metadata": output_dir / "finger_surface_regions.json",
    }
    write_colored_point_cloud_ply(paths["inner_outer"], points, inner_outer_colors)
    write_colored_point_cloud_ply(
        paths["inner_segments"], points, inner_segments_colors
    )
    write_colored_point_cloud_ply(
        paths["inner_only"], points[inner], segment_colors[inner]
    )
    write_colored_point_cloud_ply(
        paths["outer_only"],
        points[~inner],
        np.repeat(OUTER_COLOR[None, :], int((~inner).sum()), axis=0),
    )
    direction_points, direction_colors = _direction_markers(regions)
    write_colored_point_cloud_ply(
        paths["directions"], direction_points, direction_colors
    )
    write_colored_point_cloud_ply(
        paths["direction_overlay"],
        np.concatenate((points, direction_points), axis=0),
        np.concatenate(
            (
                np.repeat(OUTER_CONTEXT_COLOR[None, :], len(points), axis=0),
                direction_colors,
            ),
            axis=0,
        ),
    )
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump(_metadata(regions), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return paths


def _direction_markers(
    regions: FingerSurfaceRegions,
) -> tuple[np.ndarray, np.ndarray]:
    points = []
    colors = []
    alphas = np.linspace(0.0, 0.012, 25, dtype=np.float32)
    for patch in regions.patches:
        center = patch.points.mean(axis=0)
        points.append(center[None, :] + alphas[:, None] * patch.inner_direction_world)
        colors.append(
            np.repeat(SEGMENT_COLORS[patch.segment][None, :], len(alphas), axis=0)
        )
    return np.concatenate(points, axis=0), np.concatenate(colors, axis=0)


def _metadata(regions: FingerSurfaceRegions) -> dict:
    return {
        "schema_version": 1,
        "frame": "reference_hand_root",
        "classification": {
            "method": "surface_normal_alignment_with_reference_grasp_cavity",
            "inner_max_angle_deg": regions.inner_max_angle_deg,
        },
        "colors": {
            "inner": INNER_COLOR.astype(int).tolist(),
            "outer": OUTER_COLOR.astype(int).tolist(),
            "outer_context": OUTER_CONTEXT_COLOR.astype(int).tolist(),
            "inner_segments": {
                name: color.astype(int).tolist()
                for name, color in SEGMENT_COLORS.items()
            },
        },
        "reference_pose": {
            "grasp_center": regions.grasp_center.astype(float).tolist(),
            "joints": {
                name: float(value)
                for name, value in zip(
                    regions.joint_names, regions.reference_joints
                )
            },
        },
        "patches": [
            {
                "finger": patch.finger,
                "segment": patch.segment,
                "link_name": patch.link_name,
                "sample_count": int(patch.points.shape[0]),
                "inner_count": int(patch.inner_mask.sum()),
                "outer_count": int((~patch.inner_mask).sum()),
                "inner_fraction": float(patch.inner_mask.mean()),
                "inner_direction_local": (
                    patch.inner_direction_local.astype(float).tolist()
                ),
                "inner_direction_world": (
                    patch.inner_direction_world.astype(float).tolist()
                ),
            }
            for patch in regions.patches
        ],
    }


if __name__ == "__main__":
    main()
