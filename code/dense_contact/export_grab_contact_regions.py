from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from utils.datasets import GrabContactMapDataset
from utils.region_extraction import ContactRegion, extract_high_contact_regions


REGION_COLORS = np.asarray(
    [
        [230, 57, 70, 255],
        [29, 185, 84, 255],
        [0, 122, 255, 255],
        [255, 183, 3, 255],
        [131, 56, 236, 255],
        [255, 111, 0, 255],
        [0, 180, 216, 255],
        [255, 0, 110, 255],
    ],
    dtype=np.uint8,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export high-contact GRAB regions as PLY files.")
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
        help="Path to canonical GRAB contact-map exports.",
    )
    parser.add_argument("--sample-index", type=int, default=0, help="GRAB sample index to export.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dense_contact/region_exports"),
        help="Directory for PLY and metadata outputs.",
    )
    parser.add_argument("--topk-ratio", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-region-vertices", type=int, default=8)
    parser.add_argument(
        "--max-regions",
        type=int,
        default=None,
        help="Optional cap after sorting regions by heatmap mass.",
    )
    return parser


def main() -> None:
    summary = run(build_arg_parser().parse_args())
    print(json.dumps(summary, indent=2))


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = GrabContactMapDataset(args.grab_root)
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise ValueError(f"sample_index out of range for dataset length {len(dataset)}")
    if args.max_regions is not None and args.max_regions <= 0:
        raise ValueError("max_regions must be positive when provided")

    sample = dataset[args.sample_index]
    result = extract_high_contact_regions(
        sample.obj_points,
        sample.obj_faces,
        sample.target_heatmap,
        topk_ratio=args.topk_ratio,
        threshold=args.threshold,
        min_region_vertices=args.min_region_vertices,
    )
    regions = list(result.regions)
    if args.max_regions is not None:
        regions = regions[: args.max_regions]

    export_dir = args.output_dir / f"{args.sample_index:06d}_{sample.object_id}_{sample.sample_id}"
    export_dir.mkdir(parents=True, exist_ok=True)

    combined_path = export_dir / "regions_combined.ply"
    heatmap_path = export_dir / "heatmap_reference.ply"
    metadata_path = export_dir / "metadata.json"
    _write_combined_region_cloud(combined_path, sample.obj_points, regions)
    _write_heatmap_reference_cloud(heatmap_path, sample.obj_points, sample.target_heatmap)
    region_files = []
    for region_index, region in enumerate(regions):
        region_path = export_dir / f"region_{region_index:02d}.ply"
        _write_single_region_cloud(region_path, sample.obj_points, region, region_index)
        region_files.append(region_path.name)

    metadata = {
        "sample_index": args.sample_index,
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "grab_root": str(args.grab_root),
        "topk_ratio": args.topk_ratio,
        "threshold": args.threshold,
        "min_region_vertices": args.min_region_vertices,
        "selected_vertex_count": result.selected_vertex_count,
        "region_count": len(regions),
        "total_region_count_before_limit": result.region_count,
        "dropped_region_count": result.dropped_region_count,
        "dropped_vertex_count": result.dropped_vertex_count,
        "exports": {
            "regions_combined": combined_path.name,
            "heatmap_reference": heatmap_path.name,
            "region_files": region_files,
        },
        "visualization_notes": {
            "regions_combined": "Gray points are object vertices; colored points are exported high-contact regions.",
            "heatmap_reference": "Object vertices colored by raw GRAB contact_frequency.",
            "region_files": "Each file contains one high-contact connected component.",
        },
        "regions": [_region_metadata(region_index, region) for region_index, region in enumerate(regions)],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"export_dir": str(export_dir), **metadata}


def _write_combined_region_cloud(
    path: Path,
    object_points: np.ndarray,
    regions: list[ContactRegion],
) -> None:
    object_colors = np.tile(np.array([[155, 155, 155, 255]], dtype=np.uint8), (object_points.shape[0], 1))
    vertices = [object_points.astype(np.float32, copy=False)]
    colors = [object_colors]
    for region_index, region in enumerate(regions):
        vertices.append(object_points[region.vertex_indices].astype(np.float32, copy=False))
        colors.append(
            np.tile(_region_color(region_index), (region.vertex_count, 1))
        )
    _write_point_cloud(path, np.concatenate(vertices, axis=0), np.concatenate(colors, axis=0))


def _write_single_region_cloud(
    path: Path,
    object_points: np.ndarray,
    region: ContactRegion,
    region_index: int,
) -> None:
    colors = np.tile(_region_color(region_index), (region.vertex_count, 1))
    _write_point_cloud(path, object_points[region.vertex_indices].astype(np.float32, copy=False), colors)


def _write_heatmap_reference_cloud(
    path: Path,
    object_points: np.ndarray,
    contact_frequency: np.ndarray,
) -> None:
    _write_point_cloud(
        path,
        object_points.astype(np.float32, copy=False),
        _heatmap_to_rgba(contact_frequency),
    )


def _write_point_cloud(path: Path, vertices: np.ndarray, colors: np.ndarray) -> None:
    cloud = trimesh.points.PointCloud(vertices=vertices, colors=colors)
    cloud.export(path)


def _heatmap_to_rgba(heatmap: np.ndarray) -> np.ndarray:
    clipped = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    red = np.round(255.0 * clipped).astype(np.uint8)
    green = np.round(180.0 * clipped).astype(np.uint8)
    blue = np.round(255.0 * (1.0 - clipped)).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    return np.stack([red, green, blue, alpha], axis=1)


def _region_color(region_index: int) -> np.ndarray:
    return REGION_COLORS[region_index % REGION_COLORS.shape[0]]


def _region_metadata(region_index: int, region: ContactRegion) -> dict[str, Any]:
    return {
        "region_index": region_index,
        "vertex_count": region.vertex_count,
        "heatmap_mass": region.heatmap_mass,
        "heatmap_mean": region.heatmap_mean,
        "heatmap_peak": region.heatmap_peak,
        "centroid": region.centroid.tolist(),
        "radius": region.radius,
        "color_rgba": _region_color(region_index).tolist(),
    }


if __name__ == "__main__":
    main()
