from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

from tqdm import tqdm

from utils.datasets import GrabContactMapDataset
from utils.region_extraction import extract_high_contact_regions


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect high-contact GRAB regions.")
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/contactmap/GRAB/data_extract"),
        help="Path to canonical GRAB contact-map exports.",
    )
    parser.add_argument("--topk-ratio", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-region-vertices", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main() -> None:
    summary = run(build_arg_parser().parse_args())
    print(json.dumps(summary, indent=2))


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = GrabContactMapDataset(args.grab_root)
    if args.start_index < 0 or args.start_index >= len(dataset):
        raise ValueError(f"start_index out of range for dataset length {len(dataset)}")
    stop_index = len(dataset)
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("max_samples must be positive when provided")
        stop_index = min(stop_index, args.start_index + args.max_samples)

    per_sample: list[dict[str, Any]] = []
    vertex_counts: list[int] = []
    heatmap_masses: list[float] = []
    dropped_region_count = 0
    dropped_vertex_count = 0
    object_counts: Counter[str] = Counter()
    skipped_empty_samples = 0

    for sample_index in tqdm(range(args.start_index, stop_index), desc="extract regions"):
        sample = dataset[sample_index]
        result = extract_high_contact_regions(
            sample.obj_points,
            sample.obj_faces,
            sample.target_heatmap,
            topk_ratio=args.topk_ratio,
            threshold=args.threshold,
            min_region_vertices=args.min_region_vertices,
        )
        dropped_region_count += result.dropped_region_count
        dropped_vertex_count += result.dropped_vertex_count
        if result.region_count == 0:
            skipped_empty_samples += 1
        else:
            object_counts[sample.object_id] += result.region_count
        for region in result.regions:
            vertex_counts.append(region.vertex_count)
            heatmap_masses.append(region.heatmap_mass)
        per_sample.append(
            {
                "sample_index": sample_index,
                "object_id": sample.object_id,
                "sample_id": sample.sample_id,
                "selected_vertex_count": result.selected_vertex_count,
                "region_count": result.region_count,
                "dropped_region_count": result.dropped_region_count,
                "dropped_vertex_count": result.dropped_vertex_count,
                "regions": [
                    {
                        "vertex_count": region.vertex_count,
                        "heatmap_mass": region.heatmap_mass,
                        "heatmap_mean": region.heatmap_mean,
                        "heatmap_peak": region.heatmap_peak,
                        "radius": region.radius,
                    }
                    for region in result.regions
                ],
            }
        )

    summary = {
        "grab_root": str(args.grab_root),
        "sample_count": len(per_sample),
        "skipped_empty_samples": skipped_empty_samples,
        "regions_extracted": len(vertex_counts),
        "dropped_region_count": dropped_region_count,
        "dropped_vertex_count": dropped_vertex_count,
        "vertices_per_region": _summarize_numbers(vertex_counts),
        "heatmap_mass_per_region": _summarize_numbers(heatmap_masses),
        "regions_per_object": dict(sorted(object_counts.items())),
        "per_sample": per_sample,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _summarize_numbers(values: list[int] | list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
    return {
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(mean(values)),
        "median": float(median(values)),
    }


if __name__ == "__main__":
    main()
