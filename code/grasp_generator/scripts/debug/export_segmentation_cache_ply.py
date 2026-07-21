from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset, RoboDexWorldRolloutDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import is_robodex_world_rollout_dataset
from grasp_generator.datasets.ply import write_colored_point_cloud_ply
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)


SCENE_COLOR = (150, 150, 150)
CACHE_COLOR = (255, 120, 30)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export cached segmentation points and aligned contact labels as PLYs."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--segmentation-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--distance-max-m",
        type=float,
        default=0.05,
        help="Contact distance mapped to the cold end of the distance heatmap.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_cache_plys(build_arg_parser().parse_args())


def export_cache_plys(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    split = None if args.split == "all" else str(args.split)
    world_dataset = is_robodex_world_rollout_dataset(args.packed_root)
    dataset_class = RoboDexWorldRolloutDataset if world_dataset else PackedDexGraspNetManoDataset
    world_kwargs = {"view": "fused"} if world_dataset else {}
    cached_dataset = dataset_class(
        args.packed_root,
        **world_kwargs,
        include_metadata=True,
        include_contact_fields=True,
        segmentation_cache_root=args.segmentation_cache_root,
        split=split,
    )
    scene_dataset = dataset_class(args.packed_root, split=split, **world_kwargs)
    if not np.array_equal(cached_dataset.row_indices, scene_dataset.row_indices):
        raise RuntimeError("cached and scene dataset row indices do not match")

    selected = select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(cached_dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )
    records = []
    iterator = tqdm(
        selected,
        desc="cache PLY exports",
        unit="sample",
        disable=bool(args.no_progress),
    )
    for index in iterator:
        cached_sample = cached_dataset[index]
        records.append(
            _export_sample(
                cached_sample=cached_sample,
                scene_sample=scene_dataset[index],
                normalizer=cached_dataset.normalizer,
                output_dir=output_dir / _sample_dir_name(index, cached_sample),
                distance_max_m=float(args.distance_max_m),
            )
        )

    manifest = {
        "packed_root": args.packed_root.resolve().as_posix(),
        "segmentation_cache_root": args.segmentation_cache_root.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": str(args.split),
        "num_objects": int(args.num_objects),
        "grasps_per_object": int(args.grasps_per_object),
        "seed": int(args.seed),
        "distance_max_m": float(args.distance_max_m),
        "records": records,
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(f"Wrote {len(records)} cached-data PLY exports: {output_dir}")
    return manifest


def _export_sample(
    *,
    cached_sample: dict[str, Any],
    scene_sample: dict[str, Any],
    normalizer: Any,
    output_dir: Path,
    distance_max_m: float,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    is_world = "partial_points_world" in cached_sample
    cached_points = _numpy(cached_sample["partial_points"])
    scene_points = _numpy(scene_sample["partial_points"])
    if not is_world:
        cached_points = normalizer.denormalize_points(cached_points)
        scene_points = normalizer.denormalize_points(scene_points)
    contact_target = _numpy(cached_sample["contact_target"])
    contact_binary = _numpy(cached_sample.get("contact_binary", contact_target > 0.5))
    contact_distance = cached_sample.get("contact_distance_m")

    paths = {
        "scene": output_dir / f"scene_partial_points_{'world' if is_world else 'camera'}.ply",
        "cached": output_dir / f"cached_partial_points_{'world' if is_world else 'camera'}.ply",
        "comparison": output_dir / f"scene_and_cached_points_{'world' if is_world else 'camera'}.ply",
        "contact_target": output_dir / f"cached_contact_target_{'world' if is_world else 'camera'}.ply",
        "contact_binary": output_dir / f"cached_contact_binary_{'world' if is_world else 'camera'}.ply",
    }
    write_colored_point_cloud_ply(
        paths["scene"], scene_points, _solid_colors(len(scene_points), SCENE_COLOR)
    )
    write_colored_point_cloud_ply(
        paths["cached"], cached_points, _solid_colors(len(cached_points), CACHE_COLOR)
    )
    write_colored_point_cloud_ply(
        paths["comparison"],
        np.concatenate([scene_points, cached_points], axis=0),
        np.concatenate(
            [
                _solid_colors(len(scene_points), SCENE_COLOR),
                _solid_colors(len(cached_points), CACHE_COLOR),
            ],
            axis=0,
        ),
    )
    write_colored_point_cloud_ply(
        paths["contact_target"], cached_points, _heatmap_colors(contact_target)
    )
    write_colored_point_cloud_ply(
        paths["contact_binary"], cached_points, _binary_colors(contact_binary)
    )

    distance_stats = None
    if isinstance(contact_distance, torch.Tensor):
        distance = _numpy(contact_distance)
        proximity = 1.0 - np.clip(distance / distance_max_m, 0.0, 1.0)
        paths["contact_distance"] = output_dir / f"cached_contact_distance_{'world' if is_world else 'camera'}.ply"
        write_colored_point_cloud_ply(
            paths["contact_distance"], cached_points, _heatmap_colors(proximity)
        )
        distance_stats = _stats(distance)

    record = {
        "dataset_index": int(cached_sample["dataset_index"]),
        "cached_point_count": int(len(cached_points)),
        "scene_point_count": int(len(scene_points)),
        "contact_target_stats": _stats(contact_target),
        "contact_positive_count": int(np.count_nonzero(contact_binary > 0.5)),
        "contact_distance_m_stats": distance_stats,
        "pointcloud_view": "fused" if is_world else "legacy",
        "files": {name: path.name for name, path in paths.items()},
    }
    _write_json(output_dir / "sample.json", record)
    return record


def _numpy(value: torch.Tensor | np.ndarray | Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _sample_dir_name(index: int, sample: dict[str, Any]) -> str:
    object_code = str(sample.get("object_code", "object")).replace("/", "_")
    grasp_index = int(sample.get("grasp_index", -1))
    return f"sample_{index:06d}_{object_code}_grasp_{grasp_index:04d}"


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), 0.0, 1.0)
    colors = np.empty((len(values), 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _binary_colors(values: np.ndarray) -> np.ndarray:
    mask = np.asarray(values).reshape(-1) > 0.5
    colors = _solid_colors(len(mask), (70, 90, 255))
    colors[mask] = np.asarray((255, 60, 40), dtype=np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32)
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _validate_args(args: argparse.Namespace) -> None:
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if not args.segmentation_cache_root.is_dir():
        raise FileNotFoundError(
            f"--segmentation-cache-root does not exist: {args.segmentation_cache_root}"
        )
    if int(args.num_objects) <= 0:
        raise ValueError("--num-objects must be positive")
    if int(args.grasps_per_object) <= 0:
        raise ValueError("--grasps-per-object must be positive")
    if float(args.distance_max_m) <= 0.0:
        raise ValueError("--distance-max-m must be positive")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
