from __future__ import annotations

import argparse
import json
import shutil
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap

from grasp_generator.datasets.packed_mano_dataset import FLOAT_KEYS, INT_KEYS
from grasp_generator.scripts.debug.audit_packed_mano_contact import audit_contact_dataset
from grasp_generator.scripts.mano_data_generation.build_packed_mano_contact import (
    build_contact_dataset,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a tiny cross-object MANO contact packed dataset and export "
            "contact heatmap PLYs for visual smoke testing."
        )
    )
    parser.add_argument(
        "--packed-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed_v3"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/grasp_generator/contact_pack_smoke"),
    )
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--sigma-m", type=float, default=0.01)
    parser.add_argument("--d-max-m", type=float, default=0.03)
    parser.add_argument("--binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--val-object-ratio", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--export-samples", type=int, default=4)
    parser.add_argument("--export-split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    run_smoke_test(build_arg_parser().parse_args())


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    source_subset_root = output_dir / "source_packed_subset"
    contact_root = output_dir / "contact_packed"
    audit_dir = output_dir / "ply_audit"
    selected_indices = _build_source_subset(
        packed_root=args.packed_root.resolve(),
        output_root=source_subset_root,
        sample_count=int(args.sample_count),
    )
    contact_metadata = build_contact_dataset(
        Namespace(
            packed_root=source_subset_root,
            output_root=contact_root,
            mano_asset_root=args.mano_asset_root,
            mano_side=args.mano_side,
            surface_sample_count=args.surface_sample_count,
            sigma_m=args.sigma_m,
            d_max_m=args.d_max_m,
            binary_threshold_m=args.binary_threshold_m,
            val_object_ratio=args.val_object_ratio,
            split_seed=args.split_seed,
            chunk_size=args.chunk_size,
            copy_mode="hardlink",
            max_samples=None,
            overwrite=True,
            no_progress=args.no_progress,
        )
    )
    audit_summary = audit_contact_dataset(
        Namespace(
            packed_root=contact_root,
            output_dir=audit_dir,
            start_index=0,
            max_samples=args.sample_count,
            export_samples=min(int(args.export_samples), int(args.sample_count)),
            split=args.export_split,
            mano_asset_root=args.mano_asset_root,
            mano_side=args.mano_side,
            overwrite=True,
            no_progress=args.no_progress,
        )
    )
    summary = {
        "packed_root": args.packed_root.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "source_packed_subset_root": source_subset_root.as_posix(),
        "selected_source_indices": selected_indices,
        "contact_packed_root": contact_root.as_posix(),
        "ply_audit_dir": audit_dir.as_posix(),
        "contact_metadata": contact_metadata,
        "audit_overall": audit_summary["overall"],
        "contact_heatmap_ply_pattern": (audit_dir / "sample_*/contact_target_gripper.ply").as_posix(),
    }
    _write_json(output_dir / "smoke_summary.json", summary)
    print(json.dumps(summary["audit_overall"], indent=2, sort_keys=True))
    print(f"Wrote contact heatmap PLYs under: {audit_dir}")
    return summary


def _build_source_subset(
    *,
    packed_root: Path,
    output_root: Path,
    sample_count: int,
) -> list[int]:
    metadata = _read_json(packed_root / "dataset.json")
    rows = _read_jsonl(packed_root / "metadata.jsonl")
    selected_indices = _select_cross_object_indices(rows, sample_count=sample_count)
    output_arrays = output_root / "arrays"
    output_arrays.mkdir(parents=True)
    source_arrays = packed_root / "arrays"
    for key in FLOAT_KEYS:
        source = np.load(source_arrays / f"{key}.npy", mmap_mode="r")
        output = open_memmap(
            output_arrays / f"{key}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(selected_indices), *source.shape[1:]),
        )
        for output_index, source_index in enumerate(selected_indices):
            output[output_index] = np.asarray(source[source_index], dtype=np.float32)
        output.flush()
    for key in INT_KEYS:
        source = np.load(source_arrays / f"{key}.npy", mmap_mode="r")
        output = open_memmap(
            output_arrays / f"{key}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(len(selected_indices), *source.shape[1:]),
        )
        for output_index, source_index in enumerate(selected_indices):
            output[output_index] = np.asarray(source[source_index], dtype=np.int64)
        output.flush()
    subset_rows = [rows[index] for index in selected_indices]
    _write_json(
        output_root / "dataset.json",
        {
            **metadata,
            "num_samples": len(selected_indices),
            "source_packed_root": packed_root.as_posix(),
            "source_indices": selected_indices,
        },
    )
    with (output_root / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for row in subset_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return selected_indices


def _select_cross_object_indices(rows: list[dict[str, Any]], *, sample_count: int) -> list[int]:
    selected: list[int] = []
    seen_objects: set[str] = set()
    for index, row in enumerate(rows):
        object_code = str(row["object_code"])
        if object_code in seen_objects:
            continue
        seen_objects.add(object_code)
        selected.append(index)
        if len(selected) >= sample_count:
            break
    if len(selected) < 2:
        raise ValueError("smoke test requires at least two object_code values")
    return selected


def _validate_args(args: argparse.Namespace) -> None:
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if args.sample_count <= 0:
        raise ValueError("--sample-count must be positive")
    if args.export_samples < 0:
        raise ValueError("--export-samples must be non-negative")
    if args.surface_sample_count <= 0:
        raise ValueError("--surface-sample-count must be positive")
    if args.sigma_m <= 0.0:
        raise ValueError("--sigma-m must be positive")
    if args.d_max_m <= 0.0:
        raise ValueError("--d-max-m must be positive")
    if args.binary_threshold_m <= 0.0:
        raise ValueError("--binary-threshold-m must be positive")
    if not 0.0 < args.val_object_ratio < 1.0:
        raise ValueError("--val-object-ratio must be in (0, 1)")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
