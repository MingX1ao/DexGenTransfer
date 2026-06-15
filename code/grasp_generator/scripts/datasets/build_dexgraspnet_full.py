from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import (
    JOINT_NAMES,
    ROTATION_NAMES,
    TRANSLATION_NAMES,
    DexGraspNetRoots,
    list_grasp_files,
    load_grasp_entries,
    load_obj_mesh,
    mesh_path_for_object,
    parse_grasp_entry,
    sample_surface_points,
    stable_seed,
    write_json,
)
from grasp_generator.datasets.ply import write_point_cloud_ply


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build full-surface DexGraspNet grasp samples.")
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--max-grasps-per-object", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export-ply", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_dataset(args)


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    roots = DexGraspNetRoots(repo_root=args.dexgraspnet_root.resolve())
    _validate_args(args, roots)
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    samples_root = output_root / "samples"
    samples_root.mkdir(parents=True)

    grasp_files = list_grasp_files(roots.grasp_root)
    if args.max_objects is not None:
        grasp_files = grasp_files[: args.max_objects]

    manifest_path = output_root / "manifest.jsonl"
    num_samples = 0
    objects_written = 0
    iterator = tqdm(grasp_files, desc="objects", unit="object", disable=args.no_progress)
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for grasp_path in iterator:
            object_code = grasp_path.stem
            mesh_path = mesh_path_for_object(roots.mesh_root, object_code)
            vertices, faces = load_obj_mesh(mesh_path)
            entries = load_grasp_entries(grasp_path)
            limit = len(entries)
            if args.max_grasps_per_object is not None:
                limit = min(limit, args.max_grasps_per_object)
            object_sample_dir = samples_root / object_code
            object_sample_dir.mkdir(parents=True)
            for grasp_index in range(limit):
                target = parse_grasp_entry(object_code, grasp_index, entries[grasp_index])
                points = sample_surface_points(
                    vertices,
                    faces,
                    scale=target.scale,
                    num_points=args.num_points,
                    seed=stable_seed(args.seed, object_code, grasp_index),
                )
                relative_path = Path("samples") / object_code / f"grasp_{grasp_index:06d}.npz"
                sample_path = output_root / relative_path
                np.savez_compressed(
                    sample_path,
                    object_points=points,
                    wrist_translation=target.wrist_translation,
                    wrist_rotation_matrix=target.wrist_rotation_matrix,
                    wrist_rot6d=target.wrist_rot6d,
                    hand_joint_positions=target.hand_joint_positions,
                    hand_pose=target.hand_pose,
                    scale=np.asarray(target.scale, dtype=np.float32),
                    grasp_index=np.asarray(grasp_index, dtype=np.int64),
                )
                ply_path = None
                if args.export_ply:
                    ply_relative_path = Path("ply") / object_code / f"grasp_{grasp_index:06d}_object_points.ply"
                    ply_path = output_root / ply_relative_path
                    write_point_cloud_ply(ply_path, points, rgb=(80, 170, 255))
                manifest.write(
                    json.dumps(
                        {
                            "sample_path": relative_path.as_posix(),
                            "object_code": object_code,
                            "grasp_index": grasp_index,
                            "scale": target.scale,
                            "mesh_path": mesh_path.relative_to(roots.repo_root).as_posix(),
                            "ply_path": ply_relative_path.as_posix() if ply_path is not None else None,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                num_samples += 1
            objects_written += 1

    metadata = {
        "dataset_format": "grasp_generator_dexgraspnet_v0",
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "num_objects": objects_written,
        "num_samples": num_samples,
        "num_points": int(args.num_points),
        "export_ply": bool(args.export_ply),
        "translation_names": list(TRANSLATION_NAMES),
        "rotation_names": list(ROTATION_NAMES),
        "joint_names": list(JOINT_NAMES),
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


def _validate_args(args: argparse.Namespace, roots: DexGraspNetRoots) -> None:
    if not roots.repo_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet root does not exist: {roots.repo_root}")
    if not roots.grasp_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet grasp root does not exist: {roots.grasp_root}")
    if not roots.mesh_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet mesh root does not exist: {roots.mesh_root}")
    if args.num_points <= 0:
        raise ValueError("--num-points must be positive")
    if args.max_objects is not None and args.max_objects <= 0:
        raise ValueError("--max-objects must be positive")
    if args.max_grasps_per_object is not None and args.max_grasps_per_object <= 0:
        raise ValueError("--max-grasps-per-object must be positive")


if __name__ == "__main__":
    main()
