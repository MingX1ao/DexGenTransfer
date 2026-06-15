from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import (
    JOINT_NAMES,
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
from grasp_generator.datasets.view_sampling import (
    invert_transform,
    make_wrist_aligned_view,
    sample_visible_surface_points,
    transform_points,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build DexGraspNet partial-view samples with synthetic gripper frames."
    )
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--visibility-probe-points", type=int, default=4096)
    parser.add_argument("--wrist-axis", choices=("x", "y", "z"), default="x")
    parser.add_argument("--gripper-origin-offset-m", type=float, default=0.08)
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
                probe_points = sample_surface_points(
                    vertices,
                    faces,
                    scale=target.scale,
                    num_points=args.visibility_probe_points,
                    seed=stable_seed(args.seed, object_code, grasp_index, "probe"),
                )
                view = make_wrist_aligned_view(
                    wrist_translation=target.wrist_translation,
                    wrist_rotation_matrix=target.wrist_rotation_matrix,
                    object_points=probe_points,
                    wrist_axis=args.wrist_axis,
                    gripper_origin_offset_m=args.gripper_origin_offset_m,
                )
                partial_points_object = sample_visible_surface_points(
                    vertices,
                    faces,
                    scale=target.scale,
                    view_origin_object=view.object_T_gripper[:3, 3],
                    num_points=args.num_points,
                    seed=stable_seed(args.seed, object_code, grasp_index, "partial"),
                )
                partial_points_gripper = transform_points(
                    invert_transform(view.object_T_gripper),
                    partial_points_object,
                )
                relative_path = Path("samples") / object_code / f"grasp_{grasp_index:06d}.npz"
                sample_path = output_root / relative_path
                np.savez_compressed(
                    sample_path,
                    partial_points_object=partial_points_object,
                    partial_points_gripper=partial_points_gripper,
                    object_T_gripper=view.object_T_gripper,
                    gripper_T_wrist=view.gripper_T_wrist,
                    object_T_wrist=view.object_T_wrist,
                    approach_direction_object=view.approach_direction_object,
                    object_center=view.object_center,
                    wrist_translation=target.wrist_translation,
                    wrist_rotation_matrix=target.wrist_rotation_matrix,
                    wrist_rot6d=target.wrist_rot6d,
                    hand_type=np.asarray("shadow_hand"),
                    hand_joint_positions=target.hand_joint_positions,
                    hand_pose=target.hand_pose,
                    scale=np.asarray(target.scale, dtype=np.float32),
                    grasp_index=np.asarray(grasp_index, dtype=np.int64),
                )
                object_ply_path = None
                gripper_ply_path = None
                object_ply_relative_path = None
                gripper_ply_relative_path = None
                if args.export_ply:
                    object_ply_relative_path = (
                        Path("ply") / object_code / f"grasp_{grasp_index:06d}_partial_object.ply"
                    )
                    gripper_ply_relative_path = (
                        Path("ply") / object_code / f"grasp_{grasp_index:06d}_partial_gripper.ply"
                    )
                    object_ply_path = output_root / object_ply_relative_path
                    gripper_ply_path = output_root / gripper_ply_relative_path
                    write_point_cloud_ply(object_ply_path, partial_points_object, rgb=(80, 170, 255))
                    write_point_cloud_ply(gripper_ply_path, partial_points_gripper, rgb=(255, 170, 80))
                manifest.write(
                    json.dumps(
                        {
                            "sample_path": relative_path.as_posix(),
                            "object_code": object_code,
                            "grasp_index": grasp_index,
                            "scale": target.scale,
                            "hand_type": "shadow_hand",
                            "mesh_path": mesh_path.relative_to(roots.repo_root).as_posix(),
                            "partial_object_ply_path": (
                                object_ply_relative_path.as_posix()
                                if object_ply_path is not None
                                else None
                            ),
                            "partial_gripper_ply_path": (
                                gripper_ply_relative_path.as_posix()
                                if gripper_ply_path is not None
                                else None
                            ),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                num_samples += 1
            objects_written += 1

    metadata = {
        "dataset_format": "grasp_generator_dexgraspnet_partial_v1",
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "num_objects": objects_written,
        "num_samples": num_samples,
        "num_points": int(args.num_points),
        "visibility_probe_points": int(args.visibility_probe_points),
        "wrist_axis": args.wrist_axis,
        "gripper_origin_offset_m": float(args.gripper_origin_offset_m),
        "export_ply": bool(args.export_ply),
        "hand_type": "shadow_hand",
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
    if args.visibility_probe_points <= 0:
        raise ValueError("--visibility-probe-points must be positive")
    if args.gripper_origin_offset_m < 0.0:
        raise ValueError("--gripper-origin-offset-m must be non-negative")
    if args.max_objects is not None and args.max_objects <= 0:
        raise ValueError("--max-objects must be positive")
    if args.max_grasps_per_object is not None and args.max_grasps_per_object <= 0:
        raise ValueError("--max-grasps-per-object must be positive")


if __name__ == "__main__":
    main()
