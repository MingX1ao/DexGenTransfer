from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
import shutil
from pathlib import Path
from typing import TextIO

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
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated GPU ids assigned round-robin to object jobs.",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Write uncompressed .npz files. Faster, but uses more disk.",
    )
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

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    jobs = [
        ObjectBuildJob(
            object_index=object_index,
            grasp_path=grasp_path,
            roots=roots,
            output_root=output_root,
            num_points=int(args.num_points),
            visibility_probe_points=int(args.visibility_probe_points),
            wrist_axis=args.wrist_axis,
            gripper_origin_offset_m=float(args.gripper_origin_offset_m),
            max_grasps_per_object=args.max_grasps_per_object,
            seed=int(args.seed),
            export_ply=bool(args.export_ply),
            compress=not bool(args.no_compress),
        )
        for object_index, grasp_path in enumerate(grasp_files)
    ]
    results = _run_jobs(
        jobs,
        num_workers=int(args.num_workers),
        gpu_ids=gpu_ids,
        no_progress=bool(args.no_progress),
    )
    manifest_path = output_root / "manifest.jsonl"
    _merge_manifest_parts(results, manifest_path)
    num_samples = sum(result.num_samples for result in results)
    objects_written = sum(1 for result in results if result.num_samples > 0)

    metadata = {
        "dataset_format": "grasp_generator_dexgraspnet_partial_v1",
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "num_objects": objects_written,
        "num_samples": num_samples,
        "num_points": int(args.num_points),
        "visibility_probe_points": int(args.visibility_probe_points),
        "wrist_axis": args.wrist_axis,
        "gripper_origin_offset_m": float(args.gripper_origin_offset_m),
        "num_workers": int(args.num_workers),
        "gpu_ids": gpu_ids,
        "compress_npz": not bool(args.no_compress),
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
    if args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")


@dataclass(frozen=True)
class ObjectBuildJob:
    object_index: int
    grasp_path: Path
    roots: DexGraspNetRoots
    output_root: Path
    num_points: int
    visibility_probe_points: int
    wrist_axis: str
    gripper_origin_offset_m: float
    max_grasps_per_object: int | None
    seed: int
    export_ply: bool
    compress: bool


@dataclass(frozen=True)
class ObjectBuildResult:
    object_index: int
    object_code: str
    num_samples: int
    manifest_part_path: Path


def _run_jobs(
    jobs: list[ObjectBuildJob],
    *,
    num_workers: int,
    gpu_ids: list[int],
    no_progress: bool,
) -> list[ObjectBuildResult]:
    if num_workers == 1:
        _bind_gpu(gpu_ids[0] if gpu_ids else None)
        iterator = tqdm(jobs, desc="objects", unit="object", disable=no_progress)
        return [_build_object(job) for job in iterator]

    results: list[ObjectBuildResult] = []
    progress = tqdm(total=len(jobs), desc="objects", unit="object", disable=no_progress)
    futures = []
    try:
        if gpu_ids:
            executors = _make_gpu_executors(num_workers=num_workers, gpu_ids=gpu_ids)
        else:
            executors = [ProcessPoolExecutor(max_workers=num_workers)]
        try:
            for job in jobs:
                executor = executors[job.object_index % len(executors)]
                futures.append(executor.submit(_build_object, job))
            for future in as_completed(futures):
                results.append(future.result())
                progress.update(1)
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=False)
    finally:
        progress.close()
    return results


def _build_object(job: ObjectBuildJob) -> ObjectBuildResult:
    object_code = job.grasp_path.stem
    mesh_path = mesh_path_for_object(job.roots.mesh_root, object_code)
    vertices, faces = load_obj_mesh(mesh_path)
    entries = load_grasp_entries(job.grasp_path)
    limit = len(entries)
    if job.max_grasps_per_object is not None:
        limit = min(limit, job.max_grasps_per_object)

    object_sample_dir = job.output_root / "samples" / object_code
    object_sample_dir.mkdir(parents=True, exist_ok=True)
    manifest_parts_dir = job.output_root / "_manifest_parts"
    manifest_parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_part_path = manifest_parts_dir / f"{job.object_index:06d}_{object_code}.jsonl"

    with manifest_part_path.open("w", encoding="utf-8") as manifest:
        for grasp_index in range(limit):
            _build_grasp_sample(
                job=job,
                object_code=object_code,
                grasp_index=grasp_index,
                entry=entries[grasp_index],
                mesh_path=mesh_path,
                vertices=vertices,
                faces=faces,
                manifest=manifest,
            )

    return ObjectBuildResult(
        object_index=job.object_index,
        object_code=object_code,
        num_samples=limit,
        manifest_part_path=manifest_part_path,
    )


def _build_grasp_sample(
    *,
    job: ObjectBuildJob,
    object_code: str,
    grasp_index: int,
    entry: object,
    mesh_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    manifest: TextIO,
) -> None:
    target = parse_grasp_entry(object_code, grasp_index, entry)
    probe_points = sample_surface_points(
        vertices,
        faces,
        scale=target.scale,
        num_points=job.visibility_probe_points,
        seed=stable_seed(job.seed, object_code, grasp_index, "probe"),
    )
    view = make_wrist_aligned_view(
        wrist_translation=target.wrist_translation,
        wrist_rotation_matrix=target.wrist_rotation_matrix,
        object_points=probe_points,
        wrist_axis=job.wrist_axis,
        gripper_origin_offset_m=job.gripper_origin_offset_m,
    )
    partial_points_object = sample_visible_surface_points(
        vertices,
        faces,
        scale=target.scale,
        view_origin_object=view.object_T_gripper[:3, 3],
        num_points=job.num_points,
        seed=stable_seed(job.seed, object_code, grasp_index, "partial"),
    )
    partial_points_gripper = transform_points(
        invert_transform(view.object_T_gripper),
        partial_points_object,
    )
    relative_path = Path("samples") / object_code / f"grasp_{grasp_index:06d}.npz"
    sample_path = job.output_root / relative_path
    save_npz = np.savez_compressed if job.compress else np.savez
    save_npz(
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

    object_ply_relative_path = None
    gripper_ply_relative_path = None
    if job.export_ply:
        object_ply_relative_path = Path("ply") / object_code / f"grasp_{grasp_index:06d}_partial_object.ply"
        gripper_ply_relative_path = Path("ply") / object_code / f"grasp_{grasp_index:06d}_partial_gripper.ply"
        write_point_cloud_ply(job.output_root / object_ply_relative_path, partial_points_object, rgb=(80, 170, 255))
        write_point_cloud_ply(job.output_root / gripper_ply_relative_path, partial_points_gripper, rgb=(255, 170, 80))

    manifest.write(
        json.dumps(
            {
                "sample_path": relative_path.as_posix(),
                "object_code": object_code,
                "grasp_index": grasp_index,
                "scale": target.scale,
                "hand_type": "shadow_hand",
                "mesh_path": mesh_path.relative_to(job.roots.repo_root).as_posix(),
                "partial_object_ply_path": (
                    object_ply_relative_path.as_posix() if object_ply_relative_path is not None else None
                ),
                "partial_gripper_ply_path": (
                    gripper_ply_relative_path.as_posix() if gripper_ply_relative_path is not None else None
                ),
            },
            sort_keys=True,
        )
        + "\n"
    )


def _merge_manifest_parts(results: list[ObjectBuildResult], manifest_path: Path) -> None:
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for result in sorted(results, key=lambda item: item.object_index):
            with result.manifest_part_path.open("r", encoding="utf-8") as part:
                shutil.copyfileobj(part, manifest)
    shutil.rmtree(manifest_path.parent / "_manifest_parts")


def _parse_gpu_ids(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return []
    gpu_ids = []
    for item in raw.split(","):
        item = item.strip()
        if item == "":
            continue
        gpu_id = int(item)
        if gpu_id < 0:
            raise ValueError("--gpu-ids must contain non-negative integers")
        gpu_ids.append(gpu_id)
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu-ids must not contain duplicates")
    return gpu_ids


def _make_gpu_executors(num_workers: int, gpu_ids: list[int]) -> list[ProcessPoolExecutor]:
    executors = []
    worker_counts = _split_worker_counts(num_workers, len(gpu_ids))
    for gpu_id, worker_count in zip(gpu_ids, worker_counts):
        if worker_count > 0:
            executors.append(
                ProcessPoolExecutor(
                    max_workers=worker_count,
                    initializer=_bind_gpu,
                    initargs=(gpu_id,),
                )
            )
    return executors


def _split_worker_counts(num_workers: int, num_groups: int) -> list[int]:
    base = num_workers // num_groups
    remainder = num_workers % num_groups
    return [base + (1 if index < remainder else 0) for index in range(num_groups)]


def _bind_gpu(gpu_id: int | None) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


if __name__ == "__main__":
    main()
