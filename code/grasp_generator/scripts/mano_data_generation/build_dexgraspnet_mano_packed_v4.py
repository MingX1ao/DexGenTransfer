from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
import queue
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial.transform import Rotation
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
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, SPLIT_NAMES
from grasp_generator.datasets.view_sampling import (
    invert_transform,
    sample_visible_surface_points,
    transform_points,
)
from grasp_generator.mano_data_generation.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


PACKED_V4_FORMAT = "grasp_generator_paired_mano_packed_v4"
CONTACT_V4_FORMAT = "grasp_generator_paired_mano_contact_packed_v4"
FLOAT_KEYS_V4 = (
    "partial_points",
    "full_points",
    "wrist_translation",
    "mano_orient",
    "grasp_pose",
    "hand_pose",
    "mano_betas",
    "grasp_target",
    "hand_target",
    "scale",
    "partial_points_object",
    "full_points_object",
    "object_T_gripper",
    "gripper_T_wrist",
    "object_T_wrist",
    "view_origin_object",
    "approach_direction_object",
    "camera_offset_m",
    "view_jitter_rotvec",
    "mano_global_orient_object",
    "mano_root_translation_object",
    "mano_wrist_translation_object",
    "mano_pose_object",
    "contact_target",
    "contact_distance_m",
    "contact_binary",
)
INT_KEYS_V4 = ("grasp_index", "split_id")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build packed v4 directly from DexGraspNet raw grasps and meshes."
    )
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--full-num-points", type=int, default=2048)
    parser.add_argument("--visibility-probe-points", type=int, default=4096)
    parser.add_argument("--wrist-axis", choices=("x", "y", "z"), default="x")
    parser.add_argument("--camera-offset-min-m", type=float, default=0.04)
    parser.add_argument("--camera-offset-max-m", type=float, default=0.14)
    parser.add_argument("--view-jitter-deg", type=float, default=7.5)
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--val-object-ratio", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--max-grasps-per-object", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--gpu-ids", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--landmark-fit-steps", type=int, default=100)
    parser.add_argument("--force-closure-steps", type=int, default=0)
    parser.add_argument("--skip-force-closure", action="store_true")
    parser.add_argument("--distance-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny self-check build with conservative defaults before full dataset generation.",
    )
    parser.add_argument("--smoke-objects", type=int, default=2)
    parser.add_argument("--smoke-grasps-per-object", type=int, default=2)
    parser.add_argument("--smoke-num-points", type=int, default=2048)
    parser.add_argument("--smoke-landmark-fit-steps", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.smoke_test:
        build_smoke_dataset(args)
    else:
        build_dataset(args)


def build_smoke_dataset(args: argparse.Namespace) -> dict[str, Any]:
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.output_root = (
        Path("/tmp/grasp_generator_v4_smoke")
        if args.output_root is None
        else Path(args.output_root)
    )
    smoke_args.max_objects = int(args.smoke_objects)
    smoke_args.max_grasps_per_object = int(args.smoke_grasps_per_object)
    smoke_args.max_samples = None
    smoke_args.num_points = int(args.smoke_num_points)
    smoke_args.full_num_points = int(args.smoke_num_points)
    smoke_args.visibility_probe_points = max(128, int(args.smoke_num_points) * 2)
    smoke_args.surface_sample_count = max(128, int(args.smoke_num_points) * 2)
    smoke_args.num_workers = 1
    smoke_args.gpu_ids = None
    smoke_args.chunk_size = max(1, int(args.smoke_grasps_per_object))
    smoke_args.batch_size = 1
    smoke_args.landmark_fit_steps = int(args.smoke_landmark_fit_steps)
    smoke_args.force_closure_steps = 0
    smoke_args.skip_force_closure = True
    smoke_args.distance_chunk_size = max(128, int(args.smoke_num_points))
    smoke_args.overwrite = True
    with contextlib.redirect_stdout(_BlankLineFilter(sys.stdout)):
        metadata = build_dataset(smoke_args)
        summary = _validate_smoke_output(smoke_args.output_root)
    metadata["smoke_validation"] = summary
    print(f"Saved smoke dataset to: {Path(smoke_args.output_root).resolve().as_posix()}")
    return metadata


class _BlankLineFilter:
    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def write(self, text: str) -> int:
        if text.strip() == "":
            return len(text)
        return self._wrapped.write(text)

    def flush(self) -> None:
        self._wrapped.flush()


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    roots = DexGraspNetRoots(repo_root=args.dexgraspnet_root.resolve())
    _validate_args(args, roots)
    if args.output_root is None:
        raise ValueError("--output-root is required unless --smoke-test is set")
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    arrays_root = output_root / "arrays"
    arrays_root.mkdir(parents=True)

    specs = _collect_specs(
        roots=roots,
        max_objects=args.max_objects,
        max_grasps_per_object=args.max_grasps_per_object,
        max_samples=args.max_samples,
    )
    if not specs:
        raise ValueError("no DexGraspNet samples selected")
    split_by_object = _make_object_splits(
        specs,
        val_object_ratio=float(args.val_object_ratio),
        seed=int(args.split_seed),
    )
    _create_arrays(
        arrays_root=arrays_root,
        num_samples=len(specs),
        num_points=int(args.num_points),
        full_num_points=int(args.full_num_points),
    )
    jobs = [
        BuildJob(
            job_index=job_index,
            specs=specs[start : start + int(args.chunk_size)],
            start_index=start,
            roots=roots,
            output_root=output_root,
            mano_asset_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
            num_points=int(args.num_points),
            full_num_points=int(args.full_num_points),
            visibility_probe_points=int(args.visibility_probe_points),
            wrist_axis=str(args.wrist_axis),
            camera_offset_min_m=float(args.camera_offset_min_m),
            camera_offset_max_m=float(args.camera_offset_max_m),
            view_jitter_rad=float(np.deg2rad(args.view_jitter_deg)),
            surface_sample_count=int(args.surface_sample_count),
            contact_sigma_m=float(args.contact_sigma_m),
            contact_d_max_m=float(args.contact_d_max_m),
            contact_binary_threshold_m=float(args.contact_binary_threshold_m),
            distance_chunk_size=int(args.distance_chunk_size),
            seed=int(args.seed),
            split_by_object=split_by_object,
            landmark_fit_steps=int(args.landmark_fit_steps),
            force_closure_steps=int(args.force_closure_steps),
            skip_force_closure=bool(args.skip_force_closure),
            batch_size=int(args.batch_size),
        )
        for job_index, start in enumerate(range(0, len(specs), int(args.chunk_size)))
    ]
    results = _run_jobs(
        jobs,
        num_workers=int(args.num_workers),
        gpu_ids=_parse_gpu_ids(args.gpu_ids),
        no_progress=bool(args.no_progress),
    )
    _merge_metadata_parts(results, output_root / "metadata.jsonl")

    normalizer = GraspDataNormalizer()
    split_ids = np.load(arrays_root / "split_id.npy", mmap_mode="r")
    split_counts = {
        split_name: int(np.count_nonzero(split_ids == split_index))
        for split_index, split_name in enumerate(SPLIT_NAMES)
    }
    object_split_counts = {
        split_name: sum(1 for value in split_by_object.values() if value == split_name)
        for split_name in SPLIT_NAMES
    }
    metadata = {
        "dataset_format": CONTACT_V4_FORMAT,
        "base_dataset_format": PACKED_V4_FORMAT,
        "storage": "npy_memmap",
        "target_schema": (
            "grasp_pose_6d_sampled_gripper_frame_wrist_translation_plus_"
            "mano_orient_and_hand_pose_45d"
        ),
        "point_frame": "sampled_gripper",
        "target_frame": "sampled_gripper",
        "debug_frames_included": True,
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": str(args.mano_side),
        "num_samples": len(specs),
        "num_points": int(args.num_points),
        "full_num_points": int(args.full_num_points),
        "visibility_probe_points": int(args.visibility_probe_points),
        "normalization": normalizer.config(),
        "float_keys": list(FLOAT_KEYS_V4),
        "int_keys": list(INT_KEYS_V4),
        "view_sampling": {
            "camera_model": "wrist_aligned_synthetic_depth",
            "wrist_axis": str(args.wrist_axis),
            "offset_distribution": "uniform",
            "camera_offset_min_m": float(args.camera_offset_min_m),
            "camera_offset_max_m": float(args.camera_offset_max_m),
            "view_jitter_deg": float(args.view_jitter_deg),
            "seed": int(args.seed),
        },
        "mano_generation": {
            "landmark_fit_steps": int(args.landmark_fit_steps),
            "force_closure_steps": int(args.force_closure_steps),
            "skip_force_closure": bool(args.skip_force_closure),
        },
        "contact_schema": {
            "target": "partial_point_to_gt_mano_full_mesh_surface_soft_heatmap",
            "frame": "sampled_gripper_raw_meters",
            "surface": "full_mano_mesh",
            "surface_sample_count": int(args.surface_sample_count),
            "target_formula": "exp(-(distance_m**2 / sigma_m**2)); zeroed when distance_m > d_max_m",
            "sigma_m": float(args.contact_sigma_m),
            "d_max_m": float(args.contact_d_max_m),
            "binary_threshold_m": float(args.contact_binary_threshold_m),
        },
        "split_schema": {
            "strategy": "object_code_holdout",
            "split_names": list(SPLIT_NAMES),
            "split_id_array": "split_id",
            "val_object_ratio": float(args.val_object_ratio),
            "split_seed": int(args.split_seed),
            "sample_counts": split_counts,
            "object_counts": object_split_counts,
            "split_by_object": split_by_object,
        },
        "num_workers": int(args.num_workers),
        "gpu_ids": _parse_gpu_ids(args.gpu_ids),
        "chunk_size": int(args.chunk_size),
        "batch_size": int(args.batch_size),
        "joint_names": list(JOINT_NAMES),
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


@dataclass(frozen=True)
class SampleSpec:
    sample_index: int
    object_code: str
    grasp_index: int
    grasp_path: Path
    mesh_path: Path


@dataclass(frozen=True)
class BuildJob:
    job_index: int
    specs: list[SampleSpec]
    start_index: int
    roots: DexGraspNetRoots
    output_root: Path
    mano_asset_root: Path
    mano_side: str
    num_points: int
    full_num_points: int
    visibility_probe_points: int
    wrist_axis: str
    camera_offset_min_m: float
    camera_offset_max_m: float
    view_jitter_rad: float
    surface_sample_count: int
    contact_sigma_m: float
    contact_d_max_m: float
    contact_binary_threshold_m: float
    distance_chunk_size: int
    seed: int
    split_by_object: dict[str, str]
    landmark_fit_steps: int
    force_closure_steps: int
    skip_force_closure: bool
    batch_size: int


@dataclass(frozen=True)
class BuildResult:
    job_index: int
    num_samples: int
    metadata_part_path: Path


def _collect_specs(
    *,
    roots: DexGraspNetRoots,
    max_objects: int | None,
    max_grasps_per_object: int | None,
    max_samples: int | None,
) -> list[SampleSpec]:
    grasp_files = list_grasp_files(roots.grasp_root)
    if max_objects is not None:
        grasp_files = grasp_files[:max_objects]
    specs: list[SampleSpec] = []
    sample_index = 0
    for grasp_path in grasp_files:
        object_code = grasp_path.stem
        mesh_path = mesh_path_for_object(roots.mesh_root, object_code)
        entries = load_grasp_entries(grasp_path)
        limit = len(entries)
        if max_grasps_per_object is not None:
            limit = min(limit, max_grasps_per_object)
        for grasp_index in range(limit):
            specs.append(
                SampleSpec(
                    sample_index=sample_index,
                    object_code=object_code,
                    grasp_index=grasp_index,
                    grasp_path=grasp_path,
                    mesh_path=mesh_path,
                )
            )
            sample_index += 1
            if max_samples is not None and len(specs) >= max_samples:
                return specs
    return specs


def _create_arrays(
    *,
    arrays_root: Path,
    num_samples: int,
    num_points: int,
    full_num_points: int,
) -> None:
    shapes = {
        "partial_points": (num_samples, num_points, 3),
        "full_points": (num_samples, full_num_points, 3),
        "wrist_translation": (num_samples, 3),
        "mano_orient": (num_samples, 3),
        "grasp_pose": (num_samples, 6),
        "hand_pose": (num_samples, 45),
        "mano_betas": (num_samples, 10),
        "grasp_target": (num_samples, 51),
        "hand_target": (num_samples, 22),
        "scale": (num_samples,),
        "partial_points_object": (num_samples, num_points, 3),
        "full_points_object": (num_samples, full_num_points, 3),
        "object_T_gripper": (num_samples, 4, 4),
        "gripper_T_wrist": (num_samples, 4, 4),
        "object_T_wrist": (num_samples, 4, 4),
        "view_origin_object": (num_samples, 3),
        "approach_direction_object": (num_samples, 3),
        "camera_offset_m": (num_samples,),
        "view_jitter_rotvec": (num_samples, 3),
        "mano_global_orient_object": (num_samples, 3),
        "mano_root_translation_object": (num_samples, 3),
        "mano_wrist_translation_object": (num_samples, 3),
        "mano_pose_object": (num_samples, 48),
        "contact_target": (num_samples, num_points),
        "contact_distance_m": (num_samples, num_points),
        "contact_binary": (num_samples, num_points),
    }
    for key in FLOAT_KEYS_V4:
        array = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.float32,
            shape=shapes[key],
        )
        array.flush()
    for key in INT_KEYS_V4:
        array = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(num_samples,),
        )
        array.flush()


def _run_jobs(
    jobs: list[BuildJob],
    *,
    num_workers: int,
    gpu_ids: list[int],
    no_progress: bool,
) -> list[BuildResult]:
    if num_workers == 1:
        _bind_gpu(gpu_ids[0] if gpu_ids else None)
        progress = _progress_bar(
            total=sum(len(job.specs) for job in jobs),
            no_progress=no_progress,
        )
        results = []
        try:
            for job in jobs:
                result = _build_job(job)
                results.append(result)
                progress.update(result.num_samples)
        finally:
            progress.close()
        return results

    progress = _progress_bar(
        total=sum(len(job.specs) for job in jobs),
        no_progress=no_progress,
    )
    results: list[BuildResult] = []
    spawn_context = mp.get_context("spawn")
    try:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=spawn_context,
            initializer=_bind_gpu_for_worker,
            initargs=(gpu_ids,),
        ) as executor:
            futures = [executor.submit(_build_job, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                progress.update(result.num_samples)
    finally:
        progress.close()
    return results


def _bind_gpu_for_worker(gpu_ids: list[int]) -> None:
    if not gpu_ids:
        return
    process_name = mp.current_process().name
    try:
        worker_index = int(process_name.rsplit("-", 1)[-1]) - 1
    except ValueError:
        worker_index = 0
    _bind_gpu(gpu_ids[worker_index % len(gpu_ids)])


def _bind_gpu(gpu_id: int | None) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


def _build_job(job: BuildJob) -> BuildResult:
    with contextlib.redirect_stdout(_WorkerOutputFilter()), contextlib.redirect_stderr(
        _WorkerOutputFilter()
    ):
        return _build_job_impl(job)


def _build_job_impl(job: BuildJob) -> BuildResult:
    arrays = _open_arrays(job.output_root / "arrays")
    normalizer = GraspDataNormalizer()
    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=job.mano_asset_root,
            mano_side=job.mano_side,
            dexgraspnet_root=job.roots.repo_root,
            device="auto",
            landmark_fit_steps=job.landmark_fit_steps,
            force_closure_steps=job.force_closure_steps,
            skip_force_closure=job.skip_force_closure,
        )
    )
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=job.mano_asset_root,
            mano_side=job.mano_side,
            device="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        )
    )
    surface_sampler = ManoSurfaceSampler(
        faces=mano_model.faces,
        sample_count=job.surface_sample_count,
    )
    metadata_part_path = job.output_root / "metadata_parts" / f"part_{job.job_index:06d}.jsonl"
    metadata_part_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    entries_cache: dict[Path, np.ndarray] = {}
    with metadata_part_path.open("w", encoding="utf-8") as metadata_file:
        for start in range(0, len(job.specs), job.batch_size):
            batch_specs = job.specs[start : start + job.batch_size]
            prepared = [
                _prepare_sample(
                    job=job,
                    spec=spec,
                    mesh_cache=mesh_cache,
                    entries_cache=entries_cache,
                )
                for spec in batch_specs
            ]
            mano_results = retargeter.retarget_samples([item["retarget_sample"] for item in prepared])
            for item, mano_result in zip(prepared, mano_results):
                row = _write_sample(
                    arrays=arrays,
                    normalizer=normalizer,
                    mano_model=mano_model,
                    surface_sampler=surface_sampler,
                    item=item,
                    mano_result=mano_result,
                    job=job,
                )
                metadata_file.write(json.dumps(row, sort_keys=True) + "\n")
    for array in arrays.values():
        array.flush()
    return BuildResult(
        job_index=job.job_index,
        num_samples=len(job.specs),
        metadata_part_path=metadata_part_path,
    )


def _progress_bar(*, total: int, no_progress: bool) -> tqdm:
    return tqdm(
        total=total,
        desc="samples",
        unit="sample",
        disable=bool(no_progress) or not sys.stderr.isatty(),
        dynamic_ncols=True,
        mininterval=1.0,
        leave=True,
    )


class _WorkerOutputFilter:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def _open_arrays(arrays_root: Path) -> dict[str, np.memmap]:
    arrays: dict[str, np.memmap] = {}
    for key in FLOAT_KEYS_V4 + INT_KEYS_V4:
        arrays[key] = np.load(arrays_root / f"{key}.npy", mmap_mode="r+")
    return arrays


def _prepare_sample(
    *,
    job: BuildJob,
    spec: SampleSpec,
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    entries_cache: dict[Path, np.ndarray],
) -> dict[str, Any]:
    vertices, faces = _load_mesh_cached(mesh_cache, spec.object_code, spec.mesh_path)
    entries = _load_entries_cached(entries_cache, spec.grasp_path)
    target = parse_grasp_entry(spec.object_code, spec.grasp_index, entries[spec.grasp_index])
    probe_points = sample_surface_points(
        vertices,
        faces,
        scale=target.scale,
        num_points=job.visibility_probe_points,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "probe"),
    )
    view = make_sampled_wrist_camera_view(
        wrist_translation=target.wrist_translation,
        wrist_rotation_matrix=target.wrist_rotation_matrix,
        object_points=probe_points,
        wrist_axis=job.wrist_axis,
        offset_min_m=job.camera_offset_min_m,
        offset_max_m=job.camera_offset_max_m,
        jitter_rad=job.view_jitter_rad,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "view"),
    )
    partial_points_object = sample_visible_surface_points(
        vertices,
        faces,
        scale=target.scale,
        view_origin_object=view.object_T_gripper[:3, 3],
        num_points=job.num_points,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "partial"),
    )
    full_points_object = sample_surface_points(
        vertices,
        faces,
        scale=target.scale,
        num_points=job.full_num_points,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "full"),
    )
    return {
        "spec": spec,
        "target": target,
        "view": view,
        "partial_points_object": partial_points_object,
        "full_points_object": full_points_object,
        "retarget_sample": {
            "partial_points_object": partial_points_object,
            "wrist_translation": target.wrist_translation,
            "wrist_rotation_matrix": target.wrist_rotation_matrix,
            "hand_joint_positions": target.hand_joint_positions,
            "hand_pose": target.hand_pose,
            "grasp_index": int(spec.grasp_index),
            "object_code": spec.object_code,
            "sample_path": "",
        },
    }


def _write_sample(
    *,
    arrays: dict[str, np.memmap],
    normalizer: GraspDataNormalizer,
    mano_model: ManoModel,
    surface_sampler: "ManoSurfaceSampler",
    item: dict[str, Any],
    mano_result: Any,
    job: BuildJob,
) -> dict[str, Any]:
    spec: SampleSpec = item["spec"]
    target = item["target"]
    view: SampledWristCameraView = item["view"]
    index = int(spec.sample_index)
    object_t_gripper = view.object_T_gripper
    gripper_t_object = invert_transform(object_t_gripper)
    partial_points_object = np.asarray(item["partial_points_object"], dtype=np.float32)
    full_points_object = np.asarray(item["full_points_object"], dtype=np.float32)
    partial_points_raw = transform_points(gripper_t_object, partial_points_object)
    full_points_raw = transform_points(gripper_t_object, full_points_object)

    mano_global_orient_object = np.asarray(mano_result.mano_global_orient, dtype=np.float32).reshape(3)
    mano_hand_pose = np.asarray(mano_result.mano_hand_pose, dtype=np.float32).reshape(45)
    mano_betas = np.asarray(mano_result.mano_betas, dtype=np.float32).reshape(10)
    mano_root_translation = np.asarray(mano_result.mano_root_translation, dtype=np.float32).reshape(3)
    mano_output = mano_model.forward(
        global_orient=mano_global_orient_object,
        hand_pose=mano_hand_pose,
        betas=mano_betas,
        transl=mano_root_translation,
    )
    mano_wrist_translation_object = np.asarray(mano_output["joints"][0, 0], dtype=np.float32).reshape(3)
    wrist_translation_raw = transform_points(
        gripper_t_object,
        mano_wrist_translation_object.reshape(1, 3),
    ).reshape(3)
    mano_orient_raw = _mano_global_orient_in_gripper_frame(
        object_t_gripper=object_t_gripper,
        mano_global_orient_object=mano_global_orient_object,
    )
    grasp_pose_raw = np.concatenate([wrist_translation_raw, mano_orient_raw], axis=0).astype(np.float32)
    grasp_target_raw = np.concatenate([grasp_pose_raw, mano_hand_pose], axis=0).astype(np.float32)

    partial_points = normalizer.normalize_points(partial_points_raw)
    full_points = normalizer.normalize_points(full_points_raw)
    wrist_translation = normalizer.normalize_wrist_translation(wrist_translation_raw)
    mano_orient = normalizer.normalize_mano_pose(mano_orient_raw)
    grasp_pose = np.concatenate([wrist_translation, mano_orient], axis=0).astype(np.float32)
    hand_pose = normalizer.normalize_mano_pose(mano_hand_pose)
    grasp_target = np.concatenate([grasp_pose, hand_pose], axis=0).astype(np.float32)
    hand_target = normalizer.normalize_hand_target(target.hand_joint_positions)

    surface_points = surface_sampler.sample(
        transform_points(gripper_t_object, mano_output["vertices"][0].astype(np.float32))
    )
    nearest = _nearest_distances(
        partial_points_raw,
        surface_points,
        point_chunk_size=job.distance_chunk_size,
    )
    contact_target = np.exp(-np.square(nearest) / float(job.contact_sigma_m * job.contact_sigma_m))
    contact_target = np.where(nearest <= float(job.contact_d_max_m), contact_target, 0.0)
    contact_binary = (nearest <= float(job.contact_binary_threshold_m)).astype(np.float32)

    arrays["partial_points"][index] = partial_points
    arrays["full_points"][index] = full_points
    arrays["wrist_translation"][index] = wrist_translation
    arrays["mano_orient"][index] = mano_orient
    arrays["grasp_pose"][index] = grasp_pose
    arrays["hand_pose"][index] = hand_pose
    arrays["mano_betas"][index] = mano_betas
    arrays["grasp_target"][index] = grasp_target
    arrays["hand_target"][index] = hand_target
    arrays["scale"][index] = np.float32(target.scale)
    arrays["partial_points_object"][index] = partial_points_object
    arrays["full_points_object"][index] = full_points_object
    arrays["object_T_gripper"][index] = object_t_gripper
    arrays["gripper_T_wrist"][index] = view.gripper_T_wrist
    arrays["object_T_wrist"][index] = view.object_T_wrist
    arrays["view_origin_object"][index] = object_t_gripper[:3, 3]
    arrays["approach_direction_object"][index] = view.approach_direction_object
    arrays["camera_offset_m"][index] = np.float32(view.camera_offset_m)
    arrays["view_jitter_rotvec"][index] = view.view_jitter_rotvec
    arrays["mano_global_orient_object"][index] = mano_global_orient_object
    arrays["mano_root_translation_object"][index] = mano_root_translation
    arrays["mano_wrist_translation_object"][index] = mano_wrist_translation_object
    arrays["mano_pose_object"][index] = np.concatenate([mano_global_orient_object, mano_hand_pose], axis=0)
    arrays["contact_target"][index] = contact_target.astype(np.float32, copy=False)
    arrays["contact_distance_m"][index] = nearest.astype(np.float32, copy=False)
    arrays["contact_binary"][index] = contact_binary
    arrays["grasp_index"][index] = int(spec.grasp_index)
    arrays["split_id"][index] = SPLIT_NAMES.index(job.split_by_object[spec.object_code])

    return {
        "dataset_index": int(index),
        "object_code": spec.object_code,
        "grasp_index": int(spec.grasp_index),
        "mesh_path": spec.mesh_path.relative_to(job.roots.repo_root).as_posix(),
        "grasp_path": spec.grasp_path.relative_to(job.roots.repo_root).as_posix(),
        "split": job.split_by_object[spec.object_code],
        "scale": float(target.scale),
        "camera_offset_m": float(view.camera_offset_m),
        "view_jitter_rotvec": view.view_jitter_rotvec.astype(float).tolist(),
        "force_closure_error": mano_result.force_closure_error,
        "fit_error": mano_result.fit_error,
        "mano_mapping": mano_result.mano_mapping,
        "frame_contract": (
            "partial_points/full_points and grasp_target are in sampled gripper frame; "
            "object-frame debug arrays and transforms are stored in arrays/."
        ),
    }


@dataclass(frozen=True)
class SampledWristCameraView:
    object_T_gripper: np.ndarray
    gripper_T_wrist: np.ndarray
    object_T_wrist: np.ndarray
    approach_direction_object: np.ndarray
    object_center: np.ndarray
    camera_offset_m: float
    view_jitter_rotvec: np.ndarray


def make_sampled_wrist_camera_view(
    *,
    wrist_translation: np.ndarray,
    wrist_rotation_matrix: np.ndarray,
    object_points: np.ndarray,
    wrist_axis: str,
    offset_min_m: float,
    offset_max_m: float,
    jitter_rad: float,
    seed: int,
) -> SampledWristCameraView:
    wrist_translation = np.asarray(wrist_translation, dtype=np.float32).reshape(3)
    wrist_rotation = np.asarray(wrist_rotation_matrix, dtype=np.float32).reshape(3, 3)
    object_points = np.asarray(object_points, dtype=np.float32)
    object_center = object_points.mean(axis=0).astype(np.float32)
    approach = _axis_from_rotation(wrist_rotation, wrist_axis)
    to_object = object_center - wrist_translation
    if float(np.linalg.norm(to_object)) <= 1e-8:
        raise ValueError("wrist translation must not equal object center")
    if float(np.dot(approach, to_object)) < 0.0:
        approach = -approach
    approach = _normalize(approach)
    y_hint = wrist_rotation[:, 1].astype(np.float32)
    if abs(float(np.dot(_normalize(y_hint), approach))) > 0.95:
        y_hint = wrist_rotation[:, 2].astype(np.float32)
    z_axis = _normalize(np.cross(approach, y_hint))
    y_axis = _normalize(np.cross(z_axis, approach))
    object_r_gripper = np.stack([approach, y_axis, z_axis], axis=1).astype(np.float32)

    rng = np.random.default_rng(seed)
    offset = float(rng.uniform(offset_min_m, offset_max_m))
    jitter_rotvec = rng.uniform(-jitter_rad, jitter_rad, size=3).astype(np.float32)
    if jitter_rad > 0.0:
        object_r_gripper = (
            object_r_gripper @ Rotation.from_rotvec(jitter_rotvec).as_matrix().astype(np.float32)
        ).astype(np.float32)
        approach = object_r_gripper[:, 0].astype(np.float32)
    else:
        jitter_rotvec = np.zeros(3, dtype=np.float32)
    gripper_origin = wrist_translation + approach * np.float32(offset)

    object_t_wrist = np.eye(4, dtype=np.float32)
    object_t_wrist[:3, :3] = wrist_rotation
    object_t_wrist[:3, 3] = wrist_translation
    object_t_gripper = np.eye(4, dtype=np.float32)
    object_t_gripper[:3, :3] = object_r_gripper
    object_t_gripper[:3, 3] = gripper_origin
    gripper_t_wrist = invert_transform(object_t_gripper) @ object_t_wrist
    return SampledWristCameraView(
        object_T_gripper=object_t_gripper.astype(np.float32),
        gripper_T_wrist=gripper_t_wrist.astype(np.float32),
        object_T_wrist=object_t_wrist.astype(np.float32),
        approach_direction_object=approach.astype(np.float32),
        object_center=object_center.astype(np.float32),
        camera_offset_m=float(offset),
        view_jitter_rotvec=jitter_rotvec.astype(np.float32),
    )


class ManoSurfaceSampler:
    def __init__(self, *, faces: np.ndarray, sample_count: int) -> None:
        self.faces = np.asarray(faces, dtype=np.int64)
        self.sample_count = int(sample_count)

    def sample(self, vertices: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices, dtype=np.float32)
        face_vertices = vertices[self.faces]
        areas = _triangle_areas(face_vertices)
        counts = _deterministic_face_counts(areas, self.sample_count)
        face_indices = np.repeat(np.arange(areas.shape[0], dtype=np.int64), counts)
        sequence = np.arange(face_indices.shape[0], dtype=np.float64)
        u = _fractional(sequence * 0.7548776662466927 + 0.5)
        v = _fractional(sequence * 0.5698402909980532 + 0.25)
        sqrt_u = np.sqrt(u)
        barycentric = np.stack([1.0 - sqrt_u, sqrt_u * (1.0 - v), sqrt_u * v], axis=1).astype(np.float32)
        triangles = face_vertices[face_indices]
        return np.sum(triangles * barycentric[:, None, :].transpose(0, 2, 1), axis=1).astype(np.float32)


def _deterministic_face_counts(areas: np.ndarray, sample_count: int) -> np.ndarray:
    expected = areas / np.sum(areas) * float(sample_count)
    counts = np.floor(expected).astype(np.int64)
    remainder = int(sample_count - int(np.sum(counts)))
    if remainder > 0:
        order = np.argsort(-(expected - counts))
        counts[order[:remainder]] += 1
    return counts


def _nearest_distances(points: np.ndarray, targets: np.ndarray, *, point_chunk_size: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    nearest_sq = np.full((points.shape[0],), np.inf, dtype=np.float32)
    for start in range(0, points.shape[0], point_chunk_size):
        stop = min(start + point_chunk_size, points.shape[0])
        diff = points[start:stop, None, :] - targets[None, :, :]
        nearest_sq[start:stop] = np.min(np.sum(diff * diff, axis=2), axis=1)
    return np.sqrt(nearest_sq).astype(np.float32)


def _load_mesh_cached(
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
    object_code: str,
    mesh_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    cached = cache.get(object_code)
    if cached is not None:
        return cached
    vertices, faces = load_obj_mesh(mesh_path)
    cache[object_code] = (vertices, faces)
    return vertices, faces


def _load_entries_cached(cache: dict[Path, np.ndarray], grasp_path: Path) -> np.ndarray:
    cached = cache.get(grasp_path)
    if cached is not None:
        return cached
    entries = load_grasp_entries(grasp_path)
    cache[grasp_path] = entries
    return entries


def _merge_metadata_parts(results: list[BuildResult], metadata_path: Path) -> None:
    with metadata_path.open("w", encoding="utf-8") as output:
        for result in sorted(results, key=lambda item: item.job_index):
            with result.metadata_part_path.open("r", encoding="utf-8") as part:
                shutil.copyfileobj(part, output)
    shutil.rmtree(metadata_path.parent / "metadata_parts")


def _make_object_splits(
    specs: list[SampleSpec],
    *,
    val_object_ratio: float,
    seed: int,
) -> dict[str, str]:
    object_codes = sorted({spec.object_code for spec in specs})
    rng = np.random.default_rng(seed)
    shuffled = list(object_codes)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_object_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_objects = set(shuffled[:val_count])
    return {object_code: ("val" if object_code in val_objects else "train") for object_code in object_codes}


def _mano_global_orient_in_gripper_frame(
    *,
    object_t_gripper: np.ndarray,
    mano_global_orient_object: np.ndarray,
) -> np.ndarray:
    object_r_gripper = np.asarray(object_t_gripper, dtype=np.float32).reshape(4, 4)[:3, :3]
    gripper_r_object = object_r_gripper.T
    object_r_mano = Rotation.from_rotvec(np.asarray(mano_global_orient_object, dtype=np.float32).reshape(3)).as_matrix()
    gripper_r_mano = gripper_r_object @ object_r_mano
    return Rotation.from_matrix(gripper_r_mano).as_rotvec().astype(np.float32)


def _axis_from_rotation(rotation: np.ndarray, axis: str) -> np.ndarray:
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    return np.asarray(rotation, dtype=np.float32)[:, axis_index]


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return (vector / np.float32(norm)).astype(np.float32)


def _triangle_areas(face_vertices: np.ndarray) -> np.ndarray:
    edge_a = face_vertices[:, 1] - face_vertices[:, 0]
    edge_b = face_vertices[:, 2] - face_vertices[:, 0]
    return 0.5 * np.linalg.norm(np.cross(edge_a, edge_b), axis=1)


def _fractional(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


def _parse_gpu_ids(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return []
    gpu_ids = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            gpu_ids.append(int(item))
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu-ids must not contain duplicates")
    return gpu_ids


def _validate_args(args: argparse.Namespace, roots: DexGraspNetRoots) -> None:
    if not roots.repo_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet root does not exist: {roots.repo_root}")
    if not roots.grasp_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet grasp root does not exist: {roots.grasp_root}")
    if not roots.mesh_root.is_dir():
        raise FileNotFoundError(f"DexGraspNet mesh root does not exist: {roots.mesh_root}")
    if not args.mano_asset_root.is_dir():
        raise FileNotFoundError(f"MANO asset root does not exist: {args.mano_asset_root}")
    if args.smoke_objects <= 0:
        raise ValueError("--smoke-objects must be positive")
    if args.smoke_grasps_per_object <= 0:
        raise ValueError("--smoke-grasps-per-object must be positive")
    if args.smoke_num_points <= 0:
        raise ValueError("--smoke-num-points must be positive")
    if args.smoke_landmark_fit_steps <= 0:
        raise ValueError("--smoke-landmark-fit-steps must be positive")
    if args.num_points <= 0 or args.full_num_points <= 0:
        raise ValueError("point counts must be positive")
    if args.camera_offset_min_m < 0.0 or args.camera_offset_max_m <= args.camera_offset_min_m:
        raise ValueError("camera offset range must satisfy 0 <= min < max")
    if args.view_jitter_deg < 0.0:
        raise ValueError("--view-jitter-deg must be non-negative")
    if not 0.0 < args.val_object_ratio < 1.0:
        raise ValueError("--val-object-ratio must be in (0, 1)")
    if args.max_objects is not None and args.max_objects <= 0:
        raise ValueError("--max-objects must be positive")
    if args.max_grasps_per_object is not None and args.max_grasps_per_object <= 0:
        raise ValueError("--max-grasps-per-object must be positive")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.num_workers <= 0 or args.chunk_size <= 0 or args.batch_size <= 0:
        raise ValueError("worker, chunk, and batch sizes must be positive")
    if args.landmark_fit_steps <= 0:
        raise ValueError("--landmark-fit-steps must be positive")
    if args.force_closure_steps < 0:
        raise ValueError("--force-closure-steps must be non-negative")
    if args.surface_sample_count <= 0:
        raise ValueError("--surface-sample-count must be positive")
    if args.contact_sigma_m <= 0.0 or args.contact_d_max_m <= 0.0 or args.contact_binary_threshold_m <= 0.0:
        raise ValueError("contact distance parameters must be positive")
    if args.distance_chunk_size <= 0:
        raise ValueError("--distance-chunk-size must be positive")
    _parse_gpu_ids(args.gpu_ids)


def _validate_smoke_output(output_root: Path) -> dict[str, Any]:
    from grasp_generator.datasets import PackedDexGraspNetManoDataset

    dataset = PackedDexGraspNetManoDataset(
        output_root,
        include_debug_fields=True,
        include_contact_fields=True,
        include_metadata=True,
        split="all",
    )
    sample = dataset[0]
    required = (
        "partial_points",
        "full_points",
        "grasp_target",
        "contact_target",
        "partial_points_object",
        "full_points_object",
        "object_T_gripper",
        "mano_global_orient_object",
        "mano_pose_object",
        "camera_offset_m",
    )
    for key in required:
        if key not in sample:
            raise RuntimeError(f"smoke validation missing sample key: {key}")
    for key in required:
        value = sample[key]
        if hasattr(value, "detach"):
            array = value.detach().cpu().numpy()
            if not np.all(np.isfinite(array)):
                raise RuntimeError(f"smoke validation found non-finite values in {key}")
    return {
        "dataset_len": len(dataset),
        "partial_points_shape": list(sample["partial_points"].shape),
        "full_points_shape": list(sample["full_points"].shape),
        "grasp_target_shape": list(sample["grasp_target"].shape),
        "contact_target_shape": list(sample["contact_target"].shape),
        "camera_offset_m": float(sample["camera_offset_m"].detach().cpu().numpy()),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
    }


if __name__ == "__main__":
    main()
