from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial import cKDTree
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


CONTACT_V7_FORMAT = "grasp_generator_paired_mano_world_scene_contact_packed_v7"
POINT_SEMANTIC_OBJECT = 1
POINT_SEMANTIC_TABLE = 2
DEFAULT_SCENE_NUM_POINTS = 8192
DEFAULT_OBJECT_NUM_POINTS = 2048

FLOAT_KEYS_V5 = (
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
    "contact_target",
    "contact_distance_m",
    "contact_binary",
    "scene_points_object",
    "object_partial_points_camera",
    "full_points_object",
    "object_T_camera",
    "camera_T_object",
    "object_T_wrist",
    "wrist_T_camera",
    "object_partial_center_camera",
    "full_object_center_camera",
    "camera_origin_object",
    "camera_forward_object",
    "plane_center_object",
    "plane_normal_object",
    "mano_global_orient_object",
    "mano_root_translation_object",
    "mano_wrist_translation_object",
    "mano_pose_object",
)
INT_ARRAY_SHAPES = {
    "grasp_index": (),
    "split_id": (),
    "point_semantic": ("scene_num_points",),
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build packed v7 gravity-aligned world-scene MANO/contact data from DexGraspNet."
    )
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help="Deprecated alias for --scene-num-points and --object-num-points when those are unset.",
    )
    parser.add_argument("--scene-num-points", type=int, default=DEFAULT_SCENE_NUM_POINTS)
    parser.add_argument("--object-num-points", type=int, default=DEFAULT_OBJECT_NUM_POINTS)
    parser.add_argument("--full-num-points", type=int, default=2048)
    parser.add_argument("--visibility-candidate-multiplier", type=int, default=32)
    parser.add_argument("--visibility-image-resolution", type=int, default=192)
    parser.add_argument("--wrist-axis", choices=("x", "y", "z"), default="z")
    parser.add_argument(
        "--wrist-camera-p",
        type=float,
        nargs=3,
        default=(-0.045, 0.0, 0.105),
        help="Virtual wrist-camera translation in Shadow wrist frame.",
    )
    parser.add_argument(
        "--camera-offset-min-m",
        type=float,
        default=0.0,
        help=(
            "Extra pre-contact standoff from the grasp wrist-camera pose, "
            "moving away from the object along the wrist-to-object approach axis."
        ),
    )
    parser.add_argument("--camera-offset-max-m", type=float, default=0.22)
    parser.add_argument("--camera-position-jitter-m", type=float, default=0.02)
    parser.add_argument("--view-jitter-deg", type=float, default=5.0)
    parser.add_argument("--roll-jitter-deg", type=float, default=5.0)
    parser.add_argument("--grasp-azimuth-center-deg", type=float, default=0.0)
    parser.add_argument("--grasp-azimuth-jitter-deg", type=float, default=30.0)
    parser.add_argument("--grasp-elevation-min-deg", type=float, default=-15.0)
    parser.add_argument("--grasp-elevation-max-deg", type=float, default=15.0)
    parser.add_argument("--object-table-clearance-m", type=float, default=0.0)
    parser.add_argument(
        "--palm-back-offset-m",
        type=float,
        default=0.015,
        help="Approximate distance from the Shadow wrist/palm origin to the back of the palm.",
    )
    parser.add_argument("--side-camera-azimuth-center-deg", type=float, default=-90.0)
    parser.add_argument("--side-camera-azimuth-jitter-deg", type=float, default=25.0)
    parser.add_argument("--side-camera-elevation-min-deg", type=float, default=25.0)
    parser.add_argument("--side-camera-elevation-max-deg", type=float, default=50.0)
    parser.add_argument("--side-camera-distance-min-m", type=float, default=0.35)
    parser.add_argument("--side-camera-distance-max-m", type=float, default=0.55)
    parser.add_argument("--side-camera-target-jitter-m", type=float, default=0.025)
    parser.add_argument(
        "--side-camera-palm-max-angle-deg",
        type=float,
        default=75.0,
        help="Maximum angle between the camera forward direction and palm-facing direction.",
    )
    parser.add_argument("--plane-size-min-m", type=float, default=0.25)
    parser.add_argument("--plane-size-max-m", type=float, default=0.35)
    parser.add_argument(
        "--plane-offset-m",
        type=float,
        default=0.0,
        help="Extra offset behind the object contact plane. Default 0 keeps the plane tangent to the object mesh.",
    )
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
    parser.add_argument(
        "--mano-cache-packed-root",
        type=Path,
        default=None,
        help=(
            "Optional packed v4 root containing object-frame MANO arrays. "
            "When set, skip Shadow-to-MANO retargeting and reuse cached MANO per sample_index."
        ),
    )
    parser.add_argument("--distance-chunk-size", type=int, default=8192)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-objects", type=int, default=8)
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
        Path("/tmp/grasp_generator_v7_world_scene_smoke")
        if args.output_root is None
        else Path(args.output_root)
    )
    smoke_args.max_objects = int(args.smoke_objects)
    smoke_args.max_grasps_per_object = int(args.smoke_grasps_per_object)
    smoke_args.num_points = None
    smoke_args.scene_num_points = int(args.smoke_num_points)
    smoke_args.object_num_points = int(args.smoke_num_points)
    smoke_args.full_num_points = int(args.smoke_num_points)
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
        validation = _validate_smoke_output(smoke_args.output_root)
    metadata["smoke_validation"] = validation
    print(f"Saved smoke dataset to: {Path(smoke_args.output_root).resolve().as_posix()}")
    print(json.dumps(validation, indent=2, sort_keys=True))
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
    _resolve_point_count_args(args)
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
    _validate_mano_cache_coverage(args.mano_cache_packed_root, specs)
    split_by_object = _make_object_splits(
        specs,
        val_object_ratio=float(args.val_object_ratio),
        seed=int(args.split_seed),
    )
    _create_arrays(
        arrays_root=arrays_root,
        num_samples=len(specs),
        scene_num_points=int(args.scene_num_points),
        object_num_points=int(args.object_num_points),
        full_num_points=int(args.full_num_points),
    )
    jobs = [
        BuildJob(
            job_index=job_index,
            specs=specs[start : start + int(args.chunk_size)],
            roots=roots,
            output_root=output_root,
            mano_asset_root=args.mano_asset_root.resolve(),
            mano_side=str(args.mano_side),
            scene_num_points=int(args.scene_num_points),
            object_num_points=int(args.object_num_points),
            full_num_points=int(args.full_num_points),
            visibility_candidate_multiplier=int(args.visibility_candidate_multiplier),
            visibility_image_resolution=int(args.visibility_image_resolution),
            wrist_axis=str(args.wrist_axis),
            wrist_camera_p=tuple(float(v) for v in args.wrist_camera_p),
            grasp_azimuth_center_rad=float(np.deg2rad(args.grasp_azimuth_center_deg)),
            grasp_azimuth_jitter_rad=float(np.deg2rad(args.grasp_azimuth_jitter_deg)),
            grasp_elevation_min_rad=float(np.deg2rad(args.grasp_elevation_min_deg)),
            grasp_elevation_max_rad=float(np.deg2rad(args.grasp_elevation_max_deg)),
            object_table_clearance_m=float(args.object_table_clearance_m),
            palm_back_offset_m=float(args.palm_back_offset_m),
            side_camera_azimuth_center_rad=float(np.deg2rad(args.side_camera_azimuth_center_deg)),
            side_camera_azimuth_jitter_rad=float(np.deg2rad(args.side_camera_azimuth_jitter_deg)),
            side_camera_elevation_min_rad=float(np.deg2rad(args.side_camera_elevation_min_deg)),
            side_camera_elevation_max_rad=float(np.deg2rad(args.side_camera_elevation_max_deg)),
            side_camera_distance_min_m=float(args.side_camera_distance_min_m),
            side_camera_distance_max_m=float(args.side_camera_distance_max_m),
            side_camera_target_jitter_m=float(args.side_camera_target_jitter_m),
            side_camera_palm_max_angle_rad=float(
                np.deg2rad(args.side_camera_palm_max_angle_deg)
            ),
            camera_offset_min_m=float(args.camera_offset_min_m),
            camera_offset_max_m=float(args.camera_offset_max_m),
            camera_position_jitter_m=float(args.camera_position_jitter_m),
            view_jitter_rad=float(np.deg2rad(args.view_jitter_deg)),
            roll_jitter_rad=float(np.deg2rad(args.roll_jitter_deg)),
            plane_size_min_m=float(args.plane_size_min_m),
            plane_size_max_m=float(args.plane_size_max_m),
            plane_offset_m=float(args.plane_offset_m),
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
            mano_cache_packed_root=None
            if args.mano_cache_packed_root is None
            else args.mano_cache_packed_root.resolve(),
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

    normalizer = GraspDataNormalizer(
        point_scale_m=1.0,
        wrist_translation_scale_m=1.0,
        mano_pose_scale_rad=1.0,
        hand_joint_scale_rad=float(np.pi),
    )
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
        "dataset_format": CONTACT_V7_FORMAT,
        "storage": "npy_memmap",
        "target_schema": "external_camera_frame_mano_wrist_translation_plus_mano_orient_and_hand_pose_45d",
        "point_frame": "randomized_side_camera_opencv",
        "target_frame": "randomized_side_camera_opencv",
        "world_frame": "gravity_aligned_z_up_table_z_zero",
        "camera_frame_convention": "opencv_x_right_y_down_z_forward",
        "stored_value_schema": "raw_camera_frame_meters_and_radians",
        "scene_sampling": {
            "mode": "area_uniform_visible_scene",
            "scene_num_points": int(args.scene_num_points),
            "object_num_points": int(args.object_num_points),
            "semantics": {
                "object": POINT_SEMANTIC_OBJECT,
                "table": POINT_SEMANTIC_TABLE,
            },
            "plane_size_min_m": float(args.plane_size_min_m),
            "plane_size_max_m": float(args.plane_size_max_m),
            "plane_offset_m": 0.0,
        },
        "view_sampling": {
            "camera_model": "randomized_external_side_camera",
            "mano_source": "cached_object_frame_packed_v4"
            if args.mano_cache_packed_root is not None
            else "retargeted_from_raw_dexgraspnet",
            "source_packed_v4": None
            if args.mano_cache_packed_root is None
            else args.mano_cache_packed_root.resolve().as_posix(),
            "wrist_axis": str(args.wrist_axis),
            "grasp_azimuth_center_deg": float(args.grasp_azimuth_center_deg),
            "grasp_azimuth_jitter_deg": float(args.grasp_azimuth_jitter_deg),
            "grasp_elevation_min_deg": float(args.grasp_elevation_min_deg),
            "grasp_elevation_max_deg": float(args.grasp_elevation_max_deg),
            "palm_direction_shadow_wrist": "local_-y",
            "palm_back_offset_m": float(args.palm_back_offset_m),
            "side_camera_azimuth_center_deg": float(args.side_camera_azimuth_center_deg),
            "side_camera_azimuth_jitter_deg": float(args.side_camera_azimuth_jitter_deg),
            "side_camera_elevation_min_deg": float(args.side_camera_elevation_min_deg),
            "side_camera_elevation_max_deg": float(args.side_camera_elevation_max_deg),
            "side_camera_distance_min_m": float(args.side_camera_distance_min_m),
            "side_camera_distance_max_m": float(args.side_camera_distance_max_m),
            "side_camera_target_jitter_m": float(args.side_camera_target_jitter_m),
            "side_camera_palm_max_angle_deg": float(args.side_camera_palm_max_angle_deg),
            "roll_jitter_deg": float(args.roll_jitter_deg),
            "seed": int(args.seed),
        },
        "contact_schema": {
            "target": "scene_point_to_gt_mano_full_mesh_surface_soft_heatmap_object_points_only",
            "frame": "randomized_side_camera_opencv_raw_meters",
            "background_semantics": "table/background points have zero contact target",
            "surface": "full_mano_mesh",
            "surface_sample_count": int(args.surface_sample_count),
            "target_formula": "exp(-(distance_m**2 / sigma_m**2)); zeroed when distance_m > d_max_m or point is not object",
            "sigma_m": float(args.contact_sigma_m),
            "d_max_m": float(args.contact_d_max_m),
            "binary_threshold_m": float(args.contact_binary_threshold_m),
        },
        "dexgraspnet_root": roots.repo_root.as_posix(),
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": str(args.mano_side),
        "num_samples": len(specs),
        "num_points": int(args.scene_num_points),
        "scene_num_points": int(args.scene_num_points),
        "object_num_points": int(args.object_num_points),
        "full_num_points": int(args.full_num_points),
        "normalization": normalizer.config(),
        "float_keys": list(FLOAT_KEYS_V5),
        "int_keys": list(INT_ARRAY_SHAPES),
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
        "mano_generation": {
            "landmark_fit_steps": int(args.landmark_fit_steps),
            "force_closure_steps": int(args.force_closure_steps),
            "skip_force_closure": bool(args.skip_force_closure),
            "cache_packed_root": None
            if args.mano_cache_packed_root is None
            else args.mano_cache_packed_root.resolve().as_posix(),
        },
        "num_workers": int(args.num_workers),
        "gpu_ids": _parse_gpu_ids(args.gpu_ids),
        "chunk_size": int(args.chunk_size),
        "batch_size": int(args.batch_size),
        "joint_names": list(JOINT_NAMES),
        "legacy_debug_array_frame": (
            "For v7 only, debug array names ending in _object use the placed gravity-aligned world frame "
            "to preserve the v5/v6 loader and visualization contract."
        ),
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
    roots: DexGraspNetRoots
    output_root: Path
    mano_asset_root: Path
    mano_side: str
    scene_num_points: int
    object_num_points: int
    full_num_points: int
    visibility_candidate_multiplier: int
    visibility_image_resolution: int
    wrist_axis: str
    wrist_camera_p: tuple[float, float, float]
    grasp_azimuth_center_rad: float
    grasp_azimuth_jitter_rad: float
    grasp_elevation_min_rad: float
    grasp_elevation_max_rad: float
    object_table_clearance_m: float
    palm_back_offset_m: float
    side_camera_azimuth_center_rad: float
    side_camera_azimuth_jitter_rad: float
    side_camera_elevation_min_rad: float
    side_camera_elevation_max_rad: float
    side_camera_distance_min_m: float
    side_camera_distance_max_m: float
    side_camera_target_jitter_m: float
    side_camera_palm_max_angle_rad: float
    camera_offset_min_m: float
    camera_offset_max_m: float
    camera_position_jitter_m: float
    view_jitter_rad: float
    roll_jitter_rad: float
    plane_size_min_m: float
    plane_size_max_m: float
    plane_offset_m: float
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
    mano_cache_packed_root: Path | None
    batch_size: int


@dataclass(frozen=True)
class BuildResult:
    job_index: int
    num_samples: int
    metadata_part_path: Path
    progress_path: Path


@dataclass(frozen=True)
class ManoCacheResult:
    mano_global_orient: np.ndarray
    mano_hand_pose: np.ndarray
    mano_betas: np.ndarray
    mano_root_translation: np.ndarray
    force_closure_error: float | None = None
    fit_error: float | None = None
    mano_mapping: dict[str, Any] | None = None


@dataclass(frozen=True)
class WristSceneView:
    object_T_camera: np.ndarray
    camera_T_object: np.ndarray
    object_T_wrist: np.ndarray
    wrist_T_camera: np.ndarray
    camera_origin_object: np.ndarray
    camera_forward_object: np.ndarray
    plane_center_object: np.ndarray
    plane_normal_object: np.ndarray
    plane_size_m: float
    camera_offset_m: float
    camera_position_jitter_object: np.ndarray
    view_jitter_rotvec: np.ndarray
    roll_jitter_rad: float


_WORKER_ARRAYS_CACHE: dict[Path, dict[str, np.memmap]] = {}
_WORKER_RETARGETER_CACHE: dict[tuple[Any, ...], ShadowHandToManoRetargeter] = {}
_WORKER_MANO_MODEL_CACHE: dict[tuple[Any, ...], ManoModel] = {}
_WORKER_SURFACE_SAMPLER_CACHE: dict[tuple[Any, ...], Any] = {}
_WORKER_MANO_CACHE_ARRAYS: dict[Path, dict[str, np.ndarray]] = {}
_WORKER_MANO_CACHE_INDEX: dict[Path, dict[tuple[str, int], int]] = {}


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
    scene_num_points: int,
    object_num_points: int,
    full_num_points: int,
) -> None:
    shapes = {
        "partial_points": (num_samples, scene_num_points, 3),
        "full_points": (num_samples, full_num_points, 3),
        "wrist_translation": (num_samples, 3),
        "mano_orient": (num_samples, 3),
        "grasp_pose": (num_samples, 6),
        "hand_pose": (num_samples, 45),
        "mano_betas": (num_samples, 10),
        "grasp_target": (num_samples, 51),
        "hand_target": (num_samples, 22),
        "scale": (num_samples,),
        "contact_target": (num_samples, scene_num_points),
        "contact_distance_m": (num_samples, scene_num_points),
        "contact_binary": (num_samples, scene_num_points),
        "scene_points_object": (num_samples, scene_num_points, 3),
        "object_partial_points_camera": (num_samples, object_num_points, 3),
        "full_points_object": (num_samples, full_num_points, 3),
        "object_T_camera": (num_samples, 4, 4),
        "camera_T_object": (num_samples, 4, 4),
        "object_T_wrist": (num_samples, 4, 4),
        "wrist_T_camera": (num_samples, 4, 4),
        "object_partial_center_camera": (num_samples, 3),
        "full_object_center_camera": (num_samples, 3),
        "camera_origin_object": (num_samples, 3),
        "camera_forward_object": (num_samples, 3),
        "plane_center_object": (num_samples, 3),
        "plane_normal_object": (num_samples, 3),
        "mano_global_orient_object": (num_samples, 3),
        "mano_root_translation_object": (num_samples, 3),
        "mano_wrist_translation_object": (num_samples, 3),
        "mano_pose_object": (num_samples, 48),
    }
    for key in FLOAT_KEYS_V5:
        array = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.float32,
            shape=shapes[key],
        )
        array.flush()
    for key, shape in INT_ARRAY_SHAPES.items():
        resolved = tuple(scene_num_points if dim == "scene_num_points" else dim for dim in shape)
        array = open_memmap(
            arrays_root / f"{key}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(num_samples, *resolved),
        )
        array.flush()


def _run_jobs(
    jobs: list[BuildJob],
    *,
    num_workers: int,
    gpu_ids: list[int],
    no_progress: bool,
) -> list[BuildResult]:
    total = sum(len(job.specs) for job in jobs)
    progress = tqdm(
        total=total,
        desc="samples",
        unit="sample",
        disable=bool(no_progress) or not sys.stderr.isatty(),
        dynamic_ncols=True,
        mininterval=1.0,
        leave=True,
    )
    results: list[BuildResult] = []
    progress_counts = {job.job_index: 0 for job in jobs}
    try:
        if num_workers == 1:
            _bind_gpu(gpu_ids[0] if gpu_ids else None)
            for job in jobs:
                result = _build_job_impl(
                    job,
                    progress_callback=lambda completed, job=job: _update_single_job_progress(
                        job=job,
                        completed=completed,
                        progress_counts=progress_counts,
                        progress=progress,
                    ),
                )
                results.append(result)
                _update_progress_from_files(
                    jobs=[job],
                    progress_counts=progress_counts,
                    progress=progress,
                    final_results=[result],
                )
            return results
        spawn_context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=spawn_context,
            initializer=_bind_gpu_for_worker,
            initargs=(gpu_ids,),
        ) as executor:
            future_to_job = {}
            pending = set()
            next_job_index = 0
            max_in_flight = max(1, int(num_workers) * 2)

            def submit_more() -> None:
                nonlocal next_job_index
                while len(pending) < max_in_flight and next_job_index < len(jobs):
                    job = jobs[next_job_index]
                    future = executor.submit(_build_job, job)
                    future_to_job[future] = job
                    pending.add(future)
                    next_job_index += 1

            submit_more()
            while pending:
                done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                _update_progress_from_files(
                    jobs=jobs,
                    progress_counts=progress_counts,
                    progress=progress,
                    final_results=[],
                )
                for future in done:
                    result = future.result()
                    results.append(result)
                    _update_progress_from_files(
                        jobs=[future_to_job[future]],
                        progress_counts=progress_counts,
                        progress=progress,
                        final_results=[result],
                    )
                submit_more()
    finally:
        progress.close()
    return results


def _update_progress_from_files(
    *,
    jobs: list[BuildJob],
    progress_counts: dict[int, int],
    progress: tqdm,
    final_results: list[BuildResult],
) -> None:
    final_by_job = {result.job_index: result for result in final_results}
    for job in jobs:
        previous = progress_counts.get(job.job_index, 0)
        if job.job_index in final_by_job:
            current = final_by_job[job.job_index].num_samples
        else:
            current = _read_job_progress(job)
        current = min(max(current, previous), len(job.specs))
        if current > previous:
            progress.update(current - previous)
            progress_counts[job.job_index] = current


def _read_job_progress(job: BuildJob) -> int:
    progress_path = _job_progress_path(job)
    try:
        text = progress_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return 0
    except OSError:
        return 0
    if not text:
        return 0
    try:
        return int(text)
    except ValueError:
        return 0


def _update_single_job_progress(
    *,
    job: BuildJob,
    completed: int,
    progress_counts: dict[int, int],
    progress: tqdm,
) -> None:
    previous = progress_counts.get(job.job_index, 0)
    current = min(max(int(completed), previous), len(job.specs))
    if current > previous:
        progress.update(current - previous)
        progress_counts[job.job_index] = current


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


class _WorkerOutputFilter:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def _build_job_impl(
    job: BuildJob,
    progress_callback: Callable[[int], None] | None = None,
) -> BuildResult:
    metadata_part_path = job.output_root / "metadata_parts" / f"part_{job.job_index:06d}.jsonl"
    progress_path = _job_progress_path(job)
    status_path = _job_status_path(job)
    metadata_part_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    _write_job_progress(progress_path, 0)
    _write_job_status(status_path, "initializing")

    arrays = _open_worker_arrays(job.output_root / "arrays")
    normalizer = GraspDataNormalizer(
        point_scale_m=1.0,
        wrist_translation_scale_m=1.0,
        mano_pose_scale_rad=1.0,
        hand_joint_scale_rad=float(np.pi),
    )
    retargeter = None if job.mano_cache_packed_root is not None else _get_worker_retargeter(job)
    mano_model = _get_worker_mano_model(job)
    surface_sampler = _get_worker_surface_sampler(job, mano_model)
    mano_cache_arrays = (
        _get_worker_mano_cache_arrays(job.mano_cache_packed_root)
        if job.mano_cache_packed_root is not None
        else None
    )
    _write_job_status(status_path, "running")
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    entries_cache: dict[Path, np.ndarray] = {}
    completed = 0
    with metadata_part_path.open("w", encoding="utf-8", buffering=1) as metadata_file:
        for start in range(0, len(job.specs), job.batch_size):
            batch_specs = job.specs[start : start + job.batch_size]
            _write_job_status(status_path, f"preparing {completed}/{len(job.specs)}")
            prepared = [
                _prepare_sample(
                    job=job,
                    spec=spec,
                    mesh_cache=mesh_cache,
                    entries_cache=entries_cache,
                )
                for spec in batch_specs
            ]
            if mano_cache_arrays is None:
                if retargeter is None:
                    raise RuntimeError("retargeter was not initialized")
                _write_job_status(status_path, f"retargeting_mano {completed}/{len(job.specs)}")
                mano_results = retargeter.retarget_samples([item["retarget_sample"] for item in prepared])
            else:
                _write_job_status(status_path, f"loading_cached_mano {completed}/{len(job.specs)}")
                mano_results = [
                    _load_cached_mano_result(mano_cache_arrays, item["spec"], job)
                    for item in prepared
                ]
            _write_job_status(status_path, f"writing {completed}/{len(job.specs)}")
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
                metadata_file.flush()
                completed += 1
                _write_job_progress(progress_path, completed)
                if progress_callback is not None:
                    progress_callback(completed)
    _write_job_status(status_path, f"done {completed}/{len(job.specs)}")
    for array in arrays.values():
        array.flush()
    return BuildResult(
        job_index=job.job_index,
        num_samples=len(job.specs),
        metadata_part_path=metadata_part_path,
        progress_path=progress_path,
    )


def _job_progress_path(job: BuildJob) -> Path:
    return job.output_root / "progress_parts" / f"part_{job.job_index:06d}.txt"


def _job_status_path(job: BuildJob) -> Path:
    return job.output_root / "progress_parts" / f"part_{job.job_index:06d}.status"


def _write_job_progress(progress_path: Path, completed: int) -> None:
    tmp_path = progress_path.with_suffix(".tmp")
    tmp_path.write_text(f"{int(completed)}\n", encoding="utf-8")
    tmp_path.replace(progress_path)


def _write_job_status(status_path: Path, text: str) -> None:
    tmp_path = status_path.with_suffix(".status.tmp")
    tmp_path.write_text(f"{text}\n", encoding="utf-8")
    tmp_path.replace(status_path)


def _open_worker_arrays(arrays_root: Path) -> dict[str, np.memmap]:
    resolved = arrays_root.resolve()
    cached = _WORKER_ARRAYS_CACHE.get(resolved)
    if cached is None:
        cached = _open_arrays(resolved)
        _WORKER_ARRAYS_CACHE[resolved] = cached
    return cached


def _get_worker_retargeter(job: BuildJob) -> ShadowHandToManoRetargeter:
    key = (
        job.mano_asset_root.resolve(),
        job.mano_side,
        job.roots.repo_root.resolve(),
        job.landmark_fit_steps,
        job.force_closure_steps,
        job.skip_force_closure,
        os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    cached = _WORKER_RETARGETER_CACHE.get(key)
    if cached is None:
        cached = ShadowHandToManoRetargeter(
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
        _WORKER_RETARGETER_CACHE[key] = cached
    return cached


def _get_worker_mano_cache_arrays(packed_root: Path) -> dict[str, np.ndarray]:
    resolved = packed_root.resolve()
    cached = _WORKER_MANO_CACHE_ARRAYS.get(resolved)
    if cached is not None:
        return cached
    arrays_root = resolved / "arrays"
    keys = (
        "mano_global_orient_object",
        "mano_pose_object",
        "mano_betas",
        "mano_root_translation_object",
        "grasp_index",
    )
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        path = arrays_root / f"{key}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing MANO cache array: {path}")
        arrays[key] = np.load(path, mmap_mode="r")
    _WORKER_MANO_CACHE_ARRAYS[resolved] = arrays
    return arrays


def _load_cached_mano_result(
    arrays: dict[str, np.ndarray],
    spec: SampleSpec,
    job: BuildJob,
) -> ManoCacheResult:
    index = _resolve_cached_mano_row(spec, job=job, arrays=arrays)
    cached_grasp_index = int(arrays["grasp_index"][index])
    if cached_grasp_index != int(spec.grasp_index):
        raise ValueError(
            "MANO cache sample order mismatch: "
            f"sample_index={index} object={spec.object_code} "
            f"expected grasp_index={spec.grasp_index}, got {cached_grasp_index}"
        )
    mano_pose = np.asarray(arrays["mano_pose_object"][index], dtype=np.float32)
    if mano_pose.shape != (48,):
        raise ValueError(f"cached mano_pose_object must have shape (48,), got {mano_pose.shape}")
    return ManoCacheResult(
        mano_global_orient=np.asarray(arrays["mano_global_orient_object"][index], dtype=np.float32),
        mano_hand_pose=mano_pose[3:].astype(np.float32, copy=True),
        mano_betas=np.asarray(arrays["mano_betas"][index], dtype=np.float32),
        mano_root_translation=np.asarray(arrays["mano_root_translation_object"][index], dtype=np.float32),
        force_closure_error=None,
        fit_error=None,
        mano_mapping=None,
    )


def _resolve_cached_mano_row(
    spec: SampleSpec,
    *,
    job: BuildJob,
    arrays: dict[str, np.ndarray],
) -> int:
    candidate = int(spec.sample_index)
    if candidate < int(arrays["grasp_index"].shape[0]):
        if int(arrays["grasp_index"][candidate]) == int(spec.grasp_index):
            return candidate
    key = (spec.object_code, int(spec.grasp_index))
    row = _cached_mano_index(job).get(key)
    if row is None:
        raise ValueError(
            "MANO cache does not contain requested grasp: "
            f"object={spec.object_code} grasp_index={spec.grasp_index}"
        )
    return int(row)


def _cached_mano_index(job: BuildJob) -> dict[tuple[str, int], int]:
    if job.mano_cache_packed_root is None:
        raise RuntimeError("MANO cache root is not configured")
    cache_root = job.mano_cache_packed_root.resolve()
    cached = _WORKER_MANO_CACHE_INDEX.get(cache_root)
    if cached is not None:
        return cached
    index: dict[tuple[str, int], int] = {}
    offset = 0
    for grasp_path in list_grasp_files(job.roots.grasp_root):
        object_code = grasp_path.stem
        count = int(len(load_grasp_entries(grasp_path)))
        for grasp_index in range(count):
            index[(object_code, grasp_index)] = offset + grasp_index
        offset += count
    _WORKER_MANO_CACHE_INDEX[cache_root] = index
    return index


def _get_worker_mano_model(job: BuildJob) -> ManoModel:
    device = "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    key = (job.mano_asset_root.resolve(), job.mano_side, device)
    cached = _WORKER_MANO_MODEL_CACHE.get(key)
    if cached is None:
        cached = ManoModel(
            ManoModelConfig(
                mano_root=job.mano_asset_root,
                mano_side=job.mano_side,
                device=device,
            )
        )
        _WORKER_MANO_MODEL_CACHE[key] = cached
    return cached


def _get_worker_surface_sampler(job: BuildJob, mano_model: ManoModel) -> "ManoSurfaceSampler":
    key = (job.mano_asset_root.resolve(), job.mano_side, job.surface_sample_count)
    cached = _WORKER_SURFACE_SAMPLER_CACHE.get(key)
    if cached is None:
        cached = ManoSurfaceSampler(
            faces=mano_model.faces,
            sample_count=job.surface_sample_count,
        )
        _WORKER_SURFACE_SAMPLER_CACHE[key] = cached
    return cached


def _open_arrays(arrays_root: Path) -> dict[str, np.memmap]:
    arrays: dict[str, np.memmap] = {}
    for key in FLOAT_KEYS_V5:
        arrays[key] = np.load(arrays_root / f"{key}.npy", mmap_mode="r+")
    for key in INT_ARRAY_SHAPES:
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
        num_points=max(1024, job.full_num_points),
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "probe"),
    )
    view, world_t_object = make_world_side_scene_view(
        wrist_translation=target.wrist_translation,
        wrist_rotation_matrix=target.wrist_rotation_matrix,
        object_points=probe_points,
        wrist_axis=job.wrist_axis,
        grasp_azimuth_center_rad=job.grasp_azimuth_center_rad,
        grasp_azimuth_jitter_rad=job.grasp_azimuth_jitter_rad,
        grasp_elevation_min_rad=job.grasp_elevation_min_rad,
        grasp_elevation_max_rad=job.grasp_elevation_max_rad,
        object_table_clearance_m=job.object_table_clearance_m,
        palm_back_offset_m=job.palm_back_offset_m,
        camera_azimuth_center_rad=job.side_camera_azimuth_center_rad,
        camera_azimuth_jitter_rad=job.side_camera_azimuth_jitter_rad,
        camera_elevation_min_rad=job.side_camera_elevation_min_rad,
        camera_elevation_max_rad=job.side_camera_elevation_max_rad,
        camera_distance_min_m=job.side_camera_distance_min_m,
        camera_distance_max_m=job.side_camera_distance_max_m,
        camera_target_jitter_m=job.side_camera_target_jitter_m,
        camera_palm_max_angle_rad=job.side_camera_palm_max_angle_rad,
        roll_jitter_rad=job.roll_jitter_rad,
        plane_size_min_m=job.plane_size_min_m,
        plane_size_max_m=job.plane_size_max_m,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "world_side_view"),
    )
    world_vertices = transform_points(
        world_t_object,
        np.asarray(vertices, dtype=np.float32) * np.float32(target.scale),
    )
    scene = sample_visible_scene_points(
        vertices=world_vertices,
        faces=faces,
        scale=1.0,
        view=view,
        num_points=job.scene_num_points,
        candidate_multiplier=job.visibility_candidate_multiplier,
        image_resolution=job.visibility_image_resolution,
        plane_size_m=view.plane_size_m,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "scene"),
    )
    object_partial_points_object = sample_visible_surface_points(
        world_vertices,
        faces,
        scale=1.0,
        view_origin_object=view.camera_origin_object,
        num_points=job.object_num_points,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "object_partial"),
    )
    full_points_object = sample_surface_points(
        world_vertices,
        faces,
        scale=1.0,
        num_points=job.full_num_points,
        seed=stable_seed(job.seed, spec.object_code, spec.grasp_index, "full"),
    )
    return {
        "spec": spec,
        "target": target,
        "view": view,
        "scene": scene,
        "object_partial_points_object": object_partial_points_object,
        "full_points_object": full_points_object,
        "world_T_object": world_t_object,
        "retarget_sample": {
            "partial_points_object": transform_points(
                invert_transform(world_t_object), object_partial_points_object
            ),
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
    view: WristSceneView = item["view"]
    scene: dict[str, np.ndarray] = item["scene"]
    index = int(spec.sample_index)
    camera_t_object = view.camera_T_object

    scene_points_object = np.asarray(scene["points_object"], dtype=np.float32)
    point_semantic = np.asarray(scene["semantic"], dtype=np.int64)
    scene_points_camera = transform_points(camera_t_object, scene_points_object)
    full_points_object = np.asarray(item["full_points_object"], dtype=np.float32)
    full_points_camera = transform_points(camera_t_object, full_points_object)
    object_partial_points_camera = transform_points(
        camera_t_object,
        np.asarray(item["object_partial_points_object"], dtype=np.float32),
    )
    object_partial_center_camera = _bbox_center(object_partial_points_camera)
    full_object_center_camera = _bbox_center(full_points_camera)

    world_t_object = np.asarray(item["world_T_object"], dtype=np.float32).reshape(4, 4)
    object_r_mano = Rotation.from_rotvec(
        np.asarray(mano_result.mano_global_orient, dtype=np.float32).reshape(3)
    )
    mano_global_orient_object = (
        Rotation.from_matrix(world_t_object[:3, :3]) * object_r_mano
    ).as_rotvec().astype(np.float32)
    mano_hand_pose = np.asarray(mano_result.mano_hand_pose, dtype=np.float32).reshape(45)
    mano_betas = np.asarray(mano_result.mano_betas, dtype=np.float32).reshape(10)
    source_mano_root_translation = np.asarray(
        mano_result.mano_root_translation, dtype=np.float32
    ).reshape(3)
    source_mano_output = mano_model.forward(
        global_orient=np.asarray(mano_result.mano_global_orient, dtype=np.float32).reshape(3),
        hand_pose=mano_hand_pose,
        betas=mano_betas,
        transl=source_mano_root_translation,
    )
    desired_mano_wrist_world = transform_points(
        world_t_object,
        np.asarray(source_mano_output["joints"][0, 0], dtype=np.float32).reshape(1, 3),
    ).reshape(3)
    mano_root_translation = transform_points(
        world_t_object,
        source_mano_root_translation.reshape(1, 3),
    ).reshape(3)
    mano_output = mano_model.forward(
        global_orient=mano_global_orient_object,
        hand_pose=mano_hand_pose,
        betas=mano_betas,
        transl=mano_root_translation,
    )
    mano_translation_correction = (
        desired_mano_wrist_world
        - np.asarray(mano_output["joints"][0, 0], dtype=np.float32).reshape(3)
    ).astype(np.float32)
    mano_root_translation = (mano_root_translation + mano_translation_correction).astype(np.float32)
    mano_output["vertices"] = (
        np.asarray(mano_output["vertices"], dtype=np.float32)
        + mano_translation_correction.reshape(1, 1, 3)
    )
    mano_output["joints"] = (
        np.asarray(mano_output["joints"], dtype=np.float32)
        + mano_translation_correction.reshape(1, 1, 3)
    )
    mano_wrist_translation_object = np.asarray(mano_output["joints"][0, 0], dtype=np.float32).reshape(3)
    wrist_translation_raw = transform_points(
        camera_t_object,
        mano_wrist_translation_object.reshape(1, 3),
    ).reshape(3)
    mano_orient_raw = _mano_global_orient_in_camera_frame(
        camera_t_object=camera_t_object,
        mano_global_orient_object=mano_global_orient_object,
    )
    grasp_pose_raw = np.concatenate([wrist_translation_raw, mano_orient_raw], axis=0).astype(np.float32)
    grasp_target_raw = np.concatenate([grasp_pose_raw, mano_hand_pose], axis=0).astype(np.float32)

    partial_points = normalizer.normalize_points(scene_points_camera)
    full_points = normalizer.normalize_points(full_points_camera)
    wrist_translation = normalizer.normalize_wrist_translation(wrist_translation_raw)
    mano_orient = normalizer.normalize_mano_pose(mano_orient_raw)
    grasp_pose = np.concatenate([wrist_translation, mano_orient], axis=0).astype(np.float32)
    hand_pose = normalizer.normalize_mano_pose(mano_hand_pose)
    grasp_target = np.concatenate([grasp_pose, hand_pose], axis=0).astype(np.float32)
    hand_target = normalizer.normalize_hand_target(target.hand_joint_positions)

    surface_points = surface_sampler.sample(
        transform_points(camera_t_object, mano_output["vertices"][0].astype(np.float32))
    )
    nearest = _nearest_distances(
        scene_points_camera,
        surface_points,
        point_chunk_size=job.distance_chunk_size,
    )
    object_mask = point_semantic == POINT_SEMANTIC_OBJECT
    contact_target = np.exp(-np.square(nearest) / float(job.contact_sigma_m * job.contact_sigma_m))
    contact_target = np.where(nearest <= float(job.contact_d_max_m), contact_target, 0.0)
    contact_target = np.where(object_mask, contact_target, 0.0)
    contact_binary = ((nearest <= float(job.contact_binary_threshold_m)) & object_mask).astype(np.float32)
    contact_distance = np.where(object_mask, nearest, np.float32(1.0)).astype(np.float32)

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
    arrays["contact_target"][index] = contact_target.astype(np.float32, copy=False)
    arrays["contact_distance_m"][index] = contact_distance
    arrays["contact_binary"][index] = contact_binary
    arrays["scene_points_object"][index] = scene_points_object
    arrays["object_partial_points_camera"][index] = object_partial_points_camera
    arrays["full_points_object"][index] = full_points_object
    arrays["object_T_camera"][index] = view.object_T_camera
    arrays["camera_T_object"][index] = view.camera_T_object
    arrays["object_T_wrist"][index] = view.object_T_wrist
    arrays["wrist_T_camera"][index] = view.wrist_T_camera
    arrays["object_partial_center_camera"][index] = object_partial_center_camera
    arrays["full_object_center_camera"][index] = full_object_center_camera
    arrays["camera_origin_object"][index] = view.camera_origin_object
    arrays["camera_forward_object"][index] = view.camera_forward_object
    arrays["plane_center_object"][index] = view.plane_center_object
    arrays["plane_normal_object"][index] = view.plane_normal_object
    arrays["mano_global_orient_object"][index] = mano_global_orient_object
    arrays["mano_root_translation_object"][index] = mano_root_translation
    arrays["mano_wrist_translation_object"][index] = mano_wrist_translation_object
    arrays["mano_pose_object"][index] = np.concatenate([mano_global_orient_object, mano_hand_pose], axis=0)
    arrays["grasp_index"][index] = int(spec.grasp_index)
    arrays["split_id"][index] = SPLIT_NAMES.index(job.split_by_object[spec.object_code])
    arrays["point_semantic"][index] = point_semantic

    object_ratio = float(np.mean(object_mask.astype(np.float32)))
    palm_direction_world = _normalize(-view.object_T_wrist[:3, 1])
    approach_direction_world = _axis_from_rotation(view.object_T_wrist[:3, :3], job.wrist_axis)
    object_center_world = np.asarray(item["full_points_object"], dtype=np.float32).mean(axis=0)
    if float(np.dot(approach_direction_world, object_center_world - view.object_T_wrist[:3, 3])) < 0.0:
        approach_direction_world = -approach_direction_world
    approach_direction_world = _normalize(approach_direction_world)
    camera_forward_to_object = _normalize(object_center_world - view.camera_origin_object)
    camera_palm_angle_deg = float(
        np.rad2deg(
            np.arccos(
                np.clip(np.dot(camera_forward_to_object, palm_direction_world), -1.0, 1.0)
            )
        )
    )
    return {
        "dataset_index": int(index),
        "object_code": spec.object_code,
        "grasp_index": int(spec.grasp_index),
        "mesh_path": spec.mesh_path.relative_to(job.roots.repo_root).as_posix(),
        "grasp_path": spec.grasp_path.relative_to(job.roots.repo_root).as_posix(),
        "split": job.split_by_object[spec.object_code],
        "scale": float(target.scale),
        "camera_offset_m": float(view.camera_offset_m),
        "camera_position_jitter_object": view.camera_position_jitter_object.astype(float).tolist(),
        "view_jitter_rotvec": view.view_jitter_rotvec.astype(float).tolist(),
        "roll_jitter_rad": float(view.roll_jitter_rad),
        "plane_size_m": float(view.plane_size_m),
        "world_T_dexgraspnet_object": world_t_object.astype(float).tolist(),
        "world_up": [0.0, 0.0, 1.0],
        "palm_direction_world": palm_direction_world.astype(float).tolist(),
        "approach_direction_world": approach_direction_world.astype(float).tolist(),
        "camera_palm_angle_deg": camera_palm_angle_deg,
        "object_point_ratio": object_ratio,
        "object_partial_center_camera": object_partial_center_camera.astype(float).tolist(),
        "full_object_center_camera": full_object_center_camera.astype(float).tolist(),
        "center_contract": "training/runtime translation normalization uses object_partial_center_camera only",
        "contact_max": float(np.max(contact_target)) if contact_target.size else 0.0,
        "contact_mean": float(np.mean(contact_target)) if contact_target.size else 0.0,
        "mano_source": "cached_object_frame_packed_v4"
        if job.mano_cache_packed_root is not None
        else "retargeted_from_raw_dexgraspnet",
        "source_v4_row_index": int(spec.sample_index)
        if job.mano_cache_packed_root is not None
        else None,
        "force_closure_error": mano_result.force_closure_error,
        "fit_error": mano_result.fit_error,
        "mano_mapping": mano_result.mano_mapping,
        "frame_contract": (
            "partial_points/full_points and grasp_target are in randomized external side-camera frame; "
            "partial_points include area-uniform visible object+plane scene points; "
            "debug arrays with an _object suffix contain gravity-aligned world-frame values in v7."
        ),
    }


def make_world_side_scene_view(
    *,
    wrist_translation: np.ndarray,
    wrist_rotation_matrix: np.ndarray,
    object_points: np.ndarray,
    wrist_axis: str,
    grasp_azimuth_center_rad: float,
    grasp_azimuth_jitter_rad: float,
    grasp_elevation_min_rad: float,
    grasp_elevation_max_rad: float,
    object_table_clearance_m: float,
    palm_back_offset_m: float,
    camera_azimuth_center_rad: float,
    camera_azimuth_jitter_rad: float,
    camera_elevation_min_rad: float,
    camera_elevation_max_rad: float,
    camera_distance_min_m: float,
    camera_distance_max_m: float,
    camera_target_jitter_m: float,
    camera_palm_max_angle_rad: float,
    roll_jitter_rad: float,
    plane_size_min_m: float,
    plane_size_max_m: float,
    seed: int,
) -> tuple[WristSceneView, np.ndarray]:
    wrist_translation = np.asarray(wrist_translation, dtype=np.float32).reshape(3)
    wrist_rotation = np.asarray(wrist_rotation_matrix, dtype=np.float32).reshape(3, 3)
    object_points = np.asarray(object_points, dtype=np.float32)
    object_center_source = object_points.mean(axis=0).astype(np.float32)
    source_approach = _axis_from_rotation(wrist_rotation, wrist_axis)
    # Shadow Hand's palm contact surface is on local -y. Together with the
    # approach axis this removes the otherwise unconstrained wrist roll.
    source_palm = -wrist_rotation[:, 1].astype(np.float32)
    to_object = object_center_source - wrist_translation
    if float(np.linalg.norm(to_object)) <= 1e-8:
        raise ValueError("wrist translation must not equal object center")
    if float(np.dot(source_approach, to_object)) < 0.0:
        source_approach = -source_approach
    source_approach = _normalize(source_approach)
    source_palm = source_palm - np.float32(np.dot(source_palm, source_approach)) * source_approach
    source_palm = _normalize(source_palm)

    rng = np.random.default_rng(seed)
    grasp_azimuth = float(
        grasp_azimuth_center_rad
        + rng.uniform(-grasp_azimuth_jitter_rad, grasp_azimuth_jitter_rad)
    )
    grasp_elevation = float(rng.uniform(grasp_elevation_min_rad, grasp_elevation_max_rad))
    target_approach = np.asarray(
        [
            np.cos(grasp_elevation) * np.cos(grasp_azimuth),
            np.cos(grasp_elevation) * np.sin(grasp_azimuth),
            np.sin(grasp_elevation),
        ],
        dtype=np.float32,
    )
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    target_palm = -world_up - np.float32(np.dot(-world_up, target_approach)) * target_approach
    target_palm = _normalize(target_palm)
    world_r_object = _align_approach_and_palm_frames(
        source_approach=source_approach,
        source_palm=source_palm,
        target_approach=target_approach,
        target_palm=target_palm,
    )
    rotated_object_points = object_points @ world_r_object.T
    rotated_wrist = wrist_translation @ world_r_object.T
    palm_back_point = rotated_wrist - target_palm * np.float32(palm_back_offset_m)
    palm_back_height = float(palm_back_point[2])
    lowest_scene_height = min(float(rotated_object_points[:, 2].min()), palm_back_height)
    translation = np.asarray(
        [
            -float(rotated_object_points[:, 0].mean()),
            -float(rotated_object_points[:, 1].mean()),
            float(object_table_clearance_m) - lowest_scene_height,
        ],
        dtype=np.float32,
    )
    world_t_object = np.eye(4, dtype=np.float32)
    world_t_object[:3, :3] = world_r_object
    world_t_object[:3, 3] = translation
    object_points_world = transform_points(world_t_object, object_points)
    object_center = object_points_world.mean(axis=0).astype(np.float32)

    plane_size = float(rng.uniform(plane_size_min_m, plane_size_max_m))
    target_jitter = rng.uniform(
        -float(camera_target_jitter_m),
        float(camera_target_jitter_m),
        size=3,
    ).astype(np.float32)
    target_jitter[2] *= np.float32(0.5)
    camera_target = (object_center + target_jitter).astype(np.float32)
    camera_azimuth = float(
        camera_azimuth_center_rad
        + rng.uniform(-camera_azimuth_jitter_rad, camera_azimuth_jitter_rad)
    )
    camera_elevation = float(rng.uniform(camera_elevation_min_rad, camera_elevation_max_rad))
    camera_distance = float(rng.uniform(camera_distance_min_m, camera_distance_max_m))
    camera_direction = np.asarray(
        [
            np.cos(camera_elevation) * np.cos(camera_azimuth),
            np.cos(camera_elevation) * np.sin(camera_azimuth),
            np.sin(camera_elevation),
        ],
        dtype=np.float32,
    )
    camera_direction = _constrain_direction_to_palm_hemisphere(
        camera_direction,
        palm_direction=-target_palm,
        max_angle_rad=camera_palm_max_angle_rad,
    )
    camera_origin = camera_target + np.float32(camera_distance) * camera_direction
    forward = _normalize(camera_target - camera_origin)
    right_axis = _normalize(np.cross(forward, world_up))
    up_axis = _normalize(np.cross(right_axis, forward))
    # OpenCV camera convention: +x right, +y down, +z forward.
    object_r_camera = np.stack([right_axis, -up_axis, forward], axis=1).astype(np.float32)

    roll = float(rng.uniform(-roll_jitter_rad, roll_jitter_rad))
    if roll_jitter_rad > 0.0:
        object_r_camera = (
            object_r_camera @ Rotation.from_rotvec([0.0, 0.0, roll]).as_matrix().astype(np.float32)
        ).astype(np.float32)
    forward = object_r_camera[:, 2].astype(np.float32)

    object_t_camera = np.eye(4, dtype=np.float32)
    object_t_camera[:3, :3] = object_r_camera
    object_t_camera[:3, 3] = camera_origin
    camera_t_object = invert_transform(object_t_camera)

    object_t_wrist = world_t_object @ _make_transform(wrist_rotation, wrist_translation)
    wrist_t_camera = invert_transform(object_t_wrist) @ object_t_camera

    plane_center = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    plane_normal = world_up
    view = WristSceneView(
        object_T_camera=object_t_camera.astype(np.float32),
        camera_T_object=camera_t_object.astype(np.float32),
        object_T_wrist=object_t_wrist.astype(np.float32),
        wrist_T_camera=wrist_t_camera.astype(np.float32),
        camera_origin_object=camera_origin.astype(np.float32),
        camera_forward_object=forward.astype(np.float32),
        plane_center_object=plane_center.astype(np.float32),
        plane_normal_object=plane_normal.astype(np.float32),
        plane_size_m=float(plane_size),
        camera_offset_m=float(camera_distance),
        camera_position_jitter_object=target_jitter.astype(np.float32),
        view_jitter_rotvec=np.asarray(
            [camera_azimuth, camera_elevation, grasp_elevation], dtype=np.float32
        ),
        roll_jitter_rad=float(roll),
    )
    return view, world_t_object


def sample_visible_scene_points(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    scale: float,
    view: WristSceneView,
    num_points: int,
    candidate_multiplier: int,
    image_resolution: int,
    plane_size_m: float,
    seed: int,
) -> dict[str, np.ndarray]:
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    object_triangles = np.asarray(vertices, dtype=np.float32)[np.asarray(faces, dtype=np.int64)] * np.float32(scale)
    object_triangles = _filter_degenerate_triangles(object_triangles)
    plane_triangles = _make_plane_triangles(
        center=view.plane_center_object,
        normal=view.plane_normal_object,
        y_hint=-view.object_T_camera[:3, 1],
        size_m=float(plane_size_m),
    )
    triangles = np.concatenate([object_triangles, plane_triangles], axis=0).astype(np.float32)
    semantics = np.concatenate(
        [
            np.full((object_triangles.shape[0],), POINT_SEMANTIC_OBJECT, dtype=np.int64),
            np.full((plane_triangles.shape[0],), POINT_SEMANTIC_TABLE, dtype=np.int64),
        ],
        axis=0,
    )
    normals = _triangle_normals(triangles)
    centroids = triangles.mean(axis=1)
    to_view = view.camera_origin_object[None, :] - centroids
    visible = np.einsum("ij,ij->i", normals, to_view) > 0.0
    if not np.any(visible):
        raise ValueError("no scene faces are visible from the virtual wrist camera")
    triangles = triangles[visible]
    semantics = semantics[visible]
    areas = _triangle_areas(triangles)
    if not np.all(np.isfinite(areas)) or float(areas.sum()) <= 0.0:
        raise ValueError("visible scene surface area must be positive")
    rng = np.random.default_rng(seed)
    candidate_count = max(
        int(num_points) * max(1, int(candidate_multiplier)),
        int(image_resolution) * int(image_resolution) // 2,
    )
    face_indices = rng.choice(len(triangles), size=candidate_count, p=areas / areas.sum())
    candidate_points = _sample_selected_triangles(triangles[face_indices], rng)
    candidate_semantics = semantics[face_indices]
    visible_points, visible_semantics = _hidden_surface_remove_scene(
        candidate_points,
        candidate_semantics,
        view_origin=view.camera_origin_object,
        forward=view.object_T_camera[:3, 2],
        up=-view.object_T_camera[:3, 1],
        image_resolution=int(image_resolution),
    )
    if visible_points.shape[0] == 0:
        raise ValueError("hidden-surface removal removed all visible scene candidates")
    selected = rng.choice(
        visible_points.shape[0],
        size=int(num_points),
        replace=visible_points.shape[0] < int(num_points),
    )
    return {
        "points_object": visible_points[selected].astype(np.float32),
        "semantic": visible_semantics[selected].astype(np.int64),
    }


def _make_plane_triangles(
    *,
    center: np.ndarray,
    normal: np.ndarray,
    y_hint: np.ndarray,
    size_m: float,
) -> np.ndarray:
    normal = _normalize(normal)
    y_axis = np.asarray(y_hint, dtype=np.float32).reshape(3)
    y_axis = y_axis - float(np.dot(y_axis, normal)) * normal
    if float(np.linalg.norm(y_axis)) <= 1e-8:
        y_axis = _orthogonal_axis(normal)
    y_axis = _normalize(y_axis)
    z_axis = _normalize(np.cross(normal, y_axis))
    half = np.float32(size_m * 0.5)
    center = np.asarray(center, dtype=np.float32).reshape(3)
    corners = np.stack(
        [
            center - half * y_axis - half * z_axis,
            center + half * y_axis - half * z_axis,
            center + half * y_axis + half * z_axis,
            center - half * y_axis + half * z_axis,
        ],
        axis=0,
    )
    return np.stack(
        [
            corners[[0, 1, 2]],
            corners[[0, 2, 3]],
        ],
        axis=0,
    ).astype(np.float32)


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
    del point_chunk_size
    points = np.asarray(points, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if targets.ndim != 2 or targets.shape[1] != 3 or targets.shape[0] == 0:
        raise ValueError(f"targets must have shape (M, 3) with M > 0, got {targets.shape}")
    distances, _ = cKDTree(targets).query(points, k=1, workers=1)
    return np.asarray(distances, dtype=np.float32)


def _bbox_center(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return ((points.min(axis=0) + points.max(axis=0)) * np.float32(0.5)).astype(np.float32)


def _mano_global_orient_in_camera_frame(
    *,
    camera_t_object: np.ndarray,
    mano_global_orient_object: np.ndarray,
) -> np.ndarray:
    camera_r_object = Rotation.from_matrix(camera_t_object[:3, :3])
    object_r_mano = Rotation.from_rotvec(np.asarray(mano_global_orient_object, dtype=np.float32).reshape(3))
    return (camera_r_object * object_r_mano).as_rotvec().astype(np.float32)


def _sample_selected_triangles(triangles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    num_points = int(triangles.shape[0])
    u = rng.random(num_points, dtype=np.float32)
    v = rng.random(num_points, dtype=np.float32)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    return (
        triangles[:, 0]
        + u[:, None] * (triangles[:, 1] - triangles[:, 0])
        + v[:, None] * (triangles[:, 2] - triangles[:, 0])
    ).astype(np.float32)


def _hidden_surface_remove_scene(
    points: np.ndarray,
    semantics: np.ndarray,
    *,
    view_origin: np.ndarray,
    forward: np.ndarray,
    up: np.ndarray,
    image_resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float32)
    semantics = np.asarray(semantics, dtype=np.int64)
    view_origin = np.asarray(view_origin, dtype=np.float32).reshape(3)
    forward = _normalize(forward)
    up = _normalize(up)
    right = _normalize(np.cross(forward, up))
    up = _normalize(np.cross(right, forward))
    relative = points - view_origin[None, :]
    depth = relative @ forward
    in_front = depth > 0.0
    if not np.any(in_front):
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64)
    points = points[in_front]
    semantics = semantics[in_front]
    relative = relative[in_front]
    depth = depth[in_front]
    x = relative @ right
    y = relative @ up
    xy = np.stack([x, y], axis=1)
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = xy_max - xy_min
    valid_axes = span > 1e-8
    if not np.any(valid_axes):
        nearest = int(np.argmin(depth))
        return points[nearest : nearest + 1], semantics[nearest : nearest + 1]
    span = np.where(valid_axes, span, 1.0).astype(np.float32)
    normalized = (xy - xy_min[None, :]) / span[None, :]
    pixel = np.floor(normalized * np.float32(image_resolution - 1)).astype(np.int64)
    pixel = np.clip(pixel, 0, image_resolution - 1)
    linear_pixel = pixel[:, 1] * image_resolution + pixel[:, 0]
    order = np.lexsort((depth, linear_pixel))
    sorted_pixels = linear_pixel[order]
    first_in_pixel = np.concatenate(
        [np.asarray([True]), sorted_pixels[1:] != sorted_pixels[:-1]],
        axis=0,
    )
    visible_indices = order[first_in_pixel]
    return points[visible_indices].astype(np.float32), semantics[visible_indices].astype(np.int64)


def _triangle_normals(triangles: np.ndarray) -> np.ndarray:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12)
    output = np.zeros_like(normals, dtype=np.float32)
    output[valid] = normals[valid] / norms[valid, None]
    return output.astype(np.float32)


def _triangle_areas(triangles: np.ndarray) -> np.ndarray:
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return (0.5 * np.linalg.norm(cross, axis=1)).astype(np.float64)


def _filter_degenerate_triangles(triangles: np.ndarray, *, area_eps: float = 1e-12) -> np.ndarray:
    areas = _triangle_areas(triangles)
    valid = np.isfinite(areas) & (areas > area_eps)
    if not np.any(valid):
        raise ValueError("mesh contains no non-degenerate triangles")
    return triangles[valid].astype(np.float32)


def _axis_from_rotation(rotation: np.ndarray, axis: str) -> np.ndarray:
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    return np.asarray(rotation, dtype=np.float32).reshape(3, 3)[:, axis_index].astype(np.float32)


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return (vector / np.float32(norm)).astype(np.float32)


def _rotation_between_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = _normalize(source)
    target = _normalize(target)
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm <= 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float32)
        axis = _orthogonal_axis(source)
        return Rotation.from_rotvec(axis * np.float32(np.pi)).as_matrix().astype(np.float32)
    axis = cross / np.float32(cross_norm)
    angle = float(np.arctan2(cross_norm, dot))
    return Rotation.from_rotvec(axis * np.float32(angle)).as_matrix().astype(np.float32)


def _align_approach_and_palm_frames(
    *,
    source_approach: np.ndarray,
    source_palm: np.ndarray,
    target_approach: np.ndarray,
    target_palm: np.ndarray,
) -> np.ndarray:
    source_approach = _normalize(source_approach)
    source_palm = _normalize(
        source_palm - np.float32(np.dot(source_palm, source_approach)) * source_approach
    )
    target_approach = _normalize(target_approach)
    target_palm = _normalize(
        target_palm - np.float32(np.dot(target_palm, target_approach)) * target_approach
    )
    source_side = _normalize(np.cross(source_palm, source_approach))
    target_side = _normalize(np.cross(target_palm, target_approach))
    source_frame = np.stack([source_side, source_palm, source_approach], axis=1)
    target_frame = np.stack([target_side, target_palm, target_approach], axis=1)
    return (target_frame @ source_frame.T).astype(np.float32)


def _constrain_direction_to_palm_hemisphere(
    direction: np.ndarray,
    *,
    palm_direction: np.ndarray,
    max_angle_rad: float,
) -> np.ndarray:
    direction = _normalize(direction)
    palm_direction = _normalize(palm_direction)
    minimum_dot = float(np.cos(max_angle_rad))
    palm_dot = float(np.clip(np.dot(direction, palm_direction), -1.0, 1.0))
    if palm_dot >= minimum_dot:
        return direction
    tangent = direction - np.float32(palm_dot) * palm_direction
    if float(np.linalg.norm(tangent)) <= 1e-8:
        tangent = _orthogonal_axis(palm_direction)
    tangent = _normalize(tangent)
    constrained = (
        np.float32(minimum_dot) * palm_direction
        + np.float32(np.sin(max_angle_rad)) * tangent
    )
    return _normalize(constrained)


def _make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float32).reshape(3)
    return transform


def _orthogonal_axis(axis: np.ndarray) -> np.ndarray:
    axis = _normalize(axis)
    candidates = np.eye(3, dtype=np.float32)
    dots = np.abs(candidates @ axis)
    hint = candidates[int(np.argmin(dots))]
    return _normalize(np.cross(hint, axis))


def _fractional(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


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
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as output:
        for result in sorted(results, key=lambda item: item.job_index):
            with result.metadata_part_path.open("r", encoding="utf-8") as part:
                shutil.copyfileobj(part, output)
    shutil.rmtree(metadata_path.parent / "metadata_parts")
    progress_parts = metadata_path.parent / "progress_parts"
    if progress_parts.exists():
        shutil.rmtree(progress_parts)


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
    return {
        object_code: "val" if object_code in val_objects else "train"
        for object_code in object_codes
    }


def _parse_gpu_ids(text: str | None) -> list[int]:
    if text is None or str(text).strip() == "":
        return []
    return [int(part) for part in str(text).split(",") if part.strip() != ""]


def _validate_args(args: argparse.Namespace, roots: DexGraspNetRoots) -> None:
    if not roots.grasp_root.is_dir() or not roots.mesh_root.is_dir():
        raise FileNotFoundError(f"invalid DexGraspNet root: {roots.repo_root}")
    for name in (
        "scene_num_points",
        "object_num_points",
        "full_num_points",
        "visibility_candidate_multiplier",
        "visibility_image_resolution",
        "surface_sample_count",
        "chunk_size",
        "batch_size",
        "distance_chunk_size",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.camera_offset_min_m < 0.0 or args.camera_offset_max_m < args.camera_offset_min_m:
        raise ValueError("camera offset range must be non-negative and ordered")
    if args.camera_position_jitter_m < 0.0:
        raise ValueError("--camera-position-jitter-m must be non-negative")
    if args.plane_size_min_m <= 0.0 or args.plane_size_max_m < args.plane_size_min_m:
        raise ValueError("plane size range must be positive and ordered")
    if args.plane_offset_m < 0.0:
        raise ValueError("plane offset must be non-negative")
    if args.grasp_azimuth_jitter_deg < 0.0:
        raise ValueError("--grasp-azimuth-jitter-deg must be non-negative")
    if args.grasp_elevation_max_deg < args.grasp_elevation_min_deg:
        raise ValueError("grasp elevation range must be ordered")
    if args.object_table_clearance_m < 0.0:
        raise ValueError("--object-table-clearance-m must be non-negative")
    if args.palm_back_offset_m < 0.0:
        raise ValueError("--palm-back-offset-m must be non-negative")
    if args.side_camera_azimuth_jitter_deg < 0.0:
        raise ValueError("--side-camera-azimuth-jitter-deg must be non-negative")
    if args.side_camera_elevation_max_deg < args.side_camera_elevation_min_deg:
        raise ValueError("side camera elevation range must be ordered")
    if (
        args.side_camera_distance_min_m <= 0.0
        or args.side_camera_distance_max_m < args.side_camera_distance_min_m
    ):
        raise ValueError("side camera distance range must be positive and ordered")
    if args.side_camera_target_jitter_m < 0.0:
        raise ValueError("--side-camera-target-jitter-m must be non-negative")
    if not (0.0 < args.side_camera_palm_max_angle_deg < 90.0):
        raise ValueError("--side-camera-palm-max-angle-deg must be in (0, 90)")
    if args.contact_sigma_m <= 0.0 or args.contact_d_max_m <= 0.0 or args.contact_binary_threshold_m <= 0.0:
        raise ValueError("contact distance parameters must be positive")
    if not (0.0 < float(args.val_object_ratio) < 1.0):
        raise ValueError("--val-object-ratio must be in (0, 1)")
    if args.mano_cache_packed_root is not None:
        cache_root = Path(args.mano_cache_packed_root)
        if not cache_root.is_dir():
            raise FileNotFoundError(f"--mano-cache-packed-root does not exist: {cache_root}")
        arrays_root = cache_root / "arrays"
        for key in (
            "mano_global_orient_object",
            "mano_pose_object",
            "mano_betas",
            "mano_root_translation_object",
            "grasp_index",
        ):
            path = arrays_root / f"{key}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"missing MANO cache array: {path}")


def _validate_mano_cache_coverage(
    cache_root: Path | None,
    specs: list[SampleSpec],
) -> None:
    if cache_root is None:
        return
    cache_root = Path(cache_root)
    grasp_index_array = np.load(cache_root / "arrays" / "grasp_index.npy", mmap_mode="r")
    max_sample_index = max(int(spec.sample_index) for spec in specs)
    if max_sample_index >= int(grasp_index_array.shape[0]):
        raise ValueError(
            "--mano-cache-packed-root has too few rows for selected samples: "
            f"rows={grasp_index_array.shape[0]}, max_sample_index={max_sample_index}"
        )
def _resolve_point_count_args(args: argparse.Namespace) -> None:
    alias = args.num_points
    if alias is not None:
        if args.scene_num_points == DEFAULT_SCENE_NUM_POINTS:
            args.scene_num_points = int(alias)
        if args.object_num_points == DEFAULT_OBJECT_NUM_POINTS:
            args.object_num_points = int(alias)


def _validate_smoke_output(output_root: Path) -> dict[str, Any]:
    output_root = Path(output_root)
    dataset_meta = json.loads((output_root / "dataset.json").read_text(encoding="utf-8"))
    point_scale_m = float(dataset_meta["normalization"]["point_scale_m"])
    arrays_root = output_root / "arrays"
    partial = np.load(arrays_root / "partial_points.npy", mmap_mode="r")
    object_partial = np.load(arrays_root / "object_partial_points_camera.npy", mmap_mode="r")
    full = np.load(arrays_root / "full_points.npy", mmap_mode="r")
    contact = np.load(arrays_root / "contact_target.npy", mmap_mode="r")
    semantic = np.load(arrays_root / "point_semantic.npy", mmap_mode="r")
    scene_world = np.load(arrays_root / "scene_points_object.npy", mmap_mode="r")
    world_t_wrist = np.load(arrays_root / "object_T_wrist.npy", mmap_mode="r")
    if partial.ndim != 3 or partial.shape[-1] != 3:
        raise ValueError(f"partial_points shape is invalid: {partial.shape}")
    if object_partial.ndim != 3 or object_partial.shape[-1] != 3:
        raise ValueError(f"object_partial_points_camera shape is invalid: {object_partial.shape}")
    if full.ndim != 3 or full.shape[-1] != 3:
        raise ValueError(f"full_points shape is invalid: {full.shape}")
    if contact.shape != partial.shape[:2]:
        raise ValueError("contact_target shape does not match partial_points")
    if semantic.shape != partial.shape[:2]:
        raise ValueError("point_semantic shape does not match partial_points")
    raw = np.asarray(partial[:]) * np.float32(point_scale_m)
    object_raw = np.asarray(object_partial[:]) * np.float32(point_scale_m)
    full_raw = np.asarray(full[:]) * np.float32(point_scale_m)
    norms = np.linalg.norm(raw.reshape(-1, 3), axis=1)
    object_norms = np.linalg.norm(object_raw.reshape(-1, 3), axis=1)
    full_norms = np.linalg.norm(full_raw.reshape(-1, 3), axis=1)
    object_ratio = np.mean(np.asarray(semantic[:]) == POINT_SEMANTIC_OBJECT, axis=1)
    object_unique_ratio = np.asarray(
        [
            np.unique(np.round(points, decimals=6), axis=0).shape[0] / max(points.shape[0], 1)
            for points in object_raw
        ],
        dtype=np.float32,
    )
    palm_directions = -np.asarray(world_t_wrist[:, :3, 1], dtype=np.float32)
    palm_down_dot = palm_directions[:, 2] * np.float32(-1.0)
    table_mask = np.asarray(semantic[:]) == POINT_SEMANTIC_TABLE
    table_z = np.asarray(scene_world[:])[..., 2][table_mask]
    metadata_rows = [
        json.loads(line)
        for line in (output_root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    camera_palm_angles = np.asarray(
        [float(row["camera_palm_angle_deg"]) for row in metadata_rows], dtype=np.float32
    )
    if np.any(palm_down_dot <= 0.0):
        raise ValueError("smoke validation found a palm that does not face downward")
    if np.any(camera_palm_angles >= 90.0):
        raise ValueError("smoke validation found a non-acute camera-forward/palm angle")
    if table_z.size == 0 or float(np.max(np.abs(table_z))) > 1e-6:
        raise ValueError("smoke validation table points are not on world z=0")
    summary = {
        "sample_count": int(partial.shape[0]),
        "partial_shape": list(partial.shape),
        "object_partial_shape": list(object_partial.shape),
        "full_shape": list(full.shape),
        "raw_norm_mean_m": float(norms.mean()),
        "raw_norm_max_m": float(norms.max()),
        "object_partial_raw_norm_mean_m": float(object_norms.mean()),
        "object_partial_raw_norm_max_m": float(object_norms.max()),
        "full_raw_norm_mean_m": float(full_norms.mean()),
        "full_raw_norm_max_m": float(full_norms.max()),
        "contact_max": float(np.max(contact[:])),
        "contact_mean": float(np.mean(contact[:])),
        "object_ratio_mean": float(object_ratio.mean()),
        "object_ratio_min": float(object_ratio.min()),
        "object_ratio_max": float(object_ratio.max()),
        "object_partial_unique_ratio_mean": float(object_unique_ratio.mean()),
        "object_partial_unique_ratio_min": float(object_unique_ratio.min()),
        "object_partial_unique_ratio_max": float(object_unique_ratio.max()),
        "palm_down_dot_min": float(palm_down_dot.min()),
        "camera_palm_angle_deg_min": float(camera_palm_angles.min()),
        "camera_palm_angle_deg_max": float(camera_palm_angles.max()),
        "table_z_abs_max_m": float(np.max(np.abs(table_z))),
    }
    write_json(Path(output_root) / "smoke_validation.json", summary)
    return summary


if __name__ == "__main__":
    main()
