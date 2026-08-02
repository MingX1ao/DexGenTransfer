from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import trimesh
from numpy.lib.format import open_memmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from anygrasp_sapien.perception.rollout_points import (
    capture_initial_world_pointclouds,
    set_world_camera_pose,
)
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env
from grasp_generator.datasets.dexgraspnet import (
    DexGraspNetRoots,
    dexgraspnet_up_alignment,
    list_grasp_files,
    load_grasp_entries,
    load_obj_mesh,
    mesh_path_for_object,
    parse_grasp_entry,
    sample_surface_points,
    stable_seed,
)
from grasp_generator.mano_data_generation.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.retargeting.mano_model import create_mano_model_quietly


FORMAT = "grasp_generator_dexgraspnet_robodex_world_views_packed_v1"
GRAB_FORMAT = "grasp_generator_grab_robodex_world_views_packed_v1"
POINT_SEMANTIC_OBJECT = 1
POINT_VIEWS = ("fused",)
UNSTORED_POINT_VIEWS = ("top", "side")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build world-frame RoboDex point-cloud view shards."
    )
    parser.add_argument(
        "--source-dataset",
        choices=("dexgraspnet", "grab"),
        default="dexgraspnet",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet")
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument(
        "--grab-dataset-root",
        type=Path,
        default=Path("outputs/grasp_generator/grab_mano_approach_v6"),
    )
    parser.add_argument(
        "--grab-root", type=Path, default=Path("data/githubRepo/GRAB")
    )
    parser.add_argument(
        "--approach-yaw-deg",
        type=float,
        default=None,
        help=(
            "Optional fixed world-Z rotation applied to both the object and "
            "hand. By default the hand approach is aligned into the configured "
            "RoboDex-world cone."
        ),
    )
    parser.add_argument(
        "--wrist-axis",
        choices=("x", "y", "z"),
        default="z",
        help="Shadow Hand local axis that points along the grasp approach.",
    )
    parser.add_argument(
        "--approach-frame-offset",
        type=int,
        default=10,
        help="Frames before grasp used to estimate the horizontal wrist approach.",
    )
    parser.add_argument(
        "--approach-azimuth-center-deg",
        type=float,
        default=45.0,
        help="Azimuth of the RoboDex-world approach-cone axis.",
    )
    parser.add_argument(
        "--approach-cone-elevation-deg",
        type=float,
        default=0.0,
        help="Elevation of the RoboDex-world approach-cone axis.",
    )
    parser.add_argument(
        "--approach-cone-half-angle-deg",
        "--approach-azimuth-half-range-deg",
        dest="approach_cone_half_angle_deg",
        type=float,
        default=15.0,
        help=(
            "Half-angle of the solid approach cone. The old "
            "--approach-azimuth-half-range-deg spelling remains an alias."
        ),
    )
    parser.add_argument(
        "--min-approach-xy-m",
        type=float,
        default=5e-4,
        help="Minimum norm used to reject a degenerate approach estimate.",
    )
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-landmark-fit-steps", type=int, default=100)
    parser.add_argument("--mano-retarget-batch-size", type=int, default=128)
    parser.add_argument("--val-object-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--robot-uid", default="panda_dual_shadow_hand_trapezoid_base")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--num-objects",
        type=int,
        default=None,
        help="Randomly select this many distinct objects before sharding.",
    )
    parser.add_argument(
        "--grasps-per-object",
        type=int,
        default=None,
        help="Randomly select this many grasps per selected object.",
    )
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--object-num-points", type=int, default=2048)
    parser.add_argument("--full-num-points", type=int, default=2048)
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--camera-width", type=int, default=224)
    parser.add_argument("--camera-height", type=int, default=224)
    parser.add_argument("--min-depth-m", type=float, default=0.4)
    parser.add_argument("--max-depth-m", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--flush-every", type=int, default=32)
    parser.add_argument("--side-eye-x-range", type=float, nargs=2, default=(0.25, 0.35))
    parser.add_argument("--side-eye-y-range", type=float, nargs=2, default=(-0.55, -0.45))
    parser.add_argument("--side-eye-z-range", type=float, nargs=2, default=(0.25, 0.35))
    parser.add_argument("--side-target-x-range", type=float, nargs=2, default=(-0.06, 0.06))
    parser.add_argument("--side-target-y-range", type=float, nargs=2, default=(-0.06, 0.06))
    parser.add_argument("--side-target-z-range", type=float, nargs=2, default=(0.00, 0.06))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_selection_args(args)
    if args.shard_id is None:
        launch_workers(args)
    else:
        if args.source_dataset == "grab":
            build_grab_shard(args)
        else:
            build_dexgraspnet_shard(args)


def launch_workers(args: argparse.Namespace) -> None:
    gpu_ids = [int(value) for value in args.gpu_ids.split(",") if value.strip()]
    shard_count = int(args.num_shards or len(gpu_ids))
    if shard_count != len(gpu_ids):
        raise ValueError("--num-shards must equal the number of --gpu-ids")
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    command_base = [sys.executable, str(Path(__file__).resolve())]
    forwarded = _forwarded_args(args)
    processes = []
    for shard_id, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        command = command_base + forwarded + [
            "--shard-id",
            str(shard_id),
            "--shard-count",
            str(shard_count),
        ]
        log_path = output_root / f"worker_{shard_id:03d}.log"
        log = log_path.open("w", encoding="utf-8")
        processes.append((subprocess.Popen(command, env=env, stdout=log), log))
    failed = []
    for shard_id, (process, log) in enumerate(processes):
        return_code = process.wait()
        log.close()
        if return_code:
            failed.append((shard_id, return_code))
    if failed:
        raise RuntimeError(f"dataset workers failed: {failed}")
    write_dataset_manifest(args, shard_count)


def build_dexgraspnet_shard(args: argparse.Namespace) -> None:
    if args.shard_count is None or not 0 <= args.shard_id < args.shard_count:
        raise ValueError("valid --shard-id and --shard-count are required")
    if args.flush_every <= 0:
        raise ValueError("--flush-every must be positive")
    if args.mano_landmark_fit_steps <= 0:
        raise ValueError("--mano-landmark-fit-steps must be positive")
    if args.mano_retarget_batch_size <= 0:
        raise ValueError("--mano-retarget-batch-size must be positive")
    if (
        args.contact_sigma_m <= 0.0
        or args.contact_d_max_m <= 0.0
        or args.contact_binary_threshold_m <= 0.0
    ):
        raise ValueError("contact distance parameters must be positive")
    _validate_approach_args(args)
    roots = DexGraspNetRoots(args.dexgraspnet_root.expanduser().resolve())
    add_robodex_to_path(args.robodex_root)
    specs, object_codes = _load_specs(args, roots)
    specs = [spec for spec in specs if spec[1] % args.shard_count == args.shard_id]
    shard_root = args.output_root.expanduser().resolve() / "shards" / f"shard_{args.shard_id:03d}"
    complete = shard_root / "complete.json"
    if complete.is_file() and not args.overwrite:
        return
    if shard_root.exists() and not args.overwrite:
        raise FileExistsError(f"incomplete shard exists; pass --overwrite: {shard_root}")
    shard_root.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        _remove_unstored_view_arrays(shard_root / "arrays")
    arrays = _create_arrays(shard_root / "arrays", len(specs), args)
    if args.dry_run:
        _flush_arrays(arrays)
        shard_metadata = {
            "format": FORMAT,
            "shard_id": args.shard_id,
            "num_samples": len(specs),
            "dry_run": True,
        }
        complete.write_text(json.dumps(shard_metadata, indent=2) + "\n")
        (shard_root / "dataset.json").write_text(
            json.dumps(shard_metadata, indent=2) + "\n"
        )
        (shard_root / "metadata.jsonl").touch()
        return
    split_by_object = _make_object_splits(
        object_codes,
        val_object_ratio=float(args.val_object_ratio),
        seed=int(args.split_seed),
    )
    mano_model = ManoModel(ManoModelConfig(mano_root=args.mano_root, device="cpu"))
    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root,
            dexgraspnet_root=roots.repo_root,
            device="auto",
            landmark_fit_steps=args.mano_landmark_fit_steps,
            skip_force_closure=True,
        )
    )
    env = None
    env_key = None
    entries_cache = {}
    mesh_cache = {}
    metadata_path = shard_root / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8", buffering=1) as metadata_file:
        progress = tqdm(
            total=len(specs),
            disable=args.no_progress,
            desc=f"DexGraspNet views shard {args.shard_id}",
            position=args.shard_id,
            unit="sample",
            dynamic_ncols=True,
        )
        batch_size = int(args.mano_retarget_batch_size)
        for batch_start in range(0, len(specs), batch_size):
            batch_specs = specs[batch_start : batch_start + batch_size]
            prepared = []
            for spec in batch_specs:
                filter_row, object_index, grasp_index, source_index = spec
                object_code = object_codes[object_index]
                entries = entries_cache.setdefault(
                    object_code,
                    load_grasp_entries(roots.grasp_root / f"{object_code}.npy"),
                )
                target = parse_grasp_entry(
                    object_code, grasp_index, entries[grasp_index]
                )
                prepared.append((spec, object_code, target))
            mano_results = _retarget_batch(
                retargeter,
                [target for _, _, target in prepared],
            )
            for batch_offset, ((spec, object_code, target), mano_result) in enumerate(
                zip(prepared, mano_results, strict=True)
            ):
                local_index = batch_start + batch_offset
                filter_row, object_index, grasp_index, source_index = spec
                key = (object_code, float(target.scale))
                fit_error = (
                    {} if isinstance(mano_result, Exception) else mano_result.fit_error
                )
                try:
                    if isinstance(mano_result, Exception):
                        raise mano_result
                    if key != env_key:
                        if env is not None:
                            env.close()
                        env = _make_env(args, roots, target)
                        env_key = key
                    env.reset(seed=stable_seed(args.seed, object_code, grasp_index, "episode"))
                    mesh = mesh_cache.setdefault(
                        object_code,
                        load_obj_mesh(mesh_path_for_object(roots.mesh_root, object_code)),
                    )
                    scene = _prepare_dexgraspnet_scene(
                        target,
                        mesh[0],
                        sample_id=f"{object_code}:{grasp_index}",
                        seed=int(args.seed),
                        fixed_yaw_degrees=args.approach_yaw_deg,
                        approach_azimuth_center_degrees=float(
                            args.approach_azimuth_center_deg
                        ),
                        approach_cone_elevation_degrees=float(
                            args.approach_cone_elevation_deg
                        ),
                        approach_cone_half_angle_degrees=float(
                            args.approach_cone_half_angle_deg
                        ),
                        wrist_axis=str(args.wrist_axis),
                        min_approach_xy_m=float(args.min_approach_xy_m),
                    )
                    world_t_object = scene["world_T_object"]
                    _set_sim_object_pose(env, world_t_object)
                    _, _, side_pose = _sample_side_camera(args, object_code, grasp_index)
                    set_world_camera_pose(env, "side_camera", side_pose)
                    clouds, object_clouds, _ = capture_initial_world_pointclouds(
                        env,
                        top_camera="base_camera",
                        side_camera="side_camera",
                        num_points=args.num_points,
                        object_num_points=args.object_num_points,
                        min_depth_m=args.min_depth_m,
                        max_depth_m=args.max_depth_m,
                        seed=stable_seed(args.seed, object_code, grasp_index, "points"),
                    )
                    full_object = sample_surface_points(
                        *mesh,
                        scale=target.scale,
                        num_points=args.full_num_points,
                        seed=stable_seed(args.seed, object_code, grasp_index, "full"),
                    )
                    full_world = _transform_points(world_t_object, full_object)
                    mano = _dexgraspnet_mano_world(
                        mano_result, world_t_object, mano_model
                    )
                    mano_surface = sample_surface_points(
                        mano["vertices"],
                        mano_model.faces,
                        scale=1.0,
                        num_points=args.surface_sample_count,
                        seed=stable_seed(args.seed, object_code, grasp_index, "mano_surface"),
                    )
                    _write_static_arrays(arrays, local_index, filter_row, object_index, grasp_index, source_index, split_by_object[object_code], target, world_t_object, clouds, object_clouds, full_world, mano, mano_surface, args)
                    arrays["static_data_valid"][local_index] = 1
                    row = {
                        "dataset_index": local_index,
                        "filter_row": filter_row,
                        "source_index": source_index,
                        "object_code": object_code,
                        "object_index": object_index,
                        "grasp_index": grasp_index,
                        "scale": float(target.scale),
                        "alignment_mode": scene["alignment_mode"],
                        "yaw_deg": scene["yaw_deg"],
                        "approach_source_azimuth_deg": scene[
                            "approach_source_azimuth_deg"
                        ],
                        "approach_source_elevation_deg": scene[
                            "approach_source_elevation_deg"
                        ],
                        "approach_target_azimuth_deg": scene[
                            "approach_target_azimuth_deg"
                        ],
                        "approach_target_elevation_deg": scene[
                            "approach_target_elevation_deg"
                        ],
                        "approach_target_cone_angle_deg": scene[
                            "approach_target_cone_angle_deg"
                        ],
                        "static_data_valid": True,
                        "mano_retarget_fit_error": fit_error,
                    }
                except Exception as error:
                    row = {"dataset_index": local_index, "filter_row": filter_row, "source_index": source_index, "object_code": object_code, "object_index": object_index, "grasp_index": grasp_index, "static_data_valid": bool(arrays["static_data_valid"][local_index]), "error": f"{type(error).__name__}: {error}", "mano_retarget_fit_error": fit_error}
                metadata_file.write(json.dumps(row, sort_keys=True) + "\n")
                progress.update(1)
                if (local_index + 1) % int(args.flush_every) == 0:
                    _flush_arrays(arrays)
        progress.close()
    if env is not None:
        env.close()
    _flush_arrays(arrays)
    shard_metadata = {
        "format": FORMAT,
        "shard_id": args.shard_id,
        "num_samples": len(specs),
        "num_static_valid": int(np.count_nonzero(arrays["static_data_valid"])),
        "split_names": ["train", "val"],
        "split_contract": {
            "unit": "DexGraspNet object_code",
            "val_object_ratio": float(args.val_object_ratio),
            "seed": int(args.split_seed),
        },
        "mano_retargeting": {
            "source": "online_shadow_hand_landmark_fit",
            "landmark_fit_steps": int(args.mano_landmark_fit_steps),
            "batch_size": int(args.mano_retarget_batch_size),
            "force_closure_skipped": True,
        },
        "world_frame": "robodex_world_z_up",
        "dexgraspnet_source_up_alignment": {
            "core-*": "+Y to +Z via Rx(+90 deg)",
            "sem-*, mujoco-*, ddg-*": "source +Z remains world +Z",
        },
        "approach_alignment": _approach_alignment_config(args),
        "pointcloud_views": list(POINT_VIEWS),
        "num_points": args.num_points,
        "object_num_points": args.object_num_points,
        "full_num_points": args.full_num_points,
        "object_partial_supervision": "simulator_instance_segmentation",
        "excluded_scene_entities": ["robot_links", "goal_site"],
        "bbox_center_formula": "center=(min+max)/2 over object-only points",
        "contact_schema": _contact_schema(args),
        "capture_protocol": "static_grasp_view_capture_only",
    }
    complete.write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")
    (shard_root / "dataset.json").write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")


def build_grab_shard(args: argparse.Namespace) -> None:
    if args.shard_count is None or not 0 <= args.shard_id < args.shard_count:
        raise ValueError("valid --shard-id and --shard-count are required")
    if args.flush_every <= 0:
        raise ValueError("--flush-every must be positive")
    if min(args.contact_sigma_m, args.contact_d_max_m, args.contact_binary_threshold_m) <= 0:
        raise ValueError("contact distance parameters must be positive")
    _validate_approach_args(args, require_frame_offset=True)

    dataset_root = args.grab_dataset_root.expanduser().resolve()
    grab_root = args.grab_root.expanduser().resolve()
    summary_path = dataset_root / "summary.json"
    metadata_path = dataset_root / "metadata.jsonl"
    if not summary_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"invalid GRAB approach dataset root: {dataset_root}")
    summary = json.loads(summary_path.read_text())
    if summary.get("format") != "grab_mano_approach_pregrasp_grasp_lift_v6":
        raise ValueError(f"unsupported GRAB dataset format: {summary.get('format')}")

    all_specs = _load_grab_specs(dataset_root, args)
    specs = [spec for spec in all_specs if spec[0] % args.shard_count == args.shard_id]
    specs.sort(key=lambda spec: (str(spec[3]["object_name"]), spec[0]))
    shard_root = args.output_root.expanduser().resolve() / "shards" / f"shard_{args.shard_id:03d}"
    complete = shard_root / "complete.json"
    if complete.is_file() and not args.overwrite:
        return
    if shard_root.exists() and not args.overwrite:
        raise FileExistsError(f"incomplete shard exists; pass --overwrite: {shard_root}")
    shard_root.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        _remove_unstored_view_arrays(shard_root / "arrays")
    arrays = _create_arrays(shard_root / "arrays", len(specs), args)
    if args.dry_run:
        _flush_arrays(arrays)
        shard_metadata = {
            "format": GRAB_FORMAT,
            "source_dataset": "GRAB",
            "shard_id": args.shard_id,
            "num_samples": len(specs),
            "num_static_valid": 0,
            "dry_run": True,
        }
        complete.write_text(json.dumps(shard_metadata, indent=2) + "\n")
        (shard_root / "dataset.json").write_text(json.dumps(shard_metadata, indent=2) + "\n")
        (shard_root / "metadata.jsonl").touch()
        return

    add_robodex_to_path(args.robodex_root)
    mesh_cache_root = args.output_root.expanduser().resolve() / "_grab_mesh_cache"
    env = None
    env_key = None
    object_mesh_cache: dict[str, tuple[np.ndarray, np.ndarray, Path]] = {}
    mano_cache: dict[str, object] = {}
    output_metadata_path = shard_root / "metadata.jsonl"
    with output_metadata_path.open("w", encoding="utf-8", buffering=1) as metadata_file:
        progress = tqdm(total=len(specs), disable=args.no_progress, desc=f"GRAB views shard {args.shard_id}", position=args.shard_id, unit="sample", dynamic_ncols=True)
        for local_index, (source_index, object_index, grasp_index, row) in enumerate(specs):
            sample_id = str(row["sample_id"])
            sample_path = dataset_root / str(row["sample_path"])
            try:
                with np.load(sample_path, allow_pickle=False) as sample:
                    mesh_member = f"contact_meshes/{Path(str(sample['object_mesh'])).name}"
                    if mesh_member not in object_mesh_cache:
                        mesh_path = _extract_grab_mesh(grab_root, mesh_member, mesh_cache_root)
                        mesh = trimesh.load(mesh_path, process=False)
                        if isinstance(mesh, trimesh.Scene):
                            mesh = mesh.to_mesh()
                        object_mesh_cache[mesh_member] = (
                            np.asarray(mesh.vertices, dtype=np.float32),
                            np.asarray(mesh.faces, dtype=np.int64),
                            mesh_path,
                        )
                    object_vertices, object_faces, mesh_path = object_mesh_cache[mesh_member]
                    if mesh_member != env_key:
                        if env is not None:
                            env.close()
                        env = _make_grab_env(args, mesh_path, str(row["object_name"]))
                        env_key = mesh_member
                    env.reset(seed=stable_seed(args.seed, sample_id, "episode"))
                    subject_id = str(row["subject_id"])
                    if subject_id not in mano_cache:
                        mano_cache[subject_id] = _create_grab_mano_model(
                            args.mano_root,
                            np.asarray(sample["right_vtemp_vertices"], np.float32),
                        )
                    mano_model = mano_cache[subject_id]
                    scene = _prepare_grab_scene(
                        sample,
                        object_vertices,
                        mano_model=mano_model,
                        sample_id=sample_id,
                        seed=int(args.seed),
                        fixed_yaw_degrees=args.approach_yaw_deg,
                        approach_frame_offset=int(args.approach_frame_offset),
                        approach_azimuth_center_degrees=float(
                            args.approach_azimuth_center_deg
                        ),
                        approach_cone_elevation_degrees=float(
                            args.approach_cone_elevation_deg
                        ),
                        approach_cone_half_angle_degrees=float(
                            args.approach_cone_half_angle_deg
                        ),
                        min_approach_xy_m=float(args.min_approach_xy_m),
                    )
                    _set_sim_object_pose(env, scene["world_T_object"])
                    _, _, side_pose = _sample_side_camera(args, sample_id, source_index)
                    set_world_camera_pose(env, "side_camera", side_pose)
                    clouds, object_clouds, _ = capture_initial_world_pointclouds(
                        env, top_camera="base_camera", side_camera="side_camera",
                        num_points=args.num_points, object_num_points=args.object_num_points,
                        min_depth_m=args.min_depth_m, max_depth_m=args.max_depth_m,
                        seed=stable_seed(args.seed, sample_id, "points"),
                    )
                    full_object = sample_surface_points(
                        object_vertices, object_faces, scale=1.0,
                        num_points=args.full_num_points,
                        seed=stable_seed(args.seed, sample_id, "full"),
                    )
                    full_world = _transform_points(scene["world_T_object"], full_object)
                    mano = _grab_mano_world(sample, scene, mano_model)
                    mano_surface = sample_surface_points(
                        mano["vertices"], np.asarray(mano_model.faces, dtype=np.int64),
                        scale=1.0, num_points=args.surface_sample_count,
                        seed=stable_seed(args.seed, sample_id, "mano_surface"),
                    )
                    split_id = _grab_split_id(args.seed, subject_id)
                    _write_grab_static_arrays(
                        arrays, local_index, source_index, object_index, grasp_index,
                        split_id, scene, clouds, object_clouds,
                        full_world, mano, mano_surface, args,
                    )
                    arrays["static_data_valid"][local_index] = 1
                metadata_row = {
                    "dataset_index": local_index, "source_index": source_index,
                    "sample_id": sample_id, "sample_path": str(row["sample_path"]),
                    "subject_id": str(row["subject_id"]), "object_name": str(row["object_name"]),
                    "object_index": object_index, "grasp_index": grasp_index,
                    "motion_intent": str(row["motion_intent"]), "split_id": split_id,
                    "alignment_mode": scene["alignment_mode"],
                    "yaw_deg": scene["yaw_deg"],
                    "approach_source": scene["approach_source"],
                    "approach_source_azimuth_deg": scene[
                        "approach_source_azimuth_deg"
                    ],
                    "approach_source_elevation_deg": scene[
                        "approach_source_elevation_deg"
                    ],
                    "approach_target_azimuth_deg": scene[
                        "approach_target_azimuth_deg"
                    ],
                    "approach_target_elevation_deg": scene[
                        "approach_target_elevation_deg"
                    ],
                    "approach_target_cone_angle_deg": scene[
                        "approach_target_cone_angle_deg"
                    ],
                    "static_data_valid": True,
                }
            except Exception as error:
                metadata_row = {
                    "dataset_index": local_index, "source_index": source_index,
                    "sample_id": sample_id, "sample_path": str(row["sample_path"]),
                    "subject_id": str(row["subject_id"]), "object_name": str(row["object_name"]),
                    "object_index": object_index, "grasp_index": grasp_index,
                    "motion_intent": str(row["motion_intent"]),
                    "static_data_valid": bool(arrays["static_data_valid"][local_index]),
                    "error": f"{type(error).__name__}: {error}",
                }
            metadata_file.write(json.dumps(metadata_row, sort_keys=True) + "\n")
            progress.update(1)
            if (local_index + 1) % int(args.flush_every) == 0:
                _flush_arrays(arrays)
        progress.close()
    if env is not None:
        env.close()
    _flush_arrays(arrays)
    shard_metadata = {
        "format": GRAB_FORMAT, "source_dataset": "GRAB", "source_format": summary["format"],
        "shard_id": args.shard_id, "num_samples": len(specs),
        "num_static_valid": int(np.count_nonzero(arrays["static_data_valid"])),
        "split_names": ["train", "val"],
        "world_frame": "robodex_world_z_up",
        "approach_alignment": _approach_alignment_config(args),
        "pointcloud_views": list(POINT_VIEWS),
        "capture_protocol": "static_grasp_view_capture_only",
        "contact_schema": _contact_schema(args),
    }
    complete.write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")
    (shard_root / "dataset.json").write_text(json.dumps(shard_metadata, indent=2, sort_keys=True) + "\n")


def _make_env(args, roots, target):
    return make_grasping_env(
        "AnyGraspDexGraspNetPick-v1", -1,
        robot_uids=args.robot_uid,
        dexgraspnet_mesh_root=roots.mesh_root,
        dexgraspnet_mesh_scale=target.scale,
        dexgraspnet_object_code=target.object_code,
        robot_init_qpos_noise=0.0,
        reconfiguration_freq=0,
        object_spawn_half_extent_xy=(0.0, 0.0),
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        max_episode_steps=1,
        head_camera_eye=(-0.5, 0.00, 0.5),
        head_camera_target=(0.00, 0.00, 0.00),
    )


def _make_grab_env(args, mesh_path: Path, object_name: str):
    return make_grasping_env(
        "AnyGraspDexGraspNetPick-v1", -1,
        robot_uids=args.robot_uid,
        dexgraspnet_mesh_root=args.dexgraspnet_root,
        direct_object_mesh_path=mesh_path,
        direct_object_id=object_name,
        robot_init_qpos_noise=0.0,
        reconfiguration_freq=0,
        object_spawn_half_extent_xy=(0.0, 0.0),
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        obs_mode="state",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        max_episode_steps=1,
        head_camera_eye=(-0.5, 0.00, 0.5),
        head_camera_target=(0.00, 0.00, 0.00),
    )


def _sample_side_camera(args, object_code, grasp_index):
    import sapien
    from mani_skill.utils import sapien_utils
    rng = np.random.default_rng(stable_seed(args.seed, object_code, grasp_index, "side_camera"))
    eye = np.asarray([rng.uniform(*args.side_eye_x_range), rng.uniform(*args.side_eye_y_range), rng.uniform(*args.side_eye_z_range)], np.float32)
    target = np.asarray([rng.uniform(*args.side_target_x_range), rng.uniform(*args.side_target_y_range), rng.uniform(*args.side_target_z_range)], np.float32)
    if eye[1] >= -0.20:
        raise ValueError("sampled side camera is not in the world-right half-space")
    pose: sapien.Pose = sapien_utils.look_at(eye=eye, target=target)
    return eye, target, pose


def _create_arrays(root: Path, count: int, args) -> dict[str, np.memmap]:
    root.mkdir(parents=True, exist_ok=True)
    shapes = {
        **{
            f"partial_points_{view}_world": (count, args.num_points, 3)
            for view in POINT_VIEWS
        },
        **{
            f"object_partial_points_{view}_world":
                (count, args.object_num_points, 3)
            for view in POINT_VIEWS
        },
        **{
            f"object_partial_bbox_center_{view}_world": (count, 3)
            for view in POINT_VIEWS
        },
        **{
            f"contact_target_{view}": (count, args.num_points)
            for view in POINT_VIEWS
        },
        **{
            f"contact_distance_m_{view}": (count, args.num_points)
            for view in POINT_VIEWS
        },
        **{
            f"contact_binary_{view}": (count, args.num_points)
            for view in POINT_VIEWS
        },
        "full_points_world": (count, args.full_num_points, 3), "world_T_object": (count, 4, 4), "world_T_wrist": (count, 4, 4),
        "wrist_translation_world": (count, 3), "wrist_rotation_world": (count, 3, 3), "grasp_pose_world": (count, 6), "grasp_target_world": (count, 51), "mano_global_orient_world": (count, 3), "mano_root_translation_world": (count, 3), "mano_wrist_translation_world": (count, 3), "mano_hand_pose": (count, 45), "mano_betas": (count, 10), "hand_target": (count, 22), "hand_joint_positions": (count, 22), "scale": (count,),
    }
    int_shapes = {
        **{
            f"point_semantic_{view}": (count, args.num_points)
            for view in POINT_VIEWS
        },
        "filter_row": (count,), "source_index": (count,), "object_index": (count,), "grasp_index": (count,), "split_id": (count,), "static_data_valid": (count,),
    }
    arrays = {name: _create_array(root / f"{name}.npy", np.float32, shape) for name, shape in shapes.items()}
    for name, shape in int_shapes.items():
        dtype = np.int64 if name in {"filter_row", "source_index", "object_index", "grasp_index"} else np.uint8
        arrays[name] = _create_array(root / f"{name}.npy", dtype, shape)
    return arrays


def _remove_unstored_view_arrays(root: Path) -> None:
    if not root.is_dir():
        return
    view_array_stems = (
        "partial_points_{view}_world",
        "object_partial_points_{view}_world",
        "object_partial_bbox_center_{view}_world",
        "contact_target_{view}",
        "contact_distance_m_{view}",
        "contact_binary_{view}",
        "point_semantic_{view}",
        "world_T_{view}_camera",
    )
    for view in UNSTORED_POINT_VIEWS:
        for stem in view_array_stems:
            (root / f"{stem.format(view=view)}.npy").unlink(missing_ok=True)


def _retarget_batch(retargeter, targets):
    samples = [
        {
            "partial_points_object": np.zeros((1, 3), np.float32),
            "wrist_translation": target.wrist_translation,
            "wrist_rotation_matrix": target.wrist_rotation_matrix,
            "hand_joint_positions": target.hand_joint_positions,
            "hand_pose": target.hand_pose,
        }
        for target in targets
    ]
    try:
        return retargeter.retarget_samples(samples)
    except Exception:
        results = []
        for sample in samples:
            try:
                results.append(retargeter.retarget_sample(sample))
            except Exception as error:
                results.append(error)
        return results


def _dexgraspnet_mano_world(result, world_t_object, model):
    source_orient = np.asarray(result.mano_global_orient, np.float32).reshape(3)
    hand_pose = np.asarray(result.mano_hand_pose, np.float32).reshape(45)
    betas = np.asarray(result.mano_betas, np.float32).reshape(10)
    source_root = np.asarray(result.mano_root_translation, np.float32).reshape(3)

    source_output = model.forward(
        global_orient=source_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=source_root,
    )
    desired_wrist_world = _transform_points(
        world_t_object,
        np.asarray(source_output["joints"][0, 0], np.float32).reshape(1, 3),
    )[0]
    orient_world = (
        Rotation.from_matrix(world_t_object[:3, :3])
        * Rotation.from_rotvec(source_orient)
    ).as_rotvec().astype(np.float32)
    root_world = _transform_points(world_t_object, source_root.reshape(1, 3))[0]
    output = model.forward(
        global_orient=orient_world,
        hand_pose=hand_pose,
        betas=betas,
        transl=root_world,
    )

    # MANO transl is the model translation parameter, not the wrist joint.
    # Anchor the transformed mesh to the rigidly transformed source wrist.
    correction = desired_wrist_world - np.asarray(
        output["joints"][0, 0], np.float32
    )
    root_world = (root_world + correction).astype(np.float32)
    vertices_world = (
        np.asarray(output["vertices"][0], np.float32) + correction
    ).astype(np.float32)
    return {
        "orient": orient_world,
        "transl": root_world,
        "wrist": desired_wrist_world.astype(np.float32),
        "hand": hand_pose,
        "betas": betas,
        "vertices": vertices_world,
    }


def _prepare_dexgraspnet_scene(
    target,
    object_vertices,
    *,
    sample_id,
    seed,
    fixed_yaw_degrees,
    approach_azimuth_center_degrees,
    approach_cone_elevation_degrees,
    approach_cone_half_angle_degrees,
    wrist_axis,
    min_approach_xy_m,
):
    scaled_vertices = np.asarray(object_vertices, np.float32) * np.float32(
        target.scale
    )
    source_alignment = dexgraspnet_up_alignment(target.object_code)
    up_aligned_vertices = scaled_vertices @ source_alignment.T
    object_center = (
        up_aligned_vertices.min(axis=0) + up_aligned_vertices.max(axis=0)
    ) * np.float32(0.5)
    up_aligned_wrist = (
        np.asarray(target.wrist_translation, np.float32)
        @ source_alignment.T
    )
    aligned_wrist_rotation = source_alignment @ np.asarray(
        target.wrist_rotation_matrix, np.float32
    ).reshape(3, 3)
    approach_direction = _axis_from_rotation(aligned_wrist_rotation, wrist_axis)
    to_object = object_center - np.asarray(up_aligned_wrist, np.float32)
    if float(np.dot(approach_direction, to_object)) < 0.0:
        approach_direction = -approach_direction
    palm_direction = -aligned_wrist_rotation[:, 1]
    alignment = _sample_approach_alignment(
        approach_direction,
        source_palm=palm_direction,
        sample_id=sample_id,
        seed=seed,
        fixed_yaw_degrees=fixed_yaw_degrees,
        approach_azimuth_center_degrees=approach_azimuth_center_degrees,
        approach_cone_elevation_degrees=approach_cone_elevation_degrees,
        approach_cone_half_angle_degrees=approach_cone_half_angle_degrees,
        min_approach_xy_m=min_approach_xy_m,
    )
    world_object_rotation = alignment["rotation"] @ source_alignment
    rotated_vertices = scaled_vertices @ world_object_rotation.T
    world_object_translation = np.asarray(
        [0.0, 0.0, -float(rotated_vertices[:, 2].min())], np.float32
    )
    return {
        "world_T_object": _make_transform(
            world_object_rotation, world_object_translation
        ),
        **{key: value for key, value in alignment.items() if key != "rotation"},
    }


def _prepare_grab_scene(
    sample,
    object_vertices,
    *,
    mano_model,
    sample_id,
    seed,
    fixed_yaw_degrees,
    approach_frame_offset,
    approach_azimuth_center_degrees,
    approach_cone_elevation_degrees,
    approach_cone_half_angle_degrees,
    min_approach_xy_m,
):
    # GRAB ObjectModel applies row-vector vertices as v @ R + t, hence the
    # transpose when expressing the same pose as a column-vector transform.
    object_rotation_grab = Rotation.from_rotvec(
        np.asarray(sample["object_global_orient_world"], np.float32)
    ).as_matrix().T
    object_translation_grab = np.asarray(
        sample["object_translation_world"], np.float32
    ).reshape(3)
    grab_t_object = _make_transform(object_rotation_grab, object_translation_grab)

    object_center_local = (
        np.asarray(object_vertices, dtype=np.float32).min(axis=0)
        + np.asarray(object_vertices, dtype=np.float32).max(axis=0)
    ) * np.float32(0.5)
    object_center_grab = _transform_points(
        grab_t_object, object_center_local.reshape(1, 3)
    )[0]
    approach_direction, approach_source = _estimate_grab_approach_direction(
        sample,
        mano_model=mano_model,
        object_center_grab=object_center_grab,
        frame_offset=approach_frame_offset,
        min_xy_m=min_approach_xy_m,
    )
    alignment = _sample_approach_alignment(
        approach_direction,
        source_palm=None,
        sample_id=sample_id,
        seed=seed,
        fixed_yaw_degrees=fixed_yaw_degrees,
        approach_azimuth_center_degrees=approach_azimuth_center_degrees,
        approach_cone_elevation_degrees=approach_cone_elevation_degrees,
        approach_cone_half_angle_degrees=approach_cone_half_angle_degrees,
        min_approach_xy_m=min_approach_xy_m,
    )
    alignment_rotation = alignment["rotation"]
    world_object_rotation = alignment_rotation @ object_rotation_grab
    rotated_vertices = np.asarray(object_vertices) @ world_object_rotation.T
    world_object_translation = np.array(
        [0.0, 0.0, -float(rotated_vertices[:, 2].min())], dtype=np.float32
    )
    world_t_object = _make_transform(
        world_object_rotation, world_object_translation
    )
    world_t_grab = world_t_object @ np.linalg.inv(grab_t_object)

    hand_rotation_grab = Rotation.from_rotvec(
        np.asarray(sample["mano_global_orient_world"], np.float32)
    ).as_matrix()
    hand_rotation_world = world_t_grab[:3, :3] @ hand_rotation_grab
    wrist_world = _transform_points(
        world_t_grab,
        np.asarray(sample["mano_wrist_translation_world"], np.float32).reshape(1, 3),
    )[0]
    orient_world = Rotation.from_matrix(hand_rotation_world).as_rotvec().astype(np.float32)
    return {
        "world_T_object": world_t_object.astype(np.float32),
        "world_T_grab": world_t_grab.astype(np.float32),
        "world_T_wrist": _make_transform(hand_rotation_world, wrist_world),
        "mano_orient": orient_world,
        "mano_wrist": wrist_world.astype(np.float32),
        "alignment_mode": alignment["alignment_mode"],
        "yaw_deg": alignment["yaw_deg"],
        "approach_source": approach_source,
        "approach_source_azimuth_deg": alignment[
            "approach_source_azimuth_deg"
        ],
        "approach_source_elevation_deg": alignment[
            "approach_source_elevation_deg"
        ],
        "approach_target_azimuth_deg": alignment[
            "approach_target_azimuth_deg"
        ],
        "approach_target_elevation_deg": alignment[
            "approach_target_elevation_deg"
        ],
        "approach_target_cone_angle_deg": alignment[
            "approach_target_cone_angle_deg"
        ],
    }


def _sample_approach_alignment(
    approach_direction,
    *,
    source_palm,
    sample_id,
    seed,
    fixed_yaw_degrees,
    approach_azimuth_center_degrees,
    approach_cone_elevation_degrees,
    approach_cone_half_angle_degrees,
    min_approach_xy_m,
):
    direction = np.asarray(approach_direction, np.float32).reshape(3)
    direction_norm = float(np.linalg.norm(direction))
    if not np.all(np.isfinite(direction)) or direction_norm < float(min_approach_xy_m):
        raise ValueError("cannot estimate a finite approach direction")
    direction = direction / np.float32(direction_norm)
    source_azimuth_degrees = float(
        np.rad2deg(np.arctan2(direction[1], direction[0]))
    )
    source_elevation_degrees = float(
        np.rad2deg(np.arcsin(np.clip(direction[2], -1.0, 1.0)))
    )
    if fixed_yaw_degrees is None:
        rng = np.random.default_rng(
            stable_seed(seed, sample_id, "approach_target_cone_direction")
        )
        cone_axis = _direction_from_azimuth_elevation(
            approach_azimuth_center_degrees,
            approach_cone_elevation_degrees,
        )
        target_direction, cone_angle_degrees = _sample_direction_in_cone(
            cone_axis,
            half_angle_degrees=approach_cone_half_angle_degrees,
            rng=rng,
        )
        target_azimuth_degrees = float(
            np.rad2deg(np.arctan2(target_direction[1], target_direction[0]))
        )
        target_elevation_degrees = float(
            np.rad2deg(np.arcsin(np.clip(target_direction[2], -1.0, 1.0)))
        )
        if source_palm is None:
            rotation = _rotation_between_vectors(direction, target_direction)
        else:
            rotation = _align_approach_and_palm_frames(
                source_approach=direction,
                source_palm=np.asarray(source_palm, np.float32),
                target_approach=target_direction,
                target_palm=_downward_palm_direction(target_direction),
            )
        yaw_degrees = None
        alignment_mode = "approach_cone"
    else:
        yaw_degrees = float(fixed_yaw_degrees)
        target_azimuth_degrees = _wrap_degrees(
            source_azimuth_degrees + yaw_degrees
        )
        target_elevation_degrees = source_elevation_degrees
        cone_angle_degrees = None
        rotation = Rotation.from_euler(
            "z", yaw_degrees, degrees=True
        ).as_matrix().astype(np.float32)
        alignment_mode = "fixed_yaw"
    return {
        "rotation": rotation,
        "alignment_mode": alignment_mode,
        "yaw_deg": None if yaw_degrees is None else float(yaw_degrees),
        "approach_source_azimuth_deg": source_azimuth_degrees,
        "approach_source_elevation_deg": source_elevation_degrees,
        "approach_target_azimuth_deg": float(target_azimuth_degrees),
        "approach_target_elevation_deg": float(target_elevation_degrees),
        "approach_target_cone_angle_deg": (
            None if cone_angle_degrees is None else float(cone_angle_degrees)
        ),
    }


@torch.no_grad()
def _estimate_grab_approach_direction(
    sample, *, mano_model, object_center_grab, frame_offset, min_xy_m
):
    grasp_index = int(sample["grasp_index"])
    recent_index = max(0, grasp_index - int(frame_offset))
    pregrasp_index = int(sample["pregrasp_index"])
    frame_indices = np.asarray(
        [grasp_index, recent_index, pregrasp_index], dtype=np.int64
    )
    frame_count = len(frame_indices)
    output = mano_model(
        global_orient=torch.from_numpy(
            np.asarray(sample["rhand_global_orient"], np.float32)[frame_indices]
        ),
        hand_pose=torch.from_numpy(
            np.asarray(sample["rhand_fullpose"], np.float32)[frame_indices]
        ),
        betas=torch.from_numpy(
            np.repeat(
                np.asarray(sample["mano_betas"], np.float32).reshape(1, 10),
                frame_count,
                axis=0,
            )
        ),
        transl=torch.from_numpy(
            np.asarray(sample["rhand_transl"], np.float32)[frame_indices]
        ),
    )
    wrist_positions = np.asarray(output.joints[:, 0], dtype=np.float32)
    candidates = (
        (
            "grasp_wrist_to_object_center",
            np.asarray(object_center_grab, dtype=np.float32) - wrist_positions[0],
        ),
        (
            "recent_wrist_motion",
            wrist_positions[0] - wrist_positions[1],
        ),
        (
            "pregrasp_wrist_motion",
            wrist_positions[0] - wrist_positions[2],
        ),
    )
    for source, direction in candidates:
        direction = np.asarray(direction, dtype=np.float32).reshape(3)
        xy_norm = float(np.linalg.norm(direction[:2]))
        if np.all(np.isfinite(direction)) and xy_norm >= float(min_xy_m):
            return direction / np.float32(np.linalg.norm(direction)), source
    raise ValueError("cannot estimate a finite horizontal GRAB approach direction")


def _wrap_degrees(value):
    return float((float(value) + 180.0) % 360.0 - 180.0)


def _axis_from_rotation(rotation, axis):
    index = {"x": 0, "y": 1, "z": 2}[str(axis)]
    return np.asarray(rotation, dtype=np.float32).reshape(3, 3)[:, index]


def _normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return vector / np.float32(norm)


def _direction_from_azimuth_elevation(azimuth_degrees, elevation_degrees):
    azimuth = float(np.deg2rad(azimuth_degrees))
    elevation = float(np.deg2rad(elevation_degrees))
    return np.asarray(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        dtype=np.float32,
    )


def _sample_direction_in_cone(axis, *, half_angle_degrees, rng):
    axis = _normalize(axis)
    half_angle = float(np.deg2rad(half_angle_degrees))
    cos_angle = float(rng.uniform(np.cos(half_angle), 1.0))
    angle = float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    azimuth = float(rng.uniform(-np.pi, np.pi))
    reference = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(axis, reference))) > 0.95:
        reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    tangent_x = _normalize(np.cross(reference, axis))
    tangent_y = _normalize(np.cross(axis, tangent_x))
    direction = (
        np.float32(cos_angle) * axis
        + np.float32(np.sin(angle) * np.cos(azimuth)) * tangent_x
        + np.float32(np.sin(angle) * np.sin(azimuth)) * tangent_y
    )
    return _normalize(direction), float(np.rad2deg(angle))


def _downward_palm_direction(approach):
    approach = _normalize(approach)
    downward = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    palm = downward - np.float32(np.dot(downward, approach)) * approach
    if float(np.linalg.norm(palm)) <= 1e-8:
        fallback = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        palm = fallback - np.float32(np.dot(fallback, approach)) * approach
    return _normalize(palm)


def _rotation_between_vectors(source, target):
    source = _normalize(source)
    target = _normalize(target)
    cross = np.cross(source, target)
    cross_norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if cross_norm <= 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float32)
        reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(source, reference))) > 0.95:
            reference = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        axis = _normalize(np.cross(source, reference))
        return Rotation.from_rotvec(axis * np.float32(np.pi)).as_matrix().astype(np.float32)
    axis = cross / np.float32(cross_norm)
    angle = float(np.arctan2(cross_norm, dot))
    return Rotation.from_rotvec(axis * np.float32(angle)).as_matrix().astype(np.float32)


def _align_approach_and_palm_frames(
    *, source_approach, source_palm, target_approach, target_palm
):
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


def _create_grab_mano_model(mano_root: Path, v_template: np.ndarray):
    model = create_mano_model_quietly(
        model_path=(mano_root.expanduser().resolve() / "models").as_posix(),
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=True,
        batch_size=1,
        v_template=torch.from_numpy(np.asarray(v_template, dtype=np.float32)),
    )
    return model.cpu().eval()


@torch.no_grad()
def _grab_mano_world(sample, scene, model):
    hand_pose = np.asarray(sample["mano_hand_pose"], np.float32).reshape(45)
    betas = np.asarray(sample["mano_betas"], np.float32).reshape(10)
    source_output = model(
        global_orient=torch.from_numpy(
            np.asarray(sample["mano_global_orient_world"], np.float32).reshape(1, 3)
        ),
        hand_pose=torch.from_numpy(hand_pose.reshape(1, 45)),
        betas=torch.from_numpy(betas.reshape(1, 10)),
        transl=torch.from_numpy(
            np.asarray(sample["mano_root_translation_world"], np.float32).reshape(1, 3)
        ),
    )
    vertices = _transform_points(
        scene["world_T_grab"], np.asarray(source_output.vertices[0], np.float32)
    )
    joints = _transform_points(
        scene["world_T_grab"], np.asarray(source_output.joints[0], np.float32)
    )
    zero_translation_output = model(
        global_orient=torch.from_numpy(scene["mano_orient"].reshape(1, 3)),
        hand_pose=torch.from_numpy(hand_pose.reshape(1, 45)),
        betas=torch.from_numpy(betas.reshape(1, 10)),
        transl=torch.zeros((1, 3), dtype=torch.float32),
    )
    root_translation = joints[0] - np.asarray(
        zero_translation_output.joints[0, 0], np.float32
    )
    return {
        "orient": scene["mano_orient"],
        "transl": root_translation.astype(np.float32),
        "wrist": joints[0].astype(np.float32),
        "hand": hand_pose,
        "betas": betas,
        "vertices": vertices,
    }


def _set_sim_object_pose(env, world_t_object):
    from mani_skill.utils.structs.pose import Pose

    rotation = Rotation.from_matrix(world_t_object[:3, :3])
    quaternion_xyzw = rotation.as_quat().astype(np.float32)
    quaternion_wxyz = quaternion_xyzw[[3, 0, 1, 2]]
    device = env.unwrapped.device
    pose = Pose.create_from_pq(
        p=torch.as_tensor(world_t_object[:3, 3], device=device).reshape(1, 3),
        q=torch.as_tensor(quaternion_wxyz, device=device).reshape(1, 4),
    )
    env.unwrapped.obj.set_pose(pose)


def _write_static_arrays(arrays, i, filter_row, object_index, grasp_index, source_index, split_id, target, world_t_object, clouds, object_clouds, full_world, mano, mano_surface, args):
    world_t_wrist = world_t_object @ _make_transform(target.wrist_rotation_matrix, target.wrist_translation)
    mano_surface_tree = cKDTree(mano_surface)
    for name in POINT_VIEWS:
        cloud = clouds[name]
        arrays[f"partial_points_{name}_world"][i] = cloud.points; arrays[f"point_semantic_{name}"][i] = cloud.semantic
        contact_target, contact_distance, contact_binary = _compute_contact_maps(
            cloud.points,
            cloud.semantic,
            mano_surface_tree,
            sigma_m=args.contact_sigma_m,
            d_max_m=args.contact_d_max_m,
            binary_threshold_m=args.contact_binary_threshold_m,
        )
        arrays[f"contact_target_{name}"][i] = contact_target
        arrays[f"contact_distance_m_{name}"][i] = contact_distance
        arrays[f"contact_binary_{name}"][i] = contact_binary
        object_points = object_clouds[name]
        bbox_min = object_points.min(axis=0).astype(np.float32)
        bbox_max = object_points.max(axis=0).astype(np.float32)
        arrays[f"object_partial_points_{name}_world"][i] = object_points
        arrays[f"object_partial_bbox_center_{name}_world"][i] = (
            bbox_min + bbox_max
        ) * np.float32(0.5)
    arrays["full_points_world"][i] = full_world; arrays["world_T_object"][i] = world_t_object; arrays["world_T_wrist"][i] = world_t_wrist
    grasp_pose = np.concatenate([mano["wrist"], mano["orient"]]).astype(np.float32)
    arrays["wrist_translation_world"][i] = mano["wrist"]; arrays["wrist_rotation_world"][i] = Rotation.from_rotvec(mano["orient"]).as_matrix().astype(np.float32); arrays["grasp_pose_world"][i] = grasp_pose; arrays["grasp_target_world"][i] = np.concatenate([grasp_pose, mano["hand"]]); arrays["mano_global_orient_world"][i] = mano["orient"]; arrays["mano_root_translation_world"][i] = mano["transl"]; arrays["mano_wrist_translation_world"][i] = mano["wrist"]; arrays["mano_hand_pose"][i] = mano["hand"]; arrays["mano_betas"][i] = mano["betas"]; arrays["hand_target"][i] = target.hand_joint_positions / np.float32(np.pi); arrays["hand_joint_positions"][i] = target.hand_joint_positions; arrays["scale"][i] = target.scale
    arrays["filter_row"][i] = filter_row; arrays["object_index"][i] = object_index; arrays["grasp_index"][i] = grasp_index; arrays["source_index"][i] = source_index; arrays["split_id"][i] = split_id


def _write_grab_static_arrays(arrays, i, source_index, object_index, grasp_index, split_id, scene, clouds, object_clouds, full_world, mano, mano_surface, args):
    mano_surface_tree = cKDTree(mano_surface)
    for name in POINT_VIEWS:
        cloud = clouds[name]
        arrays[f"partial_points_{name}_world"][i] = cloud.points
        arrays[f"point_semantic_{name}"][i] = cloud.semantic
        contact_target, contact_distance, contact_binary = _compute_contact_maps(
            cloud.points,
            cloud.semantic,
            mano_surface_tree,
            sigma_m=args.contact_sigma_m,
            d_max_m=args.contact_d_max_m,
            binary_threshold_m=args.contact_binary_threshold_m,
        )
        arrays[f"contact_target_{name}"][i] = contact_target
        arrays[f"contact_distance_m_{name}"][i] = contact_distance
        arrays[f"contact_binary_{name}"][i] = contact_binary
        object_points = object_clouds[name]
        arrays[f"object_partial_points_{name}_world"][i] = object_points
        arrays[f"object_partial_bbox_center_{name}_world"][i] = (
            object_points.min(axis=0) + object_points.max(axis=0)
        ) * np.float32(0.5)
    arrays["full_points_world"][i] = full_world
    arrays["world_T_object"][i] = scene["world_T_object"]
    arrays["world_T_wrist"][i] = scene["world_T_wrist"]
    grasp_pose = np.concatenate([mano["wrist"], mano["orient"]]).astype(np.float32)
    arrays["wrist_translation_world"][i] = mano["wrist"]
    arrays["wrist_rotation_world"][i] = Rotation.from_rotvec(mano["orient"]).as_matrix()
    arrays["grasp_pose_world"][i] = grasp_pose
    arrays["grasp_target_world"][i] = np.concatenate([grasp_pose, mano["hand"]])
    arrays["mano_global_orient_world"][i] = mano["orient"]
    arrays["mano_root_translation_world"][i] = mano["transl"]
    arrays["mano_wrist_translation_world"][i] = mano["wrist"]
    arrays["mano_hand_pose"][i] = mano["hand"]
    arrays["mano_betas"][i] = mano["betas"]
    arrays["scale"][i] = 1.0
    arrays["filter_row"][i] = source_index
    arrays["object_index"][i] = object_index
    arrays["grasp_index"][i] = grasp_index
    arrays["source_index"][i] = source_index
    arrays["split_id"][i] = split_id


def _compute_contact_maps(points, point_semantic, mano_surface_tree, *, sigma_m, d_max_m, binary_threshold_m):
    nearest = mano_surface_tree.query(points, k=1, workers=1)[0].astype(np.float32)
    object_mask = np.asarray(point_semantic) == POINT_SEMANTIC_OBJECT
    contact_target = np.exp(-np.square(nearest) / float(sigma_m * sigma_m))
    contact_target = np.where(object_mask & (nearest <= d_max_m), contact_target, 0.0)
    contact_distance = np.where(object_mask, nearest, np.float32(1.0))
    contact_binary = object_mask & (nearest <= binary_threshold_m)
    return (
        contact_target.astype(np.float32, copy=False),
        contact_distance.astype(np.float32, copy=False),
        contact_binary.astype(np.float32, copy=False),
    )


def _load_specs(args, roots):
    grasp_files = list_grasp_files(roots.grasp_root)
    codes = [path.stem for path in grasp_files]
    lengths = np.asarray(
        [len(load_grasp_entries(path)) for path in grasp_files], dtype=np.int64
    )
    oi = np.repeat(np.arange(len(codes), dtype=np.int64), lengths)
    gi = np.concatenate(
        [np.arange(int(length), dtype=np.int64) for length in lengths]
    )
    rows = _select_rows_by_object(
        oi,
        num_objects=args.num_objects,
        grasps_per_object=args.grasps_per_object,
        seed=int(args.seed),
    )
    return [
        (row, int(oi[row]), int(gi[row]), row)
        for row in rows
    ], codes


def _make_object_splits(object_codes, *, val_object_ratio, seed):
    if not 0.0 < float(val_object_ratio) < 1.0:
        raise ValueError("--val-object-ratio must be in (0, 1)")
    object_codes = list(object_codes)
    if len(object_codes) < 2:
        raise ValueError("at least two DexGraspNet objects are required for train/val splits")
    shuffled = list(object_codes)
    np.random.default_rng(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * float(val_object_ratio))))
    val_count = min(val_count, len(shuffled) - 1)
    val_objects = set(shuffled[:val_count])
    return {
        object_code: int(object_code in val_objects)
        for object_code in object_codes
    }


def _load_grab_specs(dataset_root: Path, args):
    rows = [
        json.loads(line)
        for line in (dataset_root / "metadata.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if str(row.get("active_hand")) == "right"]
    object_names = sorted({str(row["object_name"]) for row in rows})
    object_indices = {name: index for index, name in enumerate(object_names)}
    grasp_counts: dict[str, int] = {}
    all_specs = []
    for source_index, row in enumerate(rows):
        object_name = str(row["object_name"])
        grasp_index = grasp_counts.get(object_name, 0)
        grasp_counts[object_name] = grasp_index + 1
        all_specs.append(
            (source_index, object_indices[object_name], grasp_index, row)
        )
    selected_rows = _select_rows_by_object(
        np.asarray([spec[1] for spec in all_specs], dtype=np.int64),
        num_objects=args.num_objects,
        grasps_per_object=args.grasps_per_object,
        seed=int(args.seed),
    )
    return [all_specs[index] for index in selected_rows]


def _validate_selection_args(args) -> None:
    provided = (args.num_objects is not None, args.grasps_per_object is not None)
    if provided[0] != provided[1]:
        raise ValueError("--num-objects and --grasps-per-object must be used together")
    if args.num_objects is not None and int(args.num_objects) <= 0:
        raise ValueError("--num-objects must be positive")
    if args.grasps_per_object is not None and int(args.grasps_per_object) <= 0:
        raise ValueError("--grasps-per-object must be positive")


def _select_rows_by_object(
    object_indices: np.ndarray,
    *,
    num_objects: int | None,
    grasps_per_object: int | None,
    seed: int,
) -> list[int]:
    object_indices = np.asarray(object_indices, dtype=np.int64).reshape(-1)
    if num_objects is None and grasps_per_object is None:
        return list(range(object_indices.shape[0]))
    if num_objects is None or grasps_per_object is None:
        raise ValueError("num_objects and grasps_per_object must be provided together")

    order = np.argsort(object_indices, kind="stable")
    sorted_objects = object_indices[order]
    unique_objects, starts, counts = np.unique(
        sorted_objects,
        return_index=True,
        return_counts=True,
    )
    eligible = unique_objects[counts >= int(grasps_per_object)]
    if eligible.shape[0] < int(num_objects):
        raise ValueError(
            f"requested {num_objects} objects with {grasps_per_object} grasps each, "
            f"but only {eligible.shape[0]} objects have enough grasps"
        )

    ranges = {
        int(object_index): order[int(start) : int(start + count)]
        for object_index, start, count in zip(
            unique_objects,
            starts,
            counts,
            strict=True,
        )
    }
    rng = np.random.default_rng(seed)
    selected_objects = rng.choice(
        eligible,
        size=int(num_objects),
        replace=False,
    )
    selected_rows: list[int] = []
    for object_index in selected_objects:
        rows = ranges[int(object_index)]
        chosen = rng.choice(
            rows,
            size=int(grasps_per_object),
            replace=False,
        )
        selected_rows.extend(int(row) for row in chosen)
    return selected_rows


def _extract_grab_mesh(grab_root: Path, member: str, cache_root: Path) -> Path:
    archive_path = grab_root / "data" / "contact_meshes.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"missing GRAB object mesh archive: {archive_path}")
    output_path = cache_root / Path(member).name
    if output_path.is_file():
        return output_path
    cache_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        try:
            payload = archive.read(member)
        except KeyError as error:
            raise FileNotFoundError(f"missing {member} in {archive_path}") from error
    output_path.write_bytes(payload)
    return output_path


def _grab_split_id(seed: int, subject_id: str) -> int:
    return int(stable_seed(seed, subject_id, "grab_subject_split") % 10 == 0)


def _flush_arrays(arrays):
    for array in arrays.values():
        if isinstance(array, np.memmap):
            array.flush()


def _create_array(path, dtype, shape):
    if shape[0] == 0:
        np.save(path, np.empty(shape, dtype=dtype))
        return np.load(path, mmap_mode="r+")
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _forwarded_args(args):
    skip = {"gpu_ids", "num_shards", "shard_id", "shard_count"}; output = []
    for key, value in vars(args).items():
        if key in skip or value is None or value is False: continue
        flag = "--" + key.replace("_", "-")
        if value is True: output.append(flag)
        elif isinstance(value, (tuple, list)): output.extend([flag, *map(str, value)])
        else: output.extend([flag, str(value)])
    return output


def write_dataset_manifest(args, shard_count):
    if args.source_dataset == "grab":
        _write_grab_dataset_manifest(args, shard_count)
        return
    root = args.output_root.expanduser().resolve(); shards = [json.loads((root / "shards" / f"shard_{i:03d}" / "complete.json").read_text()) for i in range(shard_count)]
    shard_offsets = np.cumsum(
        [0, *[int(row["num_samples"]) for row in shards[:-1]]], dtype=np.int64
    )
    np.save(root / "shard_offsets.npy", shard_offsets)
    metadata_path = root / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as output:
        for shard_id in range(shard_count):
            shard_metadata = root / "shards" / f"shard_{shard_id:03d}" / "metadata.jsonl"
            with shard_metadata.open("r", encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    row["shard_id"] = shard_id
                    row["shard_local_index"] = int(row["dataset_index"])
                    row["dataset_index"] = int(shard_offsets[shard_id]) + int(
                        row["shard_local_index"]
                    )
                    output.write(json.dumps(row, sort_keys=True) + "\n")
    payload = {
        "dataset_format": FORMAT,
        "source_dataset": "DexGraspNet",
        "source_root": args.dexgraspnet_root.expanduser().resolve().as_posix(),
        "source_index_contract": (
            "Zero-based row in the concatenation of lexicographically sorted "
            "raw dexgraspnet/*.npy grasp arrays; legacy filter_row stores the same value."
        ),
        "storage": "sharded_npy_memmap",
        "default_training_view": "fused",
        "available_training_views": list(POINT_VIEWS),
        "normalization": {
            "point_scale_m": 1.0,
            "wrist_translation_scale_m": 1.0,
            "mano_pose_scale_rad": 1.0,
            "hand_joint_scale_rad": float(np.pi),
        },
        "coordinate_contract": {
            "physical_frame": "robodex_world_z_up",
            "dexgraspnet_source_up_alignment": {
                "core-*": "+Y to +Z via Rx(+90 deg)",
                "sem-*, mujoco-*, ddg-*": "source +Z remains world +Z",
            },
            "length_unit": "meter",
            "stored_points_normalized": False,
            "stored_targets_normalized": False,
            "bbox_translation": "object_partial_bbox_center_world",
            "network_translation_frame": "world_axes",
            "prediction_frame_after_restore": "robodex_world_z_up",
        },
        "num_shards": shard_count,
        "shard_offsets_array": "shard_offsets.npy",
        "num_samples": sum(row["num_samples"] for row in shards),
        "num_static_valid": sum(row.get("num_static_valid", 0) for row in shards),
        "selection": {
            "source": "all raw DexGraspNet grasp files",
            "num_objects": args.num_objects,
            "grasps_per_object": args.grasps_per_object,
            "seed": int(args.seed),
        },
        "split_names": ["train", "val"],
        "split_contract": {
            "unit": "DexGraspNet object_code",
            "val_object_ratio": float(args.val_object_ratio),
            "seed": int(args.split_seed),
        },
        "pointcloud_views": list(POINT_VIEWS),
        "static_validity": {
            "array": "static_data_valid",
            "contract": "Only rows equal to 1 may be consumed as static training data.",
        },
        "segmentation_supervision": {
            "input": "partial_points_<view>_world",
            "label": "point_semantic_<view> == 1",
            "gt_object_only": "object_partial_points_<view>_world",
            "gt_source": "simulator_instance_segmentation_at_initial_state",
            "excluded_scene_entities": ["robot_links", "goal_site"],
        },
        "contact_schema": _contact_schema(args),
        "bbox_contract": {
            "saved_field": "object_partial_bbox_center_<view>_world only",
            "formula": "center=(min+max)/2 over object_partial_points_<view>_world",
            "default_view": "fused",
            "object_mode": "use the saved fused GT object-only points and their saved center",
            "segmentation_mode": "compute center from the frozen segmentation prediction; do not use the GT center",
            "segmentation_cache_mode": "cache predicted object-only points and the center computed from those same points",
            "runtime": "compute center from the online fused segmentation prediction; simulator GT fields are unavailable and forbidden",
        },
        "capture_contract": {
            "protocol": "static grasp view capture",
        },
        "shards": shards,
    }
    (root / "dataset.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_grab_dataset_manifest(args, shard_count):
    root = args.output_root.expanduser().resolve()
    shards = [
        json.loads(
            (root / "shards" / f"shard_{i:03d}" / "complete.json").read_text()
        )
        for i in range(shard_count)
    ]
    shard_offsets = np.cumsum(
        [0, *[int(row["num_samples"]) for row in shards[:-1]]], dtype=np.int64
    )
    np.save(root / "shard_offsets.npy", shard_offsets)
    with (root / "metadata.jsonl").open("w", encoding="utf-8") as output:
        for shard_id in range(shard_count):
            path = root / "shards" / f"shard_{shard_id:03d}" / "metadata.jsonl"
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    row["shard_id"] = shard_id
                    row["shard_local_index"] = int(row["dataset_index"])
                    row["dataset_index"] = int(shard_offsets[shard_id]) + int(
                        row["shard_local_index"]
                    )
                    output.write(json.dumps(row, sort_keys=True) + "\n")
    payload = {
        "dataset_format": GRAB_FORMAT,
        "source_dataset": "GRAB",
        "source_root": args.grab_dataset_root.expanduser().resolve().as_posix(),
        "storage": "sharded_npy_memmap",
        "default_training_view": "fused",
        "available_training_views": list(POINT_VIEWS),
        "normalization": {
            "point_scale_m": 1.0,
            "wrist_translation_scale_m": 1.0,
            "mano_pose_scale_rad": 1.0,
        },
        "coordinate_contract": {
            "physical_frame": "robodex_world_z_up",
            "length_unit": "meter",
            "stored_points_normalized": False,
            "stored_targets_normalized": False,
            "grab_object_rotation": "GRAB row-vector rotation is transposed before composition",
            "scene_alignment": "object and MANO hand receive the same rigid transform",
            "approach_alignment": _approach_alignment_config(args),
        },
        "num_shards": shard_count,
        "shard_offsets_array": "shard_offsets.npy",
        "num_samples": sum(row["num_samples"] for row in shards),
        "num_static_valid": sum(row.get("num_static_valid", 0) for row in shards),
        "selection": {
            "num_objects": args.num_objects,
            "grasps_per_object": args.grasps_per_object,
            "seed": int(args.seed),
        },
        "split_names": ["train", "val"],
        "split_contract": "deterministic subject-level 90/10 split",
        "pointcloud_views": list(POINT_VIEWS),
        "static_validity": {
            "array": "static_data_valid",
            "contract": "Only rows equal to 1 may be consumed as static training data.",
        },
        "segmentation_supervision": {
            "input": "partial_points_<view>_world",
            "label": "point_semantic_<view> == 1",
            "gt_object_only": "object_partial_points_<view>_world",
            "gt_source": "simulator instance segmentation",
            "excluded_scene_entities": ["robot_links", "goal_site"],
        },
        "contact_schema": _contact_schema(args),
        "capture_contract": {
            "protocol": "static grasp view capture only",
        },
        "shards": shards,
    }
    (root / "dataset.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def _contact_schema(args):
    return {
        "targets": {
            "soft": "contact_target_<view>",
            "distance_m": "contact_distance_m_<view>",
            "binary": "contact_binary_<view>",
        },
        "views": list(POINT_VIEWS),
        "input": "partial_points_<view>_world",
        "frame": "robodex_world_z_up_raw_meters",
        "target": "scene_point_to_gt_mano_surface_soft_heatmap_object_points_only",
        "background_semantics": "non-object points have zero soft/binary contact and distance 1.0 m",
        "surface": "sampled_full_mano_mesh",
        "surface_sample_count": int(args.surface_sample_count),
        "target_formula": "exp(-(distance_m**2 / sigma_m**2)); zeroed when distance_m > d_max_m or point is not object",
        "sigma_m": float(args.contact_sigma_m),
        "d_max_m": float(args.contact_d_max_m),
        "binary_threshold_m": float(args.contact_binary_threshold_m),
    }


def _validate_approach_args(args, *, require_frame_offset=False):
    if require_frame_offset and args.approach_frame_offset <= 0:
        raise ValueError("--approach-frame-offset must be positive")
    if not -90.0 <= args.approach_cone_elevation_deg <= 90.0:
        raise ValueError("--approach-cone-elevation-deg must be in [-90, 90]")
    if not 0.0 <= args.approach_cone_half_angle_deg <= 180.0:
        raise ValueError("--approach-cone-half-angle-deg must be in [0, 180]")
    if args.min_approach_xy_m <= 0.0:
        raise ValueError("--min-approach-xy-m must be positive")


def _approach_alignment_config(args):
    if args.approach_yaw_deg is not None:
        return {
            "mode": "fixed_yaw",
            "fixed_yaw_deg": float(args.approach_yaw_deg),
        }
    return {
        "mode": "approach_cone",
        "direction_source": (
            f"Shadow Hand local {args.wrist_axis} axis directed toward the object; "
            "GRAB uses wrist-to-object/motion fallbacks"
        ),
        "roll_alignment": (
            "Shadow Hand palm (-local-y) aligned with projected world-down; "
            "GRAB preserves source roll via shortest-arc direction alignment"
        ),
        "grab_frame_offset": int(args.approach_frame_offset),
        "cone_axis_azimuth_deg": float(args.approach_azimuth_center_deg),
        "cone_axis_elevation_deg": float(args.approach_cone_elevation_deg),
        "cone_half_angle_deg": float(args.approach_cone_half_angle_deg),
        "sampling": "uniform solid angle; deterministic per sample and seed",
    }


def _make_transform(rotation, translation):
    result = np.eye(4, dtype=np.float32); result[:3, :3] = rotation; result[:3, 3] = translation; return result


def _transform_points(transform, points):
    return (np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


if __name__ == "__main__":
    main()
