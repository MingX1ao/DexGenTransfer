from __future__ import annotations

import argparse
import io
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import sample_surface_points, stable_seed, write_json
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, SPLIT_NAMES
from grasp_generator.datasets.view_sampling import (
    invert_transform,
    sample_visible_surface_points,
    transform_points,
)
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig
from grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 import (
    CONTACT_V7_FORMAT,
    FLOAT_KEYS_V5,
    INT_ARRAY_SHAPES,
    ManoSurfaceSampler,
    POINT_SEMANTIC_OBJECT,
    POINT_SEMANTIC_TABLE,
    WristSceneView,
    _bbox_center,
    _constrain_direction_to_palm_hemisphere,
    _create_arrays,
    _mano_global_orient_in_camera_frame,
    _nearest_distances,
    _normalize,
    sample_visible_scene_points,
)


GRAB_RIGHT_HAND_CONTACT_IDS = np.asarray([22, *range(41, 56)], dtype=np.int8)
OBJECT_NAME_MAP = {
    "alarmclock": "alarm_clock",
    "cubelarge": "cube_large",
    "cubemedium": "cube_medium",
    "cubesmall": "cube_small",
    "cylinderlarge": "cylinder_large",
    "cylindermedium": "cylinder_medium",
    "cylindersmall": "cylinder_small",
    "doorknob": "door_knob",
    "duck": "rubber_duck",
    "fryingpan": "pan",
    "gamecontroller": "ps_controller",
    "lightbulb": "light_bulb",
    "phone": "cell_phone",
    "piggybank": "piggy_bank",
    "pyramidlarge": "pyramid_large",
    "pyramidmedium": "pyramid_medium",
    "pyramidsmall": "pyramid_small",
    "spherelarge": "sphere_large",
    "spheremedium": "sphere_medium",
    "spheresmall": "sphere_small",
    "stanfordbunny": "stanford_bunny",
    "teapot": "utah_teapot",
    "toruslarge": "torus_large",
    "torusmedium": "torus_medium",
    "torussmall": "torus_small",
    "watch": "wristwatch",
    "waterbottle": "water_bottle",
    "wineglass": "wine_glass",
}


@dataclass(frozen=True)
class GrabSampleSpec:
    sample_index: int
    archive_path: Path
    member_name: str
    frame_index: int
    object_code: str
    subject_id: str
    motion_intent: str
    contact_vertex_count: int
    stable_region_start: int
    stable_region_end: int
    contact_window_ratio: float
    relative_translation_speed_m_s: float
    relative_rotation_speed_rad_s: float


@dataclass(frozen=True)
class StableFrameSelection:
    frame_index: int
    region_start: int
    region_end: int
    contact_window_ratio: float
    relative_translation_speed_m_s: float
    relative_rotation_speed_rad_s: float


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build v7-compatible MANO post-training data directly from GRAB zip archives."
    )
    parser.add_argument("--grab-root", type=Path, default=Path("data/githubRepo/GRAB"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--scene-num-points", type=int, default=8192)
    parser.add_argument("--object-num-points", type=int, default=2048)
    parser.add_argument("--full-num-points", type=int, default=2048)
    parser.add_argument("--frames-per-sequence", type=int, default=4)
    parser.add_argument("--min-right-contact-vertices", type=int, default=8)
    parser.add_argument("--stable-window-frames", type=int, default=24)
    parser.add_argument("--min-stable-region-frames", type=int, default=24)
    parser.add_argument("--stable-boundary-trim-frames", type=int, default=6)
    parser.add_argument("--stable-region-merge-gap-frames", type=int, default=12)
    parser.add_argument("--min-contact-window-ratio", type=float, default=0.8)
    parser.add_argument("--max-relative-translation-speed-m-s", type=float, default=0.10)
    parser.add_argument("--max-relative-rotation-speed-rad-s", type=float, default=1.5)
    parser.add_argument("--intents", nargs="*", default=None)
    parser.add_argument("--max-archives", type=int, default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--visibility-candidate-multiplier", type=int, default=32)
    parser.add_argument("--visibility-image-resolution", type=int, default=192)
    parser.add_argument("--side-camera-azimuth-center-deg", type=float, default=-90.0)
    parser.add_argument("--side-camera-azimuth-jitter-deg", type=float, default=25.0)
    parser.add_argument("--side-camera-elevation-min-deg", type=float, default=25.0)
    parser.add_argument("--side-camera-elevation-max-deg", type=float, default=50.0)
    parser.add_argument("--side-camera-distance-min-m", type=float, default=0.35)
    parser.add_argument("--side-camera-distance-max-m", type=float, default=0.55)
    parser.add_argument("--side-camera-target-jitter-m", type=float, default=0.025)
    parser.add_argument("--side-camera-palm-max-angle-deg", type=float, default=75.0)
    parser.add_argument("--roll-jitter-deg", type=float, default=5.0)
    parser.add_argument("--plane-size-min-m", type=float, default=0.25)
    parser.add_argument("--plane-size-max-m", type=float, default=0.35)
    parser.add_argument("--surface-sample-count", type=int, default=4096)
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.005)
    parser.add_argument("--distance-chunk-size", type=int, default=8192)
    parser.add_argument("--val-subject-ratio", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Build a small object-balanced dataset and validate the native GRAB world-frame contract.",
    )
    parser.add_argument("--smoke-objects", type=int, default=16)
    parser.add_argument("--smoke-grasps-per-object", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.smoke_test:
        _configure_smoke_test(args)
    elif args.output_root is None:
        raise ValueError("--output-root is required unless --smoke-test is set")
    metadata = build_dataset(args)
    print(f"Saved GRAB packed dataset to: {args.output_root.resolve()}")
    print(json.dumps({"num_samples": metadata["num_samples"], "split_schema": metadata["split_schema"]}, indent=2))
    if args.smoke_test:
        print(json.dumps({"smoke_validation": _validate_smoke_output(args.output_root)}, indent=2))


def _configure_smoke_test(args: argparse.Namespace) -> None:
    if args.output_root is None:
        args.output_root = Path("outputs/grasp_generator/grab_mano_world_v7_smoke")
    args.max_archives = 1
    args.max_samples = None
    args.scene_num_points = 512
    args.object_num_points = 256
    args.full_num_points = 256
    args.surface_sample_count = 512
    args.visibility_candidate_multiplier = 8
    args.visibility_image_resolution = 64
    args.overwrite = True


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    grab_root = args.grab_root.resolve()
    output_root = args.output_root.resolve()
    _validate_args(args, grab_root)
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    arrays_root = output_root / "arrays"
    arrays_root.mkdir(parents=True)

    specs, skipped_objects = _collect_specs(args, grab_root)
    if not specs:
        raise ValueError("no right-hand GRAB contact frames were selected")
    if args.smoke_test:
        _validate_smoke_selection(args, specs)
    split_by_subject = _make_subject_splits(
        specs, val_subject_ratio=float(args.val_subject_ratio), seed=int(args.split_seed)
    )
    _create_arrays(
        arrays_root=arrays_root,
        num_samples=len(specs),
        scene_num_points=int(args.scene_num_points),
        object_num_points=int(args.object_num_points),
        full_num_points=int(args.full_num_points),
    )
    arrays = {
        key: np.load(arrays_root / f"{key}.npy", mmap_mode="r+")
        for key in (*FLOAT_KEYS_V5, *INT_ARRAY_SHAPES)
    }
    mano_model = ManoModel(
        ManoModelConfig(mano_root=args.mano_asset_root.resolve(), mano_side="right", device="cpu")
    )
    surface_sampler = ManoSurfaceSampler(
        faces=mano_model.faces, sample_count=int(args.surface_sample_count)
    )
    normalizer = GraspDataNormalizer(
        point_scale_m=1.0,
        wrist_translation_scale_m=1.0,
        mano_pose_scale_rad=1.0,
        hand_joint_scale_rad=float(np.pi),
    )
    mesh_cache: dict[str, tuple[np.ndarray, np.ndarray, Path]] = {}
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[Path, str], list[GrabSampleSpec]] = {}
    for spec in specs:
        grouped.setdefault((spec.archive_path, spec.member_name), []).append(spec)
    progress = tqdm(total=len(specs), desc="Building GRAB v7", disable=bool(args.no_progress))
    for (archive_path, member_name), sequence_specs in grouped.items():
        sequence = _load_sequence(archive_path, member_name)
        for spec in sequence_specs:
            vertices, faces, mesh_path = _load_object_mesh(
                grab_root, spec.object_code, mesh_cache
            )
            row = _write_sample(
                args=args,
                arrays=arrays,
                normalizer=normalizer,
                mano_model=mano_model,
                surface_sampler=surface_sampler,
                vertices=vertices,
                faces=faces,
                mesh_path=mesh_path,
                sequence=sequence,
                spec=spec,
                split=split_by_subject[spec.subject_id],
            )
            rows.append(row)
            progress.update(1)
    progress.close()
    for array in arrays.values():
        array.flush()
    with (output_root / "metadata.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True) + "\n")

    split_ids = np.asarray(arrays["split_id"])
    split_counts = {
        name: int(np.count_nonzero(split_ids == index))
        for index, name in enumerate(SPLIT_NAMES)
    }
    metadata = {
        "dataset_format": CONTACT_V7_FORMAT,
        "storage": "npy_memmap",
        "source_dataset": "GRAB",
        "target_schema": "external_camera_frame_mano_wrist_translation_plus_mano_orient_and_hand_pose_45d",
        "point_frame": "randomized_side_camera_opencv",
        "target_frame": "randomized_side_camera_opencv",
        "world_frame": "native_grab_world_frame",
        "camera_frame_convention": "opencv_x_right_y_down_z_forward",
        "stored_value_schema": "raw_camera_frame_meters_and_radians",
        "grab_root": grab_root.as_posix(),
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": "right",
        "num_samples": len(specs),
        "num_points": int(args.scene_num_points),
        "scene_num_points": int(args.scene_num_points),
        "object_num_points": int(args.object_num_points),
        "full_num_points": int(args.full_num_points),
        "normalization": normalizer.config(),
        "float_keys": list(FLOAT_KEYS_V5),
        "int_keys": list(INT_ARRAY_SHAPES),
        "scene_sampling": {
            "mode": "area_uniform_visible_object_plus_xy_support_plane_in_native_grab_world",
            "scene_num_points": int(args.scene_num_points),
            "object_num_points": int(args.object_num_points),
            "semantics": {"object": POINT_SEMANTIC_OBJECT, "table": POINT_SEMANTIC_TABLE},
        },
        "frame_selection": {
            "criterion": "persistent_right_hand_contact_and_stable_hand_object_relative_motion",
            "right_hand_contact_ids": GRAB_RIGHT_HAND_CONTACT_IDS.astype(int).tolist(),
            "frames_per_sequence": int(args.frames_per_sequence),
            "min_right_contact_vertices": int(args.min_right_contact_vertices),
            "stable_window_frames": int(args.stable_window_frames),
            "min_stable_region_frames": int(args.min_stable_region_frames),
            "stable_boundary_trim_frames": int(args.stable_boundary_trim_frames),
            "stable_region_merge_gap_frames": int(args.stable_region_merge_gap_frames),
            "min_contact_window_ratio": float(args.min_contact_window_ratio),
            "max_relative_translation_speed_m_s": float(
                args.max_relative_translation_speed_m_s
            ),
            "max_relative_rotation_speed_rad_s": float(
                args.max_relative_rotation_speed_rad_s
            ),
            "representative": "minimum_normalized_relative_motion_per_stable_region",
            "intents": args.intents,
            "smoke_objects": int(args.smoke_objects) if args.smoke_test else None,
            "smoke_grasps_per_object": (
                int(args.smoke_grasps_per_object) if args.smoke_test else None
            ),
        },
        "contact_schema": {
            "target": "scene_point_to_gt_mano_full_mesh_surface_soft_heatmap_object_points_only",
            "surface": "full_mano_mesh",
            "sigma_m": float(args.contact_sigma_m),
            "d_max_m": float(args.contact_d_max_m),
            "binary_threshold_m": float(args.contact_binary_threshold_m),
        },
        "split_schema": {
            "strategy": "subject_holdout",
            "split_names": list(SPLIT_NAMES),
            "split_id_array": "split_id",
            "val_subject_ratio": float(args.val_subject_ratio),
            "split_seed": int(args.split_seed),
            "sample_counts": split_counts,
            "split_by_subject": split_by_subject,
        },
        "mano_generation": {
            "source": "GRAB_right_hand_MANO_parameters",
            "hand_pose_source": (
                "rhand.params.fullpose (45D axis-angle), converted from GRAB flat-hand-mean "
                "parameters to this project's non-flat MANO input convention"
            ),
            "betas": "zeros because GRAB personalized v_template assets are not included in this checkout",
            "hand_target": "zeros; retained only for legacy packed loader compatibility",
        },
        "object_meshes": {
            "source": "GRAB ContactDB STL meshes",
            "source_units": "millimeters",
            "stored_units": "meters",
            "skipped_missing_objects": sorted(skipped_objects),
        },
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


def _collect_specs(
    args: argparse.Namespace, grab_root: Path
) -> tuple[list[GrabSampleSpec], set[str]]:
    archives = sorted((grab_root / "data" / "grab").glob("*.zip"))
    if args.max_archives is not None:
        archives = archives[: int(args.max_archives)]
    available_meshes = {path.stem for path in (grab_root / "data" / "contactdb_object").glob("*.stl")}
    specs: list[GrabSampleSpec] = []
    skipped_objects: set[str] = set()
    sequence_count = 0
    smoke_object_order: list[str] = []
    smoke_counts: dict[str, int] = {}
    for archive_path in tqdm(archives, desc="Scanning GRAB archives", disable=bool(args.no_progress)):
        with zipfile.ZipFile(archive_path) as archive:
            members = sorted(name for name in archive.namelist() if name.endswith(".npz"))
            for member_name in members:
                if args.max_sequences is not None and sequence_count >= int(args.max_sequences):
                    return _reindex_specs(specs), skipped_objects
                sequence = _load_sequence_from_archive(archive, member_name)
                sequence_count += 1
                object_code = str(sequence["obj_name"])
                mesh_code = OBJECT_NAME_MAP.get(object_code, object_code)
                if mesh_code not in available_meshes:
                    skipped_objects.add(object_code)
                    continue
                motion_intent = str(sequence["motion_intent"])
                if args.intents and motion_intent not in set(args.intents):
                    continue
                contact = np.asarray(sequence["contact"]["object"], dtype=np.int8)
                right_counts = np.count_nonzero(
                    np.isin(contact, GRAB_RIGHT_HAND_CONTACT_IDS), axis=1
                )
                selected = _select_stable_contact_frames(
                    sequence,
                    right_counts=right_counts,
                    max_frames=int(args.frames_per_sequence),
                    min_count=int(args.min_right_contact_vertices),
                    window_frames=int(args.stable_window_frames),
                    min_region_frames=int(args.min_stable_region_frames),
                    boundary_trim_frames=int(args.stable_boundary_trim_frames),
                    merge_gap_frames=int(args.stable_region_merge_gap_frames),
                    min_contact_ratio=float(args.min_contact_window_ratio),
                    max_translation_speed=float(args.max_relative_translation_speed_m_s),
                    max_rotation_speed=float(args.max_relative_rotation_speed_rad_s),
                )
                for selection in selected:
                    if args.smoke_test:
                        if object_code not in smoke_counts:
                            if len(smoke_object_order) >= int(args.smoke_objects):
                                continue
                            smoke_object_order.append(object_code)
                            smoke_counts[object_code] = 0
                        if smoke_counts[object_code] >= int(args.smoke_grasps_per_object):
                            continue
                    specs.append(
                        GrabSampleSpec(
                            sample_index=len(specs),
                            archive_path=archive_path,
                            member_name=member_name,
                            frame_index=int(selection.frame_index),
                            object_code=object_code,
                            subject_id=str(sequence["sbj_id"]),
                            motion_intent=motion_intent,
                            contact_vertex_count=int(right_counts[selection.frame_index]),
                            stable_region_start=int(selection.region_start),
                            stable_region_end=int(selection.region_end),
                            contact_window_ratio=float(selection.contact_window_ratio),
                            relative_translation_speed_m_s=float(
                                selection.relative_translation_speed_m_s
                            ),
                            relative_rotation_speed_rad_s=float(
                                selection.relative_rotation_speed_rad_s
                            ),
                        )
                    )
                    if args.smoke_test:
                        smoke_counts[object_code] += 1
                        if (
                            len(smoke_object_order) == int(args.smoke_objects)
                            and all(
                                smoke_counts[code] >= int(args.smoke_grasps_per_object)
                                for code in smoke_object_order
                            )
                        ):
                            return _reindex_specs(specs), skipped_objects
                    if args.max_samples is not None and len(specs) >= int(args.max_samples):
                        return specs, skipped_objects
    return _reindex_specs(specs), skipped_objects


def _reindex_specs(specs: list[GrabSampleSpec]) -> list[GrabSampleSpec]:
    return [
        GrabSampleSpec(
            sample_index=index,
            archive_path=spec.archive_path,
            member_name=spec.member_name,
            frame_index=spec.frame_index,
            object_code=spec.object_code,
            subject_id=spec.subject_id,
            motion_intent=spec.motion_intent,
            contact_vertex_count=spec.contact_vertex_count,
            stable_region_start=spec.stable_region_start,
            stable_region_end=spec.stable_region_end,
            contact_window_ratio=spec.contact_window_ratio,
            relative_translation_speed_m_s=spec.relative_translation_speed_m_s,
            relative_rotation_speed_rad_s=spec.relative_rotation_speed_rad_s,
        )
        for index, spec in enumerate(specs)
    ]


def _select_stable_contact_frames(
    sequence: dict[str, Any],
    *,
    right_counts: np.ndarray,
    max_frames: int,
    min_count: int,
    window_frames: int,
    min_region_frames: int,
    boundary_trim_frames: int,
    merge_gap_frames: int,
    min_contact_ratio: float,
    max_translation_speed: float,
    max_rotation_speed: float,
) -> list[StableFrameSelection]:
    object_params = sequence["object"]["params"]
    hand_params = sequence["rhand"]["params"]
    object_translation = np.asarray(object_params["transl"], dtype=np.float64)
    object_rotation = Rotation.from_rotvec(
        np.asarray(object_params["global_orient"], dtype=np.float64)
    )
    hand_translation = np.asarray(hand_params["transl"], dtype=np.float64)
    hand_rotation = Rotation.from_rotvec(
        np.asarray(hand_params["global_orient"], dtype=np.float64)
    )
    relative_translation = object_rotation.inv().apply(hand_translation - object_translation)
    relative_rotation = object_rotation.inv() * hand_rotation
    framerate = float(sequence["framerate"])
    translation_speed = _centered_translation_speed(relative_translation, framerate)
    rotation_speed = _centered_rotation_speed(relative_rotation, framerate)
    contact_present = np.asarray(right_counts) >= int(min_count)
    contact_ratio = _centered_window_mean(contact_present.astype(np.float32), window_frames)
    stable = (
        contact_present
        & (contact_ratio >= float(min_contact_ratio))
        & (translation_speed <= float(max_translation_speed))
        & (rotation_speed <= float(max_rotation_speed))
    )
    regions = _merge_regions(_true_regions(stable), max_gap=int(merge_gap_frames))
    candidates: list[StableFrameSelection] = []
    translation_scale = max(float(max_translation_speed), 1e-8)
    rotation_scale = max(float(max_rotation_speed), 1e-8)
    for start, end in regions:
        region_stable_frames = np.flatnonzero(stable[start:end]) + start
        if region_stable_frames.size < int(min_region_frames):
            continue
        trim = min(int(boundary_trim_frames), max(0, (end - start - 1) // 2))
        inner_start = start + trim
        inner_end = end - trim
        if inner_start >= inner_end:
            continue
        frames = region_stable_frames[
            (region_stable_frames >= inner_start) & (region_stable_frames < inner_end)
        ]
        if frames.size == 0:
            continue
        motion_score = (
            translation_speed[frames] / translation_scale
            + rotation_speed[frames] / rotation_scale
            + (1.0 - contact_ratio[frames])
        )
        frame = int(frames[int(np.argmin(motion_score))])
        candidates.append(
            StableFrameSelection(
                frame_index=frame,
                region_start=int(start),
                region_end=int(end - 1),
                contact_window_ratio=float(contact_ratio[frame]),
                relative_translation_speed_m_s=float(translation_speed[frame]),
                relative_rotation_speed_rad_s=float(rotation_speed[frame]),
            )
        )
    candidates.sort(
        key=lambda item: (
            item.relative_translation_speed_m_s / translation_scale
            + item.relative_rotation_speed_rad_s / rotation_scale
            + 1.0 - item.contact_window_ratio,
            item.frame_index,
        )
    )
    return sorted(candidates[: int(max_frames)], key=lambda item: item.frame_index)


def _centered_translation_speed(points: np.ndarray, framerate: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    speed = np.zeros(points.shape[0], dtype=np.float64)
    if points.shape[0] <= 1:
        return speed
    speed[0] = np.linalg.norm(points[1] - points[0]) * framerate
    speed[-1] = np.linalg.norm(points[-1] - points[-2]) * framerate
    if points.shape[0] > 2:
        speed[1:-1] = np.linalg.norm(points[2:] - points[:-2], axis=1) * framerate * 0.5
    return speed.astype(np.float32)


def _centered_rotation_speed(rotations: Rotation, framerate: float) -> np.ndarray:
    count = len(rotations)
    speed = np.zeros(count, dtype=np.float64)
    if count <= 1:
        return speed
    speed[0] = np.linalg.norm((rotations[0].inv() * rotations[1]).as_rotvec()) * framerate
    speed[-1] = np.linalg.norm((rotations[-2].inv() * rotations[-1]).as_rotvec()) * framerate
    if count > 2:
        delta = rotations[:-2].inv() * rotations[2:]
        speed[1:-1] = np.linalg.norm(delta.as_rotvec(), axis=1) * framerate * 0.5
    return speed.astype(np.float32)


def _centered_window_mean(values: np.ndarray, window_frames: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    window = max(1, int(window_frames))
    left = (window - 1) // 2
    right = window // 2
    padded = np.pad(values, (left, right), mode="constant")
    cumulative = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(padded)])
    return ((cumulative[window:] - cumulative[:-window]) / float(window)).astype(np.float32)


def _true_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(np.asarray(mask, dtype=np.int8), (1, 1), mode="constant")
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _merge_regions(
    regions: list[tuple[int, int]], *, max_gap: int
) -> list[tuple[int, int]]:
    if not regions:
        return []
    merged = [regions[0]]
    for start, end in regions[1:]:
        previous_start, previous_end = merged[-1]
        if start - previous_end <= int(max_gap):
            merged[-1] = (previous_start, end)
        else:
            merged.append((start, end))
    return merged


def _load_sequence(archive_path: Path, member_name: str) -> dict[str, Any]:
    with zipfile.ZipFile(archive_path) as archive:
        return _load_sequence_from_archive(archive, member_name)


def _load_sequence_from_archive(
    archive: zipfile.ZipFile, member_name: str
) -> dict[str, Any]:
    with archive.open(member_name) as source:
        payload = io.BytesIO(source.read())
    with np.load(payload, allow_pickle=True) as packed:
        return {key: packed[key].item() for key in packed.files}


def _load_object_mesh(
    grab_root: Path,
    object_code: str,
    cache: dict[str, tuple[np.ndarray, np.ndarray, Path]],
) -> tuple[np.ndarray, np.ndarray, Path]:
    if object_code in cache:
        return cache[object_code]
    import trimesh

    mesh_code = OBJECT_NAME_MAP.get(object_code, object_code)
    mesh_path = grab_root / "data" / "contactdb_object" / f"{mesh_code}.stl"
    mesh = trimesh.load_mesh(mesh_path, process=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float32) * np.float32(0.001)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    cache[object_code] = (vertices, faces, mesh_path)
    return cache[object_code]


def _write_sample(
    *,
    args: argparse.Namespace,
    arrays: dict[str, np.memmap],
    normalizer: GraspDataNormalizer,
    mano_model: ManoModel,
    surface_sampler: ManoSurfaceSampler,
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh_path: Path,
    sequence: dict[str, Any],
    spec: GrabSampleSpec,
    split: str,
) -> dict[str, Any]:
    index = int(spec.sample_index)
    frame = int(spec.frame_index)
    obj_params = sequence["object"]["params"]
    hand_params = sequence["rhand"]["params"]
    world_t_object = _make_transform(
        obj_params["global_orient"][frame], obj_params["transl"][frame]
    )
    orient_world = np.asarray(hand_params["global_orient"][frame], dtype=np.float32).reshape(3)
    world_r_hand = Rotation.from_rotvec(orient_world).as_matrix().astype(np.float32)
    root_world = np.asarray(hand_params["transl"][frame], dtype=np.float32).reshape(3)
    grab_flat_hand_pose = np.asarray(
        hand_params["fullpose"][frame], dtype=np.float32
    ).reshape(45)
    # GRAB reconstructs its hand parameters with flat_hand_mean=True, while the
    # project's MANO wrapper uses the model mean. Subtract it to preserve the
    # same physical articulation under the project's convention.
    mano_pose_mean = (
        mano_model._mano.pose_mean.detach().cpu().numpy().astype(np.float32).reshape(48)[3:]
    )
    hand_pose = (grab_flat_hand_pose - mano_pose_mean).astype(np.float32)
    betas = np.zeros(10, dtype=np.float32)
    mano_world = mano_model.forward(
        global_orient=orient_world, hand_pose=hand_pose, betas=betas, transl=root_world
    )
    wrist_world = np.asarray(mano_world["joints"][0, 0], dtype=np.float32)
    world_vertices = transform_points(world_t_object, vertices)
    view = _make_native_world_view(
        args=args,
        world_vertices=world_vertices,
        wrist_world=wrist_world,
        world_r_hand=world_r_hand,
        seed=stable_seed(args.seed, spec.member_name, frame, "native_world_view"),
    )
    scene = sample_visible_scene_points(
        vertices=world_vertices,
        faces=faces,
        scale=1.0,
        view=view,
        num_points=int(args.scene_num_points),
        candidate_multiplier=int(args.visibility_candidate_multiplier),
        image_resolution=int(args.visibility_image_resolution),
        plane_size_m=view.plane_size_m,
        seed=stable_seed(args.seed, spec.member_name, frame, "scene"),
    )
    object_partial_world = sample_visible_surface_points(
        world_vertices,
        faces,
        scale=1.0,
        view_origin_object=view.camera_origin_object,
        num_points=int(args.object_num_points),
        seed=stable_seed(args.seed, spec.member_name, frame, "object_partial"),
    )
    full_points_world = sample_surface_points(
        world_vertices,
        faces,
        scale=1.0,
        num_points=int(args.full_num_points),
        seed=stable_seed(args.seed, spec.member_name, frame, "full"),
    )
    camera_t_world = view.camera_T_object
    scene_world = np.asarray(scene["points_object"], dtype=np.float32)
    semantics = np.asarray(scene["semantic"], dtype=np.int64)
    scene_camera = transform_points(camera_t_world, scene_world)
    object_partial_camera = transform_points(camera_t_world, object_partial_world)
    full_points_camera = transform_points(camera_t_world, full_points_world)

    wrist_camera = transform_points(camera_t_world, wrist_world.reshape(1, 3)).reshape(3)
    orient_camera = _mano_global_orient_in_camera_frame(
        camera_t_object=camera_t_world, mano_global_orient_object=orient_world
    )
    grasp_pose = np.concatenate([wrist_camera, orient_camera]).astype(np.float32)
    grasp_target = np.concatenate([grasp_pose, hand_pose]).astype(np.float32)
    hand_surface_camera = surface_sampler.sample(
        transform_points(camera_t_world, np.asarray(mano_world["vertices"][0], dtype=np.float32))
    )
    nearest = _nearest_distances(
        scene_camera, hand_surface_camera, point_chunk_size=int(args.distance_chunk_size)
    )
    object_mask = semantics == POINT_SEMANTIC_OBJECT
    contact_target = np.exp(-np.square(nearest) / float(args.contact_sigma_m) ** 2)
    contact_target = np.where(nearest <= float(args.contact_d_max_m), contact_target, 0.0)
    contact_target = np.where(object_mask, contact_target, 0.0).astype(np.float32)
    contact_binary = (
        (nearest <= float(args.contact_binary_threshold_m)) & object_mask
    ).astype(np.float32)
    contact_distance = np.where(object_mask, nearest, np.float32(1.0)).astype(np.float32)

    arrays["partial_points"][index] = normalizer.normalize_points(scene_camera)
    arrays["full_points"][index] = normalizer.normalize_points(full_points_camera)
    arrays["wrist_translation"][index] = wrist_camera
    arrays["mano_orient"][index] = orient_camera
    arrays["grasp_pose"][index] = grasp_pose
    arrays["hand_pose"][index] = hand_pose
    arrays["mano_betas"][index] = betas
    arrays["grasp_target"][index] = grasp_target
    arrays["hand_target"][index] = np.zeros(22, dtype=np.float32)
    arrays["scale"][index] = np.float32(1.0)
    arrays["contact_target"][index] = contact_target
    arrays["contact_distance_m"][index] = contact_distance
    arrays["contact_binary"][index] = contact_binary
    arrays["scene_points_object"][index] = scene_world
    arrays["object_partial_points_camera"][index] = object_partial_camera
    arrays["full_points_object"][index] = full_points_world
    arrays["object_T_camera"][index] = view.object_T_camera
    arrays["camera_T_object"][index] = view.camera_T_object
    arrays["object_T_wrist"][index] = _make_matrix(world_r_hand, wrist_world)
    arrays["wrist_T_camera"][index] = invert_transform(arrays["object_T_wrist"][index]) @ view.object_T_camera
    arrays["object_partial_center_camera"][index] = _bbox_center(object_partial_camera)
    arrays["full_object_center_camera"][index] = _bbox_center(full_points_camera)
    arrays["camera_origin_object"][index] = view.camera_origin_object
    arrays["camera_forward_object"][index] = view.camera_forward_object
    arrays["plane_center_object"][index] = view.plane_center_object
    arrays["plane_normal_object"][index] = view.plane_normal_object
    arrays["mano_global_orient_object"][index] = orient_world
    arrays["mano_root_translation_object"][index] = root_world
    arrays["mano_wrist_translation_object"][index] = wrist_world
    arrays["mano_pose_object"][index] = np.concatenate([orient_world, hand_pose])
    arrays["grasp_index"][index] = frame
    arrays["split_id"][index] = SPLIT_NAMES.index(split)
    arrays["point_semantic"][index] = semantics

    return {
        "dataset_index": index,
        "object_code": spec.object_code,
        "grasp_index": frame,
        "source_frame_index": frame,
        "subject_id": spec.subject_id,
        "motion_intent": spec.motion_intent,
        "source_archive": spec.archive_path.name,
        "source_member": spec.member_name,
        "mesh_path": mesh_path.relative_to(args.grab_root.resolve()).as_posix(),
        "split": split,
        "scale": 1.0,
        "grab_right_contact_vertex_count": spec.contact_vertex_count,
        "stable_region_start_frame": spec.stable_region_start,
        "stable_region_end_frame": spec.stable_region_end,
        "stable_region_duration_s": float(
            (spec.stable_region_end - spec.stable_region_start + 1)
            / float(sequence["framerate"])
        ),
        "contact_window_ratio": spec.contact_window_ratio,
        "relative_translation_speed_m_s": spec.relative_translation_speed_m_s,
        "relative_rotation_speed_rad_s": spec.relative_rotation_speed_rad_s,
        "object_point_ratio": float(np.mean(object_mask)),
        "contact_max": float(contact_target.max()),
        "contact_mean": float(contact_target.mean()),
        "grab_world_T_object": world_t_object.astype(float).tolist(),
        "grab_mano_global_orient_world": orient_world.astype(float).tolist(),
        "grab_mano_root_translation_world": root_world.astype(float).tolist(),
        "object_world_min_z_m": float(np.min(world_vertices[:, 2])),
        "frame_contract": (
            "partial_points/full_points and grasp_target are in a randomized external side-camera frame; "
            "debug arrays with _object suffix are in the native GRAB world frame."
        ),
    }


def _make_native_world_view(
    *,
    args: argparse.Namespace,
    world_vertices: np.ndarray,
    wrist_world: np.ndarray,
    world_r_hand: np.ndarray,
    seed: int,
) -> WristSceneView:
    rng = np.random.default_rng(seed)
    object_center = np.asarray(world_vertices, dtype=np.float32).mean(axis=0)
    target_jitter = rng.uniform(
        -float(args.side_camera_target_jitter_m),
        float(args.side_camera_target_jitter_m),
        size=3,
    ).astype(np.float32)
    target_jitter[2] *= np.float32(0.5)
    camera_target = object_center + target_jitter
    azimuth = float(
        np.deg2rad(args.side_camera_azimuth_center_deg)
        + rng.uniform(
            -np.deg2rad(args.side_camera_azimuth_jitter_deg),
            np.deg2rad(args.side_camera_azimuth_jitter_deg),
        )
    )
    elevation = float(
        rng.uniform(
            np.deg2rad(args.side_camera_elevation_min_deg),
            np.deg2rad(args.side_camera_elevation_max_deg),
        )
    )
    distance = float(
        rng.uniform(args.side_camera_distance_min_m, args.side_camera_distance_max_m)
    )
    camera_direction = np.asarray(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        dtype=np.float32,
    )
    palm_direction = _normalize(-np.asarray(world_r_hand, dtype=np.float32)[:, 1])
    camera_direction = _constrain_direction_to_palm_hemisphere(
        camera_direction,
        palm_direction=palm_direction,
        max_angle_rad=float(np.deg2rad(args.side_camera_palm_max_angle_deg)),
    )
    camera_origin = camera_target + np.float32(distance) * camera_direction
    forward = _normalize(camera_target - camera_origin)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) <= 1e-8:
        right = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    right = _normalize(right)
    up = _normalize(np.cross(right, forward))
    world_r_camera = np.stack([right, -up, forward], axis=1).astype(np.float32)
    roll = float(rng.uniform(-np.deg2rad(args.roll_jitter_deg), np.deg2rad(args.roll_jitter_deg)))
    world_r_camera = (
        world_r_camera @ Rotation.from_rotvec([0.0, 0.0, roll]).as_matrix().astype(np.float32)
    ).astype(np.float32)
    world_t_camera = _make_matrix(world_r_camera, camera_origin)
    camera_t_world = invert_transform(world_t_camera)
    world_t_wrist = _make_matrix(world_r_hand, wrist_world)
    plane_center = np.asarray(
        [object_center[0], object_center[1], float(np.min(world_vertices[:, 2]))],
        dtype=np.float32,
    )
    return WristSceneView(
        object_T_camera=world_t_camera,
        camera_T_object=camera_t_world,
        object_T_wrist=world_t_wrist,
        wrist_T_camera=invert_transform(world_t_wrist) @ world_t_camera,
        camera_origin_object=camera_origin,
        camera_forward_object=world_r_camera[:, 2].copy(),
        plane_center_object=plane_center,
        plane_normal_object=world_up,
        plane_size_m=float(rng.uniform(args.plane_size_min_m, args.plane_size_max_m)),
        camera_offset_m=distance,
        camera_position_jitter_object=target_jitter,
        view_jitter_rotvec=np.asarray([azimuth, elevation, 0.0], dtype=np.float32),
        roll_jitter_rad=roll,
    )


def _make_transform(rotvec: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return _make_matrix(
        Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float32).reshape(3)).as_matrix(),
        translation,
    )


def _make_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float32).reshape(3)
    return transform


def _make_subject_splits(
    specs: list[GrabSampleSpec], *, val_subject_ratio: float, seed: int
) -> dict[str, str]:
    subjects = sorted({spec.subject_id for spec in specs})
    rng = np.random.default_rng(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)
    val_count = min(len(subjects) - 1, max(1, int(round(len(subjects) * val_subject_ratio))))
    val_subjects = set(shuffled[:val_count])
    return {subject: "val" if subject in val_subjects else "train" for subject in subjects}


def _validate_smoke_selection(
    args: argparse.Namespace, specs: list[GrabSampleSpec]
) -> None:
    counts: dict[str, int] = {}
    for spec in specs:
        counts[spec.object_code] = counts.get(spec.object_code, 0) + 1
    expected_objects = int(args.smoke_objects)
    expected_grasps = int(args.smoke_grasps_per_object)
    valid = {code: count for code, count in counts.items() if count >= expected_grasps}
    if len(valid) != expected_objects or any(count != expected_grasps for count in valid.values()):
        raise ValueError(
            "smoke selection could not satisfy "
            f"{expected_objects} objects x {expected_grasps} grasps; selected={counts}. "
            "Increase --max-archives or lower the smoke selection counts."
        )


def _validate_smoke_output(output_root: Path) -> dict[str, Any]:
    arrays_root = Path(output_root) / "arrays"
    camera_t_object = np.load(arrays_root / "camera_T_object.npy", mmap_mode="r")
    object_t_camera = np.load(arrays_root / "object_T_camera.npy", mmap_mode="r")
    object_t_wrist = np.load(arrays_root / "object_T_wrist.npy", mmap_mode="r")
    root_world = np.load(arrays_root / "mano_root_translation_object.npy", mmap_mode="r")
    wrist_world = np.load(arrays_root / "mano_wrist_translation_object.npy", mmap_mode="r")
    wrist_camera = np.load(arrays_root / "wrist_translation.npy", mmap_mode="r")
    scene_world = np.load(arrays_root / "scene_points_object.npy", mmap_mode="r")
    scene_camera = np.load(arrays_root / "partial_points.npy", mmap_mode="r")
    plane_center = np.load(arrays_root / "plane_center_object.npy", mmap_mode="r")
    plane_normal = np.load(arrays_root / "plane_normal_object.npy", mmap_mode="r")
    rows = [
        json.loads(line)
        for line in (Path(output_root) / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    object_counts: dict[str, int] = {}
    for row in rows:
        code = str(row["object_code"])
        object_counts[code] = object_counts.get(code, 0) + 1
    identity = np.eye(4, dtype=np.float32)
    inverse_error = float(
        np.max(np.abs(np.asarray(camera_t_object) @ np.asarray(object_t_camera) - identity))
    )
    wrist_error = float(
        np.max(
            np.abs(
                transform_points(camera_t_object[0], wrist_world[0].reshape(1, 3)).reshape(3)
                - wrist_camera[0]
            )
        )
    )
    scene_error = float(
        np.max(
            np.abs(
                transform_points(camera_t_object[0], scene_world[0])
                - scene_camera[0]
            )
        )
    )
    wrist_transform_error = float(
        np.max(np.abs(np.asarray(object_t_wrist)[:, :3, 3] - np.asarray(wrist_world)))
    )
    root_source_error = float(
        np.max(
            np.abs(
                np.asarray(root_world)
                - np.asarray(
                    [row["grab_mano_root_translation_world"] for row in rows],
                    dtype=np.float32,
                )
            )
        )
    )
    plane_normal_error = float(
        np.max(
            np.abs(
                np.asarray(plane_normal)
                - np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
            )
        )
    )
    plane_height_error = float(
        np.max(
            np.abs(
                np.asarray(plane_center)[:, 2]
                - np.asarray([row["object_world_min_z_m"] for row in rows], dtype=np.float32)
            )
        )
    )
    tolerance = 1e-5
    errors = {
        "camera_inverse_max_abs": inverse_error,
        "mano_wrist_camera_max_abs_m": wrist_error,
        "scene_camera_max_abs_m": scene_error,
        "object_T_wrist_translation_max_abs_m": wrist_transform_error,
        "mano_root_matches_GRAB_world_max_abs_m": root_source_error,
        "xy_plane_normal_max_abs": plane_normal_error,
        "xy_plane_object_min_z_max_abs_m": plane_height_error,
    }
    if any(value > tolerance for value in errors.values()):
        raise ValueError(f"native GRAB world smoke validation failed: {errors}")
    return {
        "sample_count": len(rows),
        "object_count": len(object_counts),
        "grasps_by_object": object_counts,
        "world_frame": "native_grab_world_frame",
        "tolerance": tolerance,
        **errors,
    }


def _validate_args(args: argparse.Namespace, grab_root: Path) -> None:
    if not (grab_root / "data" / "grab").is_dir():
        raise FileNotFoundError(f"missing GRAB archive directory: {grab_root / 'data' / 'grab'}")
    if not (grab_root / "data" / "contactdb_object").is_dir():
        raise FileNotFoundError("missing GRAB ContactDB meshes")
    for name in ("scene_num_points", "object_num_points", "full_num_points", "frames_per_sequence"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if int(args.min_right_contact_vertices) <= 0:
        raise ValueError("--min-right-contact-vertices must be positive")
    for name in (
        "stable_window_frames",
        "min_stable_region_frames",
        "stable_region_merge_gap_frames",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if int(args.stable_boundary_trim_frames) < 0:
        raise ValueError("--stable-boundary-trim-frames must be non-negative")
    if not 0.0 < float(args.min_contact_window_ratio) <= 1.0:
        raise ValueError("--min-contact-window-ratio must be in (0, 1]")
    if float(args.max_relative_translation_speed_m_s) <= 0.0:
        raise ValueError("--max-relative-translation-speed-m-s must be positive")
    if float(args.max_relative_rotation_speed_rad_s) <= 0.0:
        raise ValueError("--max-relative-rotation-speed-rad-s must be positive")
    if int(args.smoke_objects) <= 0 or int(args.smoke_grasps_per_object) <= 0:
        raise ValueError("--smoke-objects and --smoke-grasps-per-object must be positive")
    if not 0.0 < float(args.val_subject_ratio) < 1.0:
        raise ValueError("--val-subject-ratio must be between 0 and 1")


if __name__ == "__main__":
    main()
