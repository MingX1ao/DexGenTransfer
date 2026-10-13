from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch
import trimesh

from grasp_generator.retargeting.mano_model import create_mano_model_quietly


DATASET_FORMAT = "grab_mano_approach_pregrasp_grasp_lift_v6"
LEFT_HAND_CONTACT_IDS = np.asarray([21, *range(26, 41)], dtype=np.int8)
RIGHT_HAND_CONTACT_IDS = np.asarray([22, *range(41, 56)], dtype=np.int8)
MANO_PARAM_KEYS = ("global_orient", "hand_pose", "transl", "fullpose")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the first approach-contact-lift segment from every GRAB sequence. "
            "All motion intents are considered."
        )
    )
    parser.add_argument(
        "--grab-root",
        type=Path,
        default=Path("data/githubRepo/GRAB"),
        help="GRAB repository containing data/grab/grab__s*.zip.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--mano-asset-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--approach-seconds", type=float, default=3.0)
    parser.add_argument("--grasp-height-m", type=float, default=0.005)
    parser.add_argument("--lift-height-m", type=float, default=0.05)
    parser.add_argument("--stable-frames", type=int, default=20)
    parser.add_argument(
        "--initial-trim-frames",
        type=int,
        default=60,
        help="Discard this many source frames containing GRAB's initial body reset.",
    )
    parser.add_argument(
        "--post-lift-seconds",
        type=float,
        default=0.0,
        help="Optional trajectory duration retained after the first lifted frame.",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Limit source sequences for a quick smoke run.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def first_stable_true(mask: np.ndarray, stable_frames: int, start: int = 0) -> int | None:
    """Return the beginning of the first run with at least stable_frames true values."""
    values = np.asarray(mask, dtype=bool).reshape(-1)
    start = max(0, int(start))
    if stable_frames < 1:
        raise ValueError("stable_frames must be positive")
    if start + stable_frames > values.size:
        return None
    hits = np.convolve(
        values[start:].astype(np.int16),
        np.ones(stable_frames, dtype=np.int16),
        mode="valid",
    )
    indices = np.flatnonzero(hits == stable_frames)
    return None if indices.size == 0 else start + int(indices[0])


def detect_segment(
    sequence: dict[str, object],
    *,
    approach_seconds: float,
    grasp_height_m: float,
    lift_height_m: float,
    stable_frames: int,
    initial_trim_frames: int,
    post_lift_seconds: float,
) -> tuple[dict[str, int | str | float] | None, str | None]:
    fps = float(sequence["framerate"])
    contact = np.asarray(sequence["contact"]["object"])
    left_contact = np.isin(contact, LEFT_HAND_CONTACT_IDS).any(axis=1)
    right_contact = np.isin(contact, RIGHT_HAND_CONTACT_IDS).any(axis=1)
    pregrasp_frame = first_stable_true(
        right_contact, stable_frames, start=initial_trim_frames
    )
    if pregrasp_frame is None:
        return None, "no_stable_right_hand_contact"

    object_translation = np.asarray(sequence["object"]["params"]["transl"], dtype=np.float64)
    table_translation = np.asarray(sequence["table"]["params"]["transl"], dtype=np.float64)
    relative_height = object_translation[:, 2] - table_translation[:, 2]
    # A short initial median is less sensitive to single-frame mocap noise than frame zero.
    baseline_frames = min(relative_height.size, max(stable_frames, int(round(0.25 * fps))))
    initial_height = float(np.median(relative_height[:baseline_frames]))
    grasped = (relative_height >= initial_height + float(grasp_height_m)) & right_contact
    grasp_frame = first_stable_true(
        grasped, stable_frames, start=pregrasp_frame + 1
    )
    if grasp_frame is None:
        return None, "no_grasp_after_pregrasp"

    lifted = relative_height >= initial_height + float(lift_height_m)
    lift_frame = first_stable_true(lifted, stable_frames, start=grasp_frame + 1)
    if lift_frame is None:
        return None, "no_lift_after_grasp"

    approach_frames = int(round(approach_seconds * fps))
    approach_start = max(initial_trim_frames, pregrasp_frame - approach_frames)
    post_lift_frames = int(round(post_lift_seconds * fps))
    segment_end = min(relative_height.size, lift_frame + post_lift_frames + 1)

    if left_contact[approach_start:segment_end].any():
        return None, "left_hand_contact_during_interaction"

    return {
        "approach_start": approach_start,
        "pregrasp_frame": pregrasp_frame,
        "grasp_frame": grasp_frame,
        "lift_frame": lift_frame,
        "segment_end": segment_end,
        "pregrasp_index": pregrasp_frame - approach_start,
        "grasp_index": grasp_frame - approach_start,
        "lift_index": lift_frame - approach_start,
        "active_hand": "right",
        "initial_relative_height_m": initial_height,
        "grasp_relative_height_m": float(relative_height[grasp_frame]),
        "lift_relative_height_m": float(relative_height[lift_frame]),
    }, None


def load_sequence(raw_npz: bytes) -> dict[str, object]:
    with np.load(BytesIO(raw_npz), allow_pickle=True) as archive:
        return {
            key: archive[key].item() if archive[key].shape == () else archive[key]
            for key in archive.files
        }


def load_hand_vtemp_file(path: Path) -> np.ndarray:
    mesh = trimesh.load(path, process=False)
    return validate_hand_vtemp(mesh, path.as_posix())


def validate_hand_vtemp(mesh, source: str) -> np.ndarray:
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh()
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if vertices.shape != (778, 3):
        raise ValueError(f"invalid MANO v_template in {source}: {vertices.shape}")
    return vertices


def load_grab_hand_vtemp(grab_root: Path, relative_path: str) -> np.ndarray:
    candidates = (grab_root / "data" / relative_path, grab_root / relative_path)
    for path in candidates:
        if path.is_file():
            return load_hand_vtemp_file(path)

    archive_path = grab_root / "data" / "tools__subject_meshes.zip"
    member = f"subject_meshes/{Path(relative_path).name}"
    if archive_path.is_file():
        with zipfile.ZipFile(archive_path) as archive:
            try:
                payload = archive.read(member)
            except KeyError as error:
                raise FileNotFoundError(
                    f"missing {member} in GRAB subject-mesh archive: {archive_path}"
                ) from error
        mesh = trimesh.load(BytesIO(payload), file_type="ply", process=False)
        return validate_hand_vtemp(mesh, f"{archive_path}:{member}")

    searched = ", ".join(path.as_posix() for path in candidates)
    raise FileNotFoundError(
        f"missing GRAB personalized hand template {relative_path!r}; searched: {searched} "
        f"and {archive_path}. Download GRAB's subject_meshes assets before building "
        "this dataset."
    )


def create_right_mano_model(mano_asset_root: Path, v_template: np.ndarray):
    return create_mano_model_quietly(
        model_path=(mano_asset_root / "models").as_posix(),
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=True,
        batch_size=1,
        v_template=torch.from_numpy(v_template),
    ).cpu()


@torch.no_grad()
def static_grasp_data(
    sequence: dict[str, object], segment: dict[str, int | str | float], mano_model
) -> dict[str, np.ndarray]:
    frame = int(segment["grasp_frame"])
    hand_params = sequence["rhand"]["params"]
    global_orient = np.asarray(hand_params["global_orient"][frame], dtype=np.float32).reshape(3)
    hand_pose = np.asarray(hand_params["fullpose"][frame], dtype=np.float32).reshape(45)
    root_translation = np.asarray(hand_params["transl"][frame], dtype=np.float32).reshape(3)
    output = mano_model(
        global_orient=torch.from_numpy(global_orient.reshape(1, 3)),
        hand_pose=torch.from_numpy(hand_pose.reshape(1, 45)),
        transl=torch.from_numpy(root_translation.reshape(1, 3)),
    )
    wrist_translation = (
        output.joints[0, 0].detach().cpu().numpy().astype(np.float32).reshape(3)
    )
    grasp_pose = np.concatenate([wrist_translation, global_orient]).astype(np.float32)
    grasp_target = np.concatenate([grasp_pose, hand_pose]).astype(np.float32)
    object_params = sequence["object"]["params"]
    return {
        "wrist_translation_world": wrist_translation,
        "mano_global_orient_world": global_orient,
        "mano_root_translation_world": root_translation,
        "mano_wrist_translation_world": wrist_translation.copy(),
        "mano_hand_pose": hand_pose,
        "mano_betas": np.zeros(10, dtype=np.float32),
        "grasp_pose_world": grasp_pose,
        "grasp_target_world": grasp_target,
        "object_global_orient_world": np.asarray(
            object_params["global_orient"][frame], dtype=np.float32
        ).reshape(3),
        "object_translation_world": np.asarray(
            object_params["transl"][frame], dtype=np.float32
        ).reshape(3),
    }


def save_segment(
    output_path: Path,
    sequence: dict[str, object],
    segment: dict[str, int | str | float],
    static_grasp: dict[str, np.ndarray],
    right_vtemp: np.ndarray,
    *,
    source_archive: str,
    source_member: str,
) -> None:
    start = int(segment["approach_start"])
    end = int(segment["segment_end"])
    arrays: dict[str, np.ndarray] = {}
    params = sequence["rhand"]["params"]
    for key in MANO_PARAM_KEYS:
        arrays[f"rhand_{key}"] = np.asarray(params[key][start:end], dtype=np.float32)

    arrays.update(
        {
            "object_global_orient": np.asarray(
                sequence["object"]["params"]["global_orient"][start:end], dtype=np.float32
            ),
            "object_transl": np.asarray(sequence["object"]["params"]["transl"][start:end], dtype=np.float32),
            "table_global_orient": np.asarray(
                sequence["table"]["params"]["global_orient"][start:end], dtype=np.float32
            ),
            "table_transl": np.asarray(sequence["table"]["params"]["transl"][start:end], dtype=np.float32),
            # Preserve GRAB's categorical contact contract: 0 is no contact and
            # 1..55 identify the contacting SMPL-X body part.
            "object_contact_part_id": np.asarray(
                sequence["contact"]["object"][int(segment["grasp_frame"])],
                dtype=np.int8,
            ),
            "pregrasp_index": np.asarray(segment["pregrasp_index"], dtype=np.int64),
            "grasp_index": np.asarray(segment["grasp_index"], dtype=np.int64),
            "lift_index": np.asarray(segment["lift_index"], dtype=np.int64),
            "fps": np.asarray(sequence["framerate"], dtype=np.float32),
            "subject_id": np.asarray(str(sequence["sbj_id"])),
            "object_name": np.asarray(str(sequence["obj_name"])),
            "motion_intent": np.asarray(str(sequence["motion_intent"])),
            "active_hand": np.asarray(str(segment["active_hand"])),
            "right_vtemp": np.asarray(str(sequence["rhand"]["vtemp"])),
            "right_vtemp_vertices": np.asarray(right_vtemp, dtype=np.float32),
            "object_mesh": np.asarray(str(sequence["object"]["object_mesh"])),
            "source_archive": np.asarray(source_archive),
            "source_member": np.asarray(source_member),
        }
    )
    arrays.update(static_grasp)
    np.savez_compressed(output_path, **arrays)


def iter_sequence_members(grab_root: Path):
    archive_paths = sorted((grab_root / "data" / "grab").glob("grab__s*.zip"))
    if not archive_paths:
        raise FileNotFoundError(f"no GRAB subject archives found under {grab_root / 'data' / 'grab'}")
    for archive_path in archive_paths:
        with zipfile.ZipFile(archive_path) as archive:
            for member in sorted(name for name in archive.namelist() if name.endswith(".npz")):
                yield archive_path, member, archive.read(member)


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    if args.approach_seconds <= 0 or args.grasp_height_m <= 0 or args.lift_height_m <= 0:
        raise ValueError("approach-seconds, grasp-height-m, and lift-height-m must be positive")
    if args.grasp_height_m >= args.lift_height_m:
        raise ValueError("grasp-height-m must be smaller than lift-height-m")
    if args.stable_frames < 1 or args.post_lift_seconds < 0 or args.initial_trim_frames < 0:
        raise ValueError(
            "stable-frames must be positive; post-lift-seconds and "
            "initial-trim-frames must be non-negative"
        )

    grab_root = args.grab_root.resolve()
    mano_asset_root = args.mano_asset_root.resolve()
    mano_model_path = mano_asset_root / "models" / "MANO_RIGHT.pkl"
    if not mano_model_path.is_file():
        raise FileNotFoundError(f"missing right MANO model: {mano_model_path}")
    output_root = args.output_root.resolve()
    samples_root = output_root / "samples"
    if output_root.exists() and any(output_root.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"output root is not empty; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    samples_root.mkdir(parents=True, exist_ok=True)

    metadata_path = output_root / "metadata.jsonl"
    counters: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    active_hand_counts: Counter[str] = Counter()
    right_hand_templates: dict[str, tuple[np.ndarray, object]] = {}

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for source_index, (archive_path, member, raw_npz) in enumerate(iter_sequence_members(grab_root)):
            if args.max_sequences is not None and source_index >= args.max_sequences:
                break
            counters["source_sequences"] += 1
            sequence = load_sequence(raw_npz)
            segment, reason = detect_segment(
                sequence,
                approach_seconds=float(args.approach_seconds),
                grasp_height_m=float(args.grasp_height_m),
                lift_height_m=float(args.lift_height_m),
                stable_frames=int(args.stable_frames),
                initial_trim_frames=int(args.initial_trim_frames),
                post_lift_seconds=float(args.post_lift_seconds),
            )
            if segment is None:
                counters[f"skipped_{reason}"] += 1
                continue

            subject_id = str(sequence["sbj_id"])
            right_vtemp_relative = str(sequence["rhand"]["vtemp"])
            if right_vtemp_relative not in right_hand_templates:
                right_vtemp = load_grab_hand_vtemp(
                    grab_root, right_vtemp_relative
                )
                right_hand_templates[right_vtemp_relative] = (
                    right_vtemp,
                    create_right_mano_model(mano_asset_root, right_vtemp),
                )
            right_vtemp, mano_model = right_hand_templates[right_vtemp_relative]
            source_stem = Path(member).stem
            sample_id = f"{subject_id}__{source_stem}"
            sample_path = samples_root / f"{sample_id}.npz"
            if sample_path.exists() and not args.overwrite:
                raise FileExistsError(f"sample already exists; pass --overwrite: {sample_path}")
            save_segment(
                sample_path,
                sequence,
                segment,
                static_grasp_data(sequence, segment, mano_model),
                right_vtemp,
                source_archive=archive_path.name,
                source_member=member,
            )

            fps = float(sequence["framerate"])
            row = {
                "sample_id": sample_id,
                "sample_path": sample_path.relative_to(output_root).as_posix(),
                "source_archive": archive_path.name,
                "source_member": member,
                "subject_id": subject_id,
                "object_name": str(sequence["obj_name"]),
                "motion_intent": str(sequence["motion_intent"]),
                "active_hand": str(segment["active_hand"]),
                "source_approach_start": int(segment["approach_start"]),
                "source_pregrasp_frame": int(segment["pregrasp_frame"]),
                "source_grasp_frame": int(segment["grasp_frame"]),
                "source_lift_frame": int(segment["lift_frame"]),
                "pregrasp_index": int(segment["pregrasp_index"]),
                "grasp_index": int(segment["grasp_index"]),
                "lift_index": int(segment["lift_index"]),
                "num_segment_frames": int(segment["segment_end"]) - int(segment["approach_start"]),
                "actual_approach_seconds": float(segment["pregrasp_index"]) / fps,
                "pregrasp_to_grasp_seconds": (
                    int(segment["grasp_frame"]) - int(segment["pregrasp_frame"])
                ) / fps,
                "grasp_to_lift_seconds": (
                    int(segment["lift_frame"]) - int(segment["grasp_frame"])
                ) / fps,
                "initial_relative_height_m": float(segment["initial_relative_height_m"]),
                "grasp_relative_height_m": float(segment["grasp_relative_height_m"]),
                "lift_relative_height_m": float(segment["lift_relative_height_m"]),
                "right_hand_contact_vertices": int(
                    np.isin(
                        sequence["contact"]["object"][int(segment["grasp_frame"])],
                        RIGHT_HAND_CONTACT_IDS,
                    ).sum()
                ),
            }
            metadata_file.write(json.dumps(row, sort_keys=True) + "\n")
            counters["saved_samples"] += 1
            intent_counts[row["motion_intent"]] += 1
            active_hand_counts[row["active_hand"]] += 1
            if not args.no_progress and counters["source_sequences"] % 50 == 0:
                print(
                    f"Processed {counters['source_sequences']} sequences; "
                    f"saved {counters['saved_samples']} samples"
                )

    summary = {
        "format": DATASET_FORMAT,
        "grab_root": grab_root.as_posix(),
        "mano_asset_root": mano_asset_root.as_posix(),
        "static_grasp_contract": {
            "frame": "grasp_index (stable 1 cm object elevation)",
            "coordinate_frame": "GRAB world",
            "translation_units": "meters",
            "rotation_units": "axis-angle radians",
            "grasp_target_world": "wrist_translation(3) + global_orient(3) + hand_pose(45)",
            "mano_shape": "GRAB personalized right-hand v_template embedded in each sample",
        },
        "parameters": {
            "approach_seconds": float(args.approach_seconds),
            "grasp_height_m": float(args.grasp_height_m),
            "lift_height_m": float(args.lift_height_m),
            "stable_frames": int(args.stable_frames),
            "initial_trim_frames": int(args.initial_trim_frames),
            "post_lift_seconds": float(args.post_lift_seconds),
        },
        "counts": dict(sorted(counters.items())),
        "saved_by_motion_intent": dict(sorted(intent_counts.items())),
        "saved_by_active_hand": dict(sorted(active_hand_counts.items())),
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    return summary


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = build_dataset(args)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
