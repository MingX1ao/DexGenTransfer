from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


MANO_COLOR = (80, 170, 255)
SHADOW_COLOR = (255, 180, 70)
PARTIAL_COLOR = (80, 170, 255)
FULL_COLOR = (180, 180, 180)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit packed MANO contact targets.")
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--export-samples", type=int, default=0)
    parser.add_argument("--split", choices=("all", "train", "val"), default="val")
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    audit_contact_dataset(build_arg_parser().parse_args())


def audit_contact_dataset(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    dataset = PackedDexGraspNetManoDataset(
        args.packed_root,
        include_debug_fields=True,
        include_contact_fields=True,
        split=None if args.split == "all" else str(args.split),
    )
    indices = _select_indices(
        len(dataset),
        start_index=int(args.start_index),
        max_samples=int(args.max_samples),
    )
    output_dir = args.output_dir
    if output_dir is not None:
        output_dir = output_dir.resolve()
        if output_dir.exists():
            if not args.overwrite:
                raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)

    accumulator = ContactStats()
    rows = []
    mano_model = None
    shadow_builder = None
    if output_dir is not None and int(args.export_samples) > 0:
        mano_model = ManoModel(
            ManoModelConfig(
                mano_root=args.mano_asset_root.resolve(),
                mano_side=str(args.mano_side),
            )
        )
        shadow_builder = ShadowHandMeshBuilder(args.dexgraspnet_root.resolve())
    iterator = tqdm(indices, desc="audit contact", unit="sample", disable=bool(args.no_progress))
    for ordinal, index in enumerate(iterator):
        sample = dataset[index]
        stats = _sample_stats(sample)
        accumulator.add(stats)
        rows.append({"sample_index": int(index), **stats})
        if output_dir is not None and ordinal < int(args.export_samples):
            _export_sample(
                output_dir / f"sample_{index:06d}",
                sample,
                index=index,
                mano_model=mano_model,
                shadow_builder=shadow_builder,
            )

    summary = {
        "packed_root": args.packed_root.resolve().as_posix(),
        "start_index": int(args.start_index),
        "max_samples": int(args.max_samples),
        "split": str(args.split),
        "num_samples": len(rows),
        "overall": accumulator.summary(),
        "samples": rows,
    }
    if output_dir is not None:
        _write_json(output_dir / "contact_audit.json", summary)
    else:
        print(json.dumps(summary["overall"], indent=2, sort_keys=True))
    return summary


class ContactStats:
    def __init__(self) -> None:
        self.sample_count = 0
        self.point_count = 0
        self.target_sum = 0.0
        self.target_positive_count = 0
        self.binary_positive_count = 0
        self.max_values: list[float] = []
        self.min_distances: list[float] = []

    def add(self, stats: dict[str, float]) -> None:
        self.sample_count += 1
        self.point_count += int(stats["num_points"])
        self.target_sum += float(stats["target_sum"])
        self.target_positive_count += int(stats["target_positive_count"])
        self.binary_positive_count += int(stats["binary_positive_count"])
        self.max_values.append(float(stats["target_max"]))
        self.min_distances.append(float(stats["distance_min_m"]))

    def summary(self) -> dict[str, float]:
        if self.sample_count == 0 or self.point_count == 0:
            return {}
        return {
            "num_samples": float(self.sample_count),
            "num_points": float(self.point_count),
            "target_mean": self.target_sum / float(self.point_count),
            "target_positive_rate": self.target_positive_count / float(self.point_count),
            "binary_positive_rate": self.binary_positive_count / float(self.point_count),
            "mean_target_max": float(np.mean(self.max_values)),
            "min_target_max": float(np.min(self.max_values)),
            "mean_distance_min_m": float(np.mean(self.min_distances)),
            "max_distance_min_m": float(np.max(self.min_distances)),
        }


def _sample_stats(sample: dict[str, Any]) -> dict[str, float]:
    points = sample["partial_points_raw"].detach().cpu().numpy().astype(np.float32)
    target = sample["contact_target"].detach().cpu().numpy().astype(np.float32)
    distance = sample["contact_distance_m"].detach().cpu().numpy().astype(np.float32)
    binary = sample["contact_binary"].detach().cpu().numpy().astype(np.float32)
    if target.shape != (points.shape[0],):
        raise ValueError(f"contact_target shape {target.shape} does not match points {points.shape}")
    if distance.shape != target.shape or binary.shape != target.shape:
        raise ValueError("contact arrays must share shape")
    if not (
        np.all(np.isfinite(points))
        and np.all(np.isfinite(target))
        and np.all(np.isfinite(distance))
        and np.all(np.isfinite(binary))
    ):
        raise ValueError("sample contains non-finite contact values")
    return {
        "num_points": float(points.shape[0]),
        "target_sum": float(np.sum(target)),
        "target_mean": float(np.mean(target)),
        "target_max": float(np.max(target)) if target.size else 0.0,
        "target_positive_count": float(np.count_nonzero(target > 1.0e-4)),
        "binary_positive_count": float(np.count_nonzero(binary > 0.5)),
        "distance_min_m": float(np.min(distance)) if distance.size else 0.0,
        "distance_mean_m": float(np.mean(distance)) if distance.size else 0.0,
    }


def _export_sample(
    output_dir: Path,
    sample: dict[str, Any],
    *,
    index: int,
    mano_model: ManoModel | None,
    shadow_builder: ShadowHandMeshBuilder | None,
) -> None:
    output_dir.mkdir(parents=True)
    partial_gripper = sample["partial_points_raw"].detach().cpu().numpy().astype(np.float32)
    full_gripper = sample["full_points_raw"].detach().cpu().numpy().astype(np.float32)
    partial_object = sample["partial_points_object"].detach().cpu().numpy().astype(np.float32)
    full_object = sample["full_points_object"].detach().cpu().numpy().astype(np.float32)
    target = sample["contact_target"].detach().cpu().numpy().astype(np.float32)
    distance = sample["contact_distance_m"].detach().cpu().numpy().astype(np.float32)
    object_t_gripper = sample["object_T_gripper"].detach().cpu().numpy().astype(np.float32)
    gripper_t_object = _invert_transform(object_t_gripper)
    paths: dict[str, Path] = {}

    paths["partial_gripper"] = output_dir / "object_partial_points_gripper.ply"
    paths["full_gripper"] = output_dir / "object_full_points_gripper.ply"
    paths["partial_object"] = output_dir / "object_partial_points_object.ply"
    paths["full_object"] = output_dir / "object_full_points_object.ply"
    paths["contact_gripper"] = output_dir / "contact_target_gripper.ply"
    paths["contact_object"] = output_dir / "contact_target_object.ply"

    write_colored_point_cloud_ply(
        paths["partial_gripper"],
        partial_gripper,
        _solid_colors(partial_gripper.shape[0], PARTIAL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["full_gripper"],
        full_gripper,
        _solid_colors(full_gripper.shape[0], FULL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["partial_object"],
        partial_object,
        _solid_colors(partial_object.shape[0], PARTIAL_COLOR),
    )
    write_colored_point_cloud_ply(
        paths["full_object"],
        full_object,
        _solid_colors(full_object.shape[0], FULL_COLOR),
    )
    write_colored_point_cloud_ply(paths["contact_gripper"], partial_gripper, _heatmap_colors(target))
    write_colored_point_cloud_ply(paths["contact_object"], partial_object, _heatmap_colors(target))

    if mano_model is not None:
        mano_vertices_object, mano_faces = _gt_mano_mesh(sample, mano_model=mano_model)
        mano_vertices_gripper = _transform_points(gripper_t_object, mano_vertices_object)
        paths["mano_object"] = output_dir / "mano_gt_object.ply"
        paths["mano_gripper"] = output_dir / "mano_gt_gripper.ply"
        write_colored_mesh_ply(
            paths["mano_object"],
            mano_vertices_object,
            mano_faces,
            _solid_colors(mano_vertices_object.shape[0], MANO_COLOR),
        )
        write_colored_mesh_ply(
            paths["mano_gripper"],
            mano_vertices_gripper,
            mano_faces,
            _solid_colors(mano_vertices_gripper.shape[0], MANO_COLOR),
        )

    if shadow_builder is not None:
        shadow_vertices_object, shadow_faces = _shadow_mesh(sample, shadow_builder=shadow_builder)
        shadow_vertices_gripper = _transform_points(gripper_t_object, shadow_vertices_object)
        paths["shadow_object"] = output_dir / "shadow_hand_object.ply"
        paths["shadow_gripper"] = output_dir / "shadow_hand_gripper.ply"
        write_colored_mesh_ply(
            paths["shadow_object"],
            shadow_vertices_object,
            shadow_faces,
            _solid_colors(shadow_vertices_object.shape[0], SHADOW_COLOR),
        )
        write_colored_mesh_ply(
            paths["shadow_gripper"],
            shadow_vertices_gripper,
            shadow_faces,
            _solid_colors(shadow_vertices_gripper.shape[0], SHADOW_COLOR),
        )

    _write_json(
        output_dir / "metadata.json",
        {
            "sample_index": int(index),
            "object_code": str(sample.get("object_code", "")),
            "grasp_index": int(sample.get("grasp_index", -1)),
            "target_max": float(np.max(target)) if target.size else 0.0,
            "target_mean": float(np.mean(target)) if target.size else 0.0,
            "distance_min_m": float(np.min(distance)) if distance.size else 0.0,
            "distance_mean_m": float(np.mean(distance)) if distance.size else 0.0,
            "camera_offset_m": float(sample["camera_offset_m"].detach().cpu().numpy()),
            "ply_files": {key: path.as_posix() for key, path in sorted(paths.items())},
        },
    )


def _gt_mano_mesh(sample: dict[str, Any], *, mano_model: ManoModel) -> tuple[np.ndarray, np.ndarray]:
    global_orient = sample["mano_global_orient_object"].detach().cpu().numpy().astype(np.float32)
    transl = sample["mano_root_translation_object"].detach().cpu().numpy().astype(np.float32)
    pose = sample["mano_pose_object"].detach().cpu().numpy().astype(np.float32)
    betas = sample["mano_betas"].detach().cpu().numpy().astype(np.float32)
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=pose[3:],
        betas=betas,
        transl=transl,
    )
    vertices_object = output["vertices"][0].astype(np.float32)
    return vertices_object, mano_model.faces


def _shadow_mesh(
    sample: dict[str, Any],
    *,
    shadow_builder: ShadowHandMeshBuilder,
) -> tuple[np.ndarray, np.ndarray]:
    object_t_wrist = sample["object_T_wrist"].detach().cpu().numpy().astype(np.float32)
    wrist_translation = object_t_wrist[:3, 3]
    wrist_rot6d = object_t_wrist[:3, :3][:, :2].T.reshape(-1).astype(np.float32)
    hand_target = sample["hand_target_raw"].detach().cpu().numpy().astype(np.float32)
    hand_pose = np.concatenate([wrist_translation, wrist_rot6d, hand_target], axis=0)
    mesh = shadow_builder.mesh_from_hand_pose(hand_pose)
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int64)


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    values = np.clip(values, 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], count, axis=0)


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _select_indices(dataset_size: int, *, start_index: int, max_samples: int) -> list[int]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if start_index >= dataset_size:
        raise IndexError(f"--start-index {start_index} out of range for {dataset_size} samples")
    return list(range(start_index, min(dataset_size, start_index + max_samples)))


def _validate_args(args: argparse.Namespace) -> None:
    if not args.packed_root.is_dir():
        raise FileNotFoundError(f"--packed-root does not exist: {args.packed_root}")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.export_samples < 0:
        raise ValueError("--export-samples must be non-negative")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
