from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from tqdm import tqdm

from anygrasp_sapien.refinement.contact_refiner import (
    ContactRefinementConfig,
    ContactRefiner,
)
from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
)
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    RoboDexWorldRolloutDataset,
    is_robodex_world_rollout_dataset,
)
from grasp_generator.retargeting import (
    RobotHandPrediction,
    create_robot_hand_debug_exporter,
    supported_robot_hand_debug_types,
)
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    mano_contract_from_dataset_metadata,
)
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)


GT_MANO_COLOR = (80, 170, 255)
RETARGETED_HAND_COLOR = (230, 90, 45)
REFINED_HAND_COLOR = (170, 70, 230)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Retarget GT MANO grasps and refine the robot hand directly with "
            "packed GT contact maps."
        )
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument(
        "--segmentation-cache-root",
        type=Path,
        default=None,
        help="Optional segmented object cloud whose source indices remap GT contact.",
    )
    parser.add_argument(
        "--mano-asset-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument(
        "--sample-index",
        type=int,
        action="append",
        default=None,
        help=(
            "Split-local dataset index to export. Repeat for multiple samples; "
            "when set, object/grasp random selection is skipped."
        ),
    )
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--view",
        choices=("top", "side", "fused"),
        default="fused",
        help="View for RoboDex world-rollout datasets; ignored by packed v4-v7 datasets.",
    )
    parser.add_argument(
        "--hand-type",
        choices=supported_robot_hand_debug_types(),
        default="sharpa",
    )
    parser.add_argument(
        "--optimization-device",
        default="cpu",
        help="Device for retargeting and refinement.",
    )
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)

    parser.add_argument("--refinement-steps", type=int, default=10)
    parser.add_argument("--refinement-learning-rate", type=float, default=1e-2)
    parser.add_argument("--refinement-top-contact-points", type=int, default=128)
    parser.add_argument("--refinement-contact-weight", type=float, default=5.0)
    parser.add_argument("--refinement-contact-normal-weight", type=float, default=1e-2)
    parser.add_argument("--refinement-seed-weight", type=float, default=1.0)
    parser.add_argument("--refinement-joint-limit-weight", type=float, default=5.0)
    parser.add_argument("--refinement-wrist-weight", type=float, default=2.0)
    parser.add_argument("--refinement-penetration-weight", type=float, default=200.0)
    parser.add_argument("--refinement-penetration-margin-m", type=float, default=4e-3)
    parser.add_argument("--refinement-sdf-normal-neighbors", type=int, default=16)
    parser.add_argument(
        "--refinement-collision-samples-per-geometry", type=int, default=64
    )
    parser.add_argument("--refinement-max-wrist-translation-m", type=float, default=0.04)
    parser.add_argument("--refinement-max-wrist-rotvec-rad", type=float, default=0.35)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_gt_contact_refinement(build_arg_parser().parse_args())


def export_gt_contact_refinement(args: argparse.Namespace) -> dict[str, Any]:
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    dataset_kwargs: dict[str, Any] = {
        "include_metadata": True,
        "include_debug_fields": True,
        "include_contact_fields": True,
        "split": None if args.split == "all" else args.split,
    }
    if args.segmentation_cache_root is not None:
        dataset_kwargs["segmentation_cache_root"] = args.segmentation_cache_root
    world_dataset = is_robodex_world_rollout_dataset(args.packed_root)
    if world_dataset:
        dataset_kwargs["view"] = args.view
        dataset = RoboDexWorldRolloutDataset(args.packed_root, **dataset_kwargs)
    else:
        dataset = PackedDexGraspNetManoDataset(args.packed_root, **dataset_kwargs)

    selected = _selected_indices(dataset, args)
    mano_flat_hand_mean = bool(
        mano_contract_from_dataset_metadata(dataset.metadata)["flat_hand_mean"]
    )
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=args.mano_side,
            flat_hand_mean=mano_flat_hand_mean,
        )
    )
    hand_exporter = create_robot_hand_debug_exporter(
        hand_type=args.hand_type,
        mano_root=args.mano_asset_root.resolve(),
        mano_side=args.mano_side,
        device=args.optimization_device,
        landmark_fit_steps=int(args.retarget_landmark_fit_steps),
        flat_hand_mean=mano_flat_hand_mean,
    )
    if hand_exporter is None:
        raise RuntimeError("a robot hand type is required")
    refinement_config = _refinement_config(args)
    contact_refiner = ContactRefiner(
        robot_spec=hand_exporter.robot_spec,
        config=refinement_config,
    )

    records = []
    iterator = tqdm(
        selected,
        desc="GT contact refinement exports",
        unit="sample",
        disable=args.no_progress,
    )
    for sample_index in iterator:
        sample = dataset[sample_index]
        records.append(
            _export_one_sample(
                sample=sample,
                sample_index=sample_index,
                dataset=dataset,
                mano_model=mano_model,
                hand_exporter=hand_exporter,
                contact_refiner=contact_refiner,
                output_dir=output_dir / _sample_dir_name(sample_index, sample),
            )
        )

    manifest = {
        "packed_root": args.packed_root.resolve().as_posix(),
        "segmentation_cache_root": (
            args.segmentation_cache_root.resolve().as_posix()
            if args.segmentation_cache_root is not None
            else None
        ),
        "output_dir": output_dir.as_posix(),
        "split": args.split,
        "view": args.view if world_dataset else None,
        "hand_type": args.hand_type,
        "mano_flat_hand_mean": mano_flat_hand_mean,
        "retarget_landmark_fit_steps": int(args.retarget_landmark_fit_steps),
        "refinement_config": refinement_config.__dict__,
        "seed": int(args.seed),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", manifest)
    return manifest


def _selected_indices(dataset: Any, args: argparse.Namespace) -> list[int]:
    if args.sample_index:
        selected = [int(index) for index in args.sample_index]
        invalid = [index for index in selected if index < 0 or index >= len(dataset)]
        if invalid:
            raise IndexError(
                f"sample indices out of range for split with {len(dataset)} rows: {invalid}"
            )
        return selected
    return select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )


def _refinement_config(args: argparse.Namespace) -> ContactRefinementConfig:
    return ContactRefinementConfig(
        steps=int(args.refinement_steps),
        learning_rate=float(args.refinement_learning_rate),
        top_contact_points=int(args.refinement_top_contact_points),
        contact_weight=float(args.refinement_contact_weight),
        contact_normal_weight=float(args.refinement_contact_normal_weight),
        seed_weight=float(args.refinement_seed_weight),
        joint_limit_weight=float(args.refinement_joint_limit_weight),
        wrist_weight=float(args.refinement_wrist_weight),
        penetration_weight=float(args.refinement_penetration_weight),
        penetration_margin_m=float(args.refinement_penetration_margin_m),
        sdf_normal_neighbors=int(args.refinement_sdf_normal_neighbors),
        collision_surface_samples_per_geometry=int(
            args.refinement_collision_samples_per_geometry
        ),
        max_wrist_translation_m=float(args.refinement_max_wrist_translation_m),
        max_wrist_rotvec_rad=float(args.refinement_max_wrist_rotvec_rad),
        device=str(args.optimization_device),
        record_history=True,
    )


def _export_one_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    dataset: Any,
    mano_model: ManoModel,
    hand_exporter: Any,
    contact_refiner: ContactRefiner,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    is_world = "object_partial_points_world" in sample
    if is_world:
        frame = "world"
        object_t_camera = np.eye(4, dtype=np.float32)
        gripper_t_object = np.eye(4, dtype=np.float32)
        contact_points = _sample_numpy(sample, "partial_points")
        sdf_points = _sample_numpy(sample, "full_points_world")
        wrist_translation = _sample_numpy(sample, "wrist_translation_world")
        global_orient = _sample_numpy(sample, "mano_orient_world")
        camera_position = _sample_numpy(sample, "view_origin_world")
    else:
        frame = "object"
        object_t_camera = _sample_numpy(sample, "object_T_camera")
        gripper_t_object = _invert_transform(object_t_camera)
        contact_points_camera = _legacy_contact_points_camera(sample, dataset)
        contact_points = _transform_points(object_t_camera, contact_points_camera)
        sdf_points = _sample_numpy(sample, "full_points_object")
        wrist_translation = _sample_numpy(sample, "wrist_translation_raw")
        global_orient = _mano_orient_camera_to_object(
            object_t_camera,
            _sample_numpy(sample, "mano_orient_raw"),
        )
        camera_position = object_t_camera[:3, 3]

    contact_target = _sample_numpy(sample, "contact_target").reshape(-1)
    if contact_points.shape[0] != contact_target.shape[0]:
        raise ValueError(
            "GT contact map and partial scene point count differ: "
            f"points={contact_points.shape[0]}, contact={contact_target.shape[0]}"
        )
    hand_pose = _sample_numpy(sample, "hand_pose_raw")
    betas = _sample_numpy(sample, "mano_betas")
    mano_translation = _mano_translation_for_wrist(
        mano_model=mano_model,
        object_t_camera=object_t_camera,
        wrist_translation=wrist_translation,
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
    )
    mano_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=mano_translation,
    )
    mano_vertices = mano_output["vertices"][0].astype(np.float32)

    retargeted = hand_exporter.retarget_prediction(
        prediction=RobotHandPrediction(
            global_orient=global_orient,
            hand_pose=hand_pose,
            betas=betas,
            transl=mano_translation,
            color=RETARGETED_HAND_COLOR,
        ),
        gripper_t_object=gripper_t_object,
    )
    with torch.enable_grad():
        refined = contact_refiner.refine(
            object_points=contact_points,
            contact_scores=contact_target,
            object_camera_position=camera_position,
            sdf_object_points=sdf_points,
            seed_trans=retargeted.robot_trans,
            seed_global_orient=retargeted.robot_global_orient,
            seed_joints=retargeted.robot_joints,
        )

    gt_mano_path = output_dir / f"gt_mano_{frame}.ply"
    gt_contact_path = output_dir / f"gt_contact_map_partial_scene_{frame}.ply"
    retargeted_path = output_dir / f"retargeted_robot_hand_{frame}.ply"
    refined_path = output_dir / f"refined_robot_hand_{frame}.ply"
    write_colored_mesh_ply(
        gt_mano_path,
        mano_vertices,
        mano_model.faces,
        _solid_colors(mano_vertices.shape[0], GT_MANO_COLOR),
    )
    write_colored_point_cloud_ply(
        gt_contact_path,
        contact_points,
        _heatmap_colors(contact_target),
    )
    _write_robot_hand_ply(
        hand_exporter,
        retargeted_path,
        retargeted.robot_joint_names,
        retargeted.robot_joints,
        retargeted.robot_trans,
        retargeted.robot_global_orient,
        RETARGETED_HAND_COLOR,
    )
    _write_robot_hand_ply(
        hand_exporter,
        refined_path,
        retargeted.robot_joint_names,
        refined.robot_joints,
        refined.robot_trans,
        refined.robot_global_orient,
        REFINED_HAND_COLOR,
    )

    metadata = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample["dataset_index"]),
        "split": str(sample.get("split", "")),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "frame": frame,
        "ply_files": {
            "gt_mano": gt_mano_path.as_posix(),
            "gt_contact_map_partial_scene": gt_contact_path.as_posix(),
            "retargeted_robot_hand": retargeted_path.as_posix(),
            "refined_robot_hand": refined_path.as_posix(),
        },
        "gt_contact_min": float(contact_target.min()),
        "gt_contact_max": float(contact_target.max()),
        "retarget_fit_error": dict(retargeted.fit_error),
        "robot_joint_names": list(retargeted.robot_joint_names),
        "retargeted_robot_pose": {
            "trans": retargeted.robot_trans.tolist(),
            "global_orient": retargeted.robot_global_orient.tolist(),
            "joints": retargeted.robot_joints.tolist(),
        },
        "refined_robot_pose": {
            "trans": refined.robot_trans.tolist(),
            "global_orient": refined.robot_global_orient.tolist(),
            "joints": refined.robot_joints.tolist(),
        },
        "refinement_history": refined.history,
        "refinement_metadata": refined.metadata,
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _legacy_contact_points_camera(sample: dict[str, Any], dataset: Any) -> np.ndarray:
    if dataset.segmentation_cache_root is None:
        return _sample_numpy(sample, "partial_points_raw")
    points = _sample_numpy(sample, "partial_points")
    return dataset.normalizer.denormalize_points(points)


def _mano_translation_for_wrist(
    *,
    mano_model: ManoModel,
    object_t_camera: np.ndarray,
    wrist_translation: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    wrist_object = _transform_points(
        object_t_camera,
        np.asarray(wrist_translation, dtype=np.float32).reshape(1, 3),
    )[0]
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=np.zeros(3, dtype=np.float32),
    )
    wrist_at_zero = np.asarray(zero_output["joints"][0, 0], dtype=np.float32)
    return (wrist_object - wrist_at_zero).astype(np.float32)


def _write_robot_hand_ply(
    hand_exporter: Any,
    path: Path,
    joint_names: list[str],
    joints: np.ndarray,
    trans: np.ndarray,
    global_orient: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    vertices, faces = hand_exporter.mesh_exporter.mesh_for_pose(
        joint_names=joint_names,
        joints=joints,
        trans=trans,
        global_orient=global_orient,
    )
    write_colored_mesh_ply(
        path,
        vertices,
        faces,
        _solid_colors(vertices.shape[0], color),
    )


def _mano_orient_camera_to_object(
    object_t_camera: np.ndarray, mano_orient_camera: np.ndarray
) -> np.ndarray:
    object_r_camera = np.asarray(object_t_camera, dtype=np.float32).reshape(4, 4)[:3, :3]
    camera_r_mano = Rotation.from_rotvec(
        np.asarray(mano_orient_camera, dtype=np.float32).reshape(3)
    ).as_matrix()
    return Rotation.from_matrix(object_r_camera @ camera_r_mano).as_rotvec().astype(
        np.float32
    )


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _sample_numpy(sample: dict[str, Any], key: str) -> np.ndarray:
    value = sample.get(key)
    if value is None:
        value = sample.get("metadata", {}).get(key)
    if value is None:
        raise KeyError(f"packed sample does not provide required field: {key}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _sample_dir_name(sample_index: int, sample: dict[str, Any]) -> str:
    return (
        f"sample_{sample_index:06d}_{sample['object_code']}_"
        f"grasp_{int(sample['grasp_index']):06d}"
    )


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], count, axis=0)


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
