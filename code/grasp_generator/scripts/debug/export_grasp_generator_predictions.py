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

from grasp_generator.datasets import PackedDexGraspNetManoDataset
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    RoboDexWorldRolloutDataset,
    is_robodex_world_rollout_dataset,
)
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, GraspTargetNormalizer
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.models import (
    ContactMapHead,
    DDPMSchedule,
    GraspGeneratorModel,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.retargeting import (
    RobotHandDebugExporter,
    RobotHandPrediction,
    create_robot_hand_debug_exporter,
    supported_robot_hand_debug_types,
)
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    flat_hand_mean_from_contract,
)
from grasp_generator.scripts.train.train_grasp_generator import (
    apply_partial_points_source,
    apply_point_translation_normalization,
)
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)
from anygrasp_sapien.refinement.contact_refiner import (
    ContactRefinementConfig,
    ContactRefiner,
)


OBJECT_COLOR = (180, 180, 180)
GT_MANO_COLOR = (80, 170, 255)
PRED_MANO_COLOR = (255, 130, 80)
POSTERIOR_MANO_COLOR = (120, 220, 120)
PRED_HAND_COLOR = (230, 90, 45)
REFINED_HAND_COLOR = (170, 70, 230)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export grasp-generator prediction PLYs for validation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--contact-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional contact-head checkpoint. When omitted, contact maps and "
            "contact-based robot-hand refinement are not exported."
        ),
    )
    parser.add_argument(
        "--contact-backbone-checkpoint",
        type=Path,
        default=None,
        help="Override the contact backbone checkpoint stored in the contact checkpoint.",
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument(
        "--segmentation-cache-root",
        type=Path,
        default=None,
        help="Override the segmentation cache path stored in the grasp checkpoint.",
    )
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="val",
        help="Packed dataset split to export. Defaults to val.",
    )
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=4)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--optimization-device",
        type=str,
        default="cpu",
        help=(
            "Device used by robot-hand retargeting and contact refinement. "
            "Defaults to CPU because the current batch-1 FK workload is faster there."
        ),
    )
    parser.add_argument(
        "--hand-type",
        choices=("", *supported_robot_hand_debug_types()),
        default="",
        help="Optional robot hand retargeting export.",
    )
    parser.add_argument(
        "--weights",
        choices=("ema", "model"),
        default="ema",
        help="Use EMA checkpoint weights when available, or raw model weights.",
    )
    parser.add_argument(
        "--contact-backbone-weights",
        choices=("ema", "model"),
        default=None,
        help="Defaults to the weights recorded by contact-head training.",
    )
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
        help="Model posterior conditioning. auto reads it from the checkpoint args.",
    )
    parser.add_argument(
        "--retarget-landmark-fit-steps",
        type=int,
        default=75,
        help=(
            "Landmark fitting steps for optional robot-hand retargeting export. "
            "Use 0 only for seed-mapping diagnostics."
        ),
    )
    parser.add_argument("--refinement-steps", type=int, default=10)
    parser.add_argument("--refinement-learning-rate", type=float, default=1e-2)
    parser.add_argument("--refinement-contact-normal-weight", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_predictions(build_arg_parser().parse_args())


@torch.no_grad()
def export_predictions(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    contact_export_enabled = args.contact_checkpoint is not None
    if not contact_export_enabled and (
        args.contact_backbone_checkpoint is not None
        or args.contact_backbone_weights is not None
    ):
        raise ValueError(
            "contact backbone options require --contact-checkpoint"
        )

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    device = _resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    mano_flat_hand_mean = flat_hand_mean_from_contract(checkpoint)
    training_args = _training_args_from_checkpoint(checkpoint)
    segmentation_cache_root = _resolve_segmentation_cache_root(args, training_args)
    world_dataset = is_robodex_world_rollout_dataset(args.packed_root)
    dataset_class = RoboDexWorldRolloutDataset if world_dataset else PackedDexGraspNetManoDataset
    dataset_kwargs = {
        "include_metadata": True,
        "include_debug_fields": True,
        "include_contact_fields": contact_export_enabled,
        "split": None if args.split == "all" else args.split,
    }
    if segmentation_cache_root is not None:
        dataset_kwargs["segmentation_cache_root"] = segmentation_cache_root
    dataset = dataset_class(args.packed_root, **dataset_kwargs)
    scene_dataset = (
        dataset_class(
            args.packed_root,
            include_debug_fields=True,
            include_contact_fields=True,
            split=None if args.split == "all" else args.split,
        )
        if contact_export_enabled and segmentation_cache_root is not None
        else dataset
    )
    target_normalizer = _target_normalizer_from_checkpoint(checkpoint)
    posterior_conditioning = _resolve_posterior_conditioning(
        checkpoint,
        requested=str(args.posterior_conditioning),
    )
    model = GraspGeneratorModel(
        posterior_conditioning=posterior_conditioning,
        posterior_points_source=posterior_points_source_from_checkpoint(checkpoint),
    ).to(device)
    _load_checkpoint(model, checkpoint, weights=args.weights)
    model.eval()
    contact_backbone_path = None
    contact_backbone_weights = None
    contact_posterior_conditioning = None
    contact_backbone = None
    contact_head = None
    contact_training_args = None
    contact_dataset = None
    if contact_export_enabled:
        contact_checkpoint = torch.load(
            args.contact_checkpoint,
            map_location=device,
            weights_only=False,
        )
        contact_backbone_path = _resolve_contact_backbone_checkpoint_path(
            args,
            contact_checkpoint,
        )
        contact_backbone_checkpoint = torch.load(
            contact_backbone_path,
            map_location=device,
            weights_only=False,
        )
        contact_posterior_conditioning = _resolve_contact_posterior_conditioning(
            contact_checkpoint,
            contact_backbone_checkpoint,
        )
        contact_backbone_weights = _resolve_contact_backbone_weights(
            args, contact_checkpoint
        )
        contact_backbone = GraspGeneratorModel(
            posterior_conditioning=contact_posterior_conditioning,
            posterior_points_source=posterior_points_source_from_checkpoint(
                contact_backbone_checkpoint
            ),
        ).to(device)
        _load_checkpoint(
            contact_backbone,
            contact_backbone_checkpoint,
            weights=contact_backbone_weights,
        )
        contact_backbone.eval()
        contact_head = _make_contact_head(contact_checkpoint).to(device)
        contact_head.load_state_dict(contact_checkpoint["contact_head_state_dict"])
        contact_head.eval()
        contact_training_args = argparse.Namespace(
            partial_points_source=_checkpoint_contract(
                contact_checkpoint,
                "partial_points_source",
            ),
            point_translation_normalization=_checkpoint_contract(
                contact_checkpoint,
                "point_translation_normalization",
            ),
        )
        contact_cache_root = _resolve_checkpoint_segmentation_cache_root(
            override=args.segmentation_cache_root,
            checkpoint_args=contact_checkpoint.get("args"),
            partial_points_source=str(contact_training_args.partial_points_source),
            role="contact",
        )
        if contact_cache_root is None:
            contact_dataset = scene_dataset
        elif (
            segmentation_cache_root is not None
            and contact_cache_root.resolve() == segmentation_cache_root.resolve()
        ):
            contact_dataset = dataset
        else:
            contact_dataset_kwargs = {
                "include_debug_fields": True,
                "include_contact_fields": True,
                "segmentation_cache_root": contact_cache_root,
                "split": None if args.split == "all" else args.split,
            }
            contact_dataset = dataset_class(args.packed_root, **contact_dataset_kwargs)
    diffusion_schedule = DDPMSchedule.create(num_steps=int(args.diffusion_steps), device=device)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=args.mano_side,
            flat_hand_mean=mano_flat_hand_mean,
        )
    )
    hand_exporter = create_robot_hand_debug_exporter(
        hand_type=str(args.hand_type),
        mano_root=args.mano_asset_root.resolve(),
        mano_side=args.mano_side,
        device=args.optimization_device,
        landmark_fit_steps=int(args.retarget_landmark_fit_steps),
        flat_hand_mean=mano_flat_hand_mean,
    )
    contact_refiner = (
        None
        if hand_exporter is None or contact_dataset is None
        else ContactRefiner(
            robot_spec=hand_exporter.robot_spec,
            config=ContactRefinementConfig(
                steps=int(args.refinement_steps),
                learning_rate=float(args.refinement_learning_rate),
                contact_normal_weight=float(args.refinement_contact_normal_weight),
                device=str(args.optimization_device),
            ),
        )
    )

    selected = select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )
    records = []
    iterator = tqdm(selected, desc="prediction exports", unit="sample", disable=args.no_progress)
    for index in iterator:
        sample = dataset[index]
        scene_sample = scene_dataset[index]
        contact_sample = contact_dataset[index] if contact_dataset is not None else None
        records.append(
            _export_one_sample(
                sample=sample,
                scene_sample=scene_sample,
                contact_sample=contact_sample,
                sample_index=index,
                model=model,
                contact_backbone=contact_backbone,
                contact_head=contact_head,
                diffusion_schedule=diffusion_schedule,
                mano_model=mano_model,
                target_normalizer=target_normalizer,
                training_args=training_args,
                contact_training_args=contact_training_args,
                output_dir=output_dir / _sample_dir_name(index, sample),
                device=device,
                hand_exporter=hand_exporter,
                contact_refiner=contact_refiner,
            )
        )

    summary = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "contact_export_enabled": contact_export_enabled,
        "contact_checkpoint": (
            args.contact_checkpoint.resolve().as_posix()
            if args.contact_checkpoint is not None
            else None
        ),
        "contact_backbone_checkpoint": (
            contact_backbone_path.resolve().as_posix()
            if contact_backbone_path is not None
            else None
        ),
        "contact_backbone_weights": contact_backbone_weights,
        "contact_posterior_conditioning": contact_posterior_conditioning,
        "packed_root": args.packed_root.resolve().as_posix(),
        "split": args.split,
        "mano_asset_root": args.mano_asset_root.resolve().as_posix(),
        "mano_side": args.mano_side,
        "mano_flat_hand_mean": mano_flat_hand_mean,
        "output_dir": output_dir.as_posix(),
        "num_objects": int(args.num_objects),
        "grasps_per_object": int(args.grasps_per_object),
        "diffusion_steps": int(args.diffusion_steps),
        "optimization_device": str(args.optimization_device),
        "hand_type": str(args.hand_type),
        "weights": args.weights,
        "posterior_conditioning": posterior_conditioning,
        "partial_points_source": training_args.partial_points_source,
        "segmentation_cache_root": (
            segmentation_cache_root.resolve().as_posix()
            if segmentation_cache_root is not None
            else None
        ),
        "point_translation_normalization": training_args.point_translation_normalization,
        "retarget_landmark_fit_steps": int(args.retarget_landmark_fit_steps),
        "refinement_steps": int(args.refinement_steps),
        "refinement_learning_rate": float(args.refinement_learning_rate),
        "refinement_contact_normal_weight": float(
            args.refinement_contact_normal_weight
        ),
        "seed": int(args.seed),
        "records": records,
    }
    _write_json(output_dir / "debug_manifest.json", summary)
    return summary


def _export_one_sample(
    *,
    sample: dict[str, Any],
    scene_sample: dict[str, Any],
    contact_sample: dict[str, Any] | None,
    sample_index: int,
    model: GraspGeneratorModel,
    contact_backbone: GraspGeneratorModel | None,
    contact_head: ContactMapHead | None,
    diffusion_schedule: DDPMSchedule,
    mano_model: ManoModel,
    target_normalizer: GraspTargetNormalizer,
    training_args: argparse.Namespace,
    contact_training_args: argparse.Namespace | None,
    output_dir: Path,
    device: torch.device,
    hand_exporter: RobotHandDebugExporter | None = None,
    contact_refiner: ContactRefiner | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    batch = {
        key: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    apply_partial_points_source(batch, args=training_args)
    apply_point_translation_normalization(batch, args=training_args)
    partial_points = batch["partial_points"]
    full_points = batch["full_points"]
    grasp_target = batch["grasp_target"]
    normalized_grasp_target = target_normalizer.normalize_tensor(grasp_target)
    prior_prediction = model.sample(
        partial_points,
        diffusion_schedule=diffusion_schedule,
        sample_latent=False,
    )
    posterior_prediction = model.sample_posterior(
        partial_points,
        full_points,
        normalized_grasp_target,
        diffusion_schedule=diffusion_schedule,
        sample_latent=False,
    )
    contact_scores = None
    contact_logits = None
    if contact_sample is not None:
        if (
            contact_backbone is None
            or contact_head is None
            or contact_training_args is None
        ):
            raise RuntimeError("contact model components must be provided together")
        contact_scores, contact_logits = _predict_contact_scores(
            sample=contact_sample,
            backbone=contact_backbone,
            head=contact_head,
            training_args=contact_training_args,
            device=device,
        )
    prior_wrist_raw, prior_orient_raw, prior_hand_pose_raw = _denormalized_prediction(
        prior_prediction,
        target_normalizer=target_normalizer,
    )
    posterior_wrist_raw, posterior_orient_raw, posterior_hand_pose_raw = _denormalized_prediction(
        posterior_prediction,
        target_normalizer=target_normalizer,
    )

    object_center = (
        batch.get(
            "object_bbox_center_world",
            batch.get("object_center_camera", torch.zeros_like(batch["wrist_translation"])),
        )[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    prior_wrist_raw += object_center
    posterior_wrist_raw += object_center
    gt_wrist_raw = (
        batch["wrist_translation"][0].detach().cpu().numpy().astype(np.float32)
        + object_center
    )
    gt_orient_raw = sample["mano_orient_raw"].detach().cpu().numpy().astype(np.float32)
    gt_hand_pose_raw = sample["hand_pose_raw"].detach().cpu().numpy().astype(np.float32)
    mano_betas = sample["mano_betas"].detach().cpu().numpy().astype(np.float32)

    is_world = "object_partial_points_world" in sample
    if is_world:
        export_frame = "world"
        frame_transform = np.eye(4, dtype=np.float32)
        partial_points_export = _sample_numpy(sample, "object_partial_points_world")
        sdf_points_export = _sample_numpy(sample, "full_points_world")
    else:
        export_frame = "object"
        object_t_camera = _sample_numpy(sample, "object_T_camera")
        frame_transform = _invert_transform(object_t_camera)
        partial_points_export = _transform_points(
            object_t_camera, _sample_numpy(sample, "object_partial_points_camera")
        )
        sdf_points_export = _sample_numpy(sample, "full_points_object")
    contact_points_export = None
    contact_target = None
    if contact_sample is not None:
        contact_points_export = (
            _sample_numpy(contact_sample, "partial_points")
            if is_world
            else _transform_points(
                object_t_camera,
                _sample_numpy(contact_sample, "partial_points_raw"),
            )
        )
        contact_target = _sample_numpy(contact_sample, "contact_target")
        if contact_scores is None or contact_target.shape != contact_scores.shape:
            raise ValueError(
                "contact target/prediction shape mismatch: "
                f"target={contact_target.shape}, "
                f"prediction={None if contact_scores is None else contact_scores.shape}, "
                f"source={contact_training_args.partial_points_source}"
            )

    gt_global_orient = gt_orient_raw if is_world else _mano_orient_camera_to_object(object_t_camera, gt_orient_raw)
    prior_global_orient = prior_orient_raw if is_world else _mano_orient_camera_to_object(object_t_camera, prior_orient_raw)
    posterior_global_orient = posterior_orient_raw if is_world else _mano_orient_camera_to_object(object_t_camera, posterior_orient_raw)
    gt_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=np.eye(4, dtype=np.float32) if is_world else object_t_camera,
        wrist_translation_camera=gt_wrist_raw,
        global_orient=gt_global_orient,
        hand_pose=gt_hand_pose_raw,
        betas=mano_betas,
    )
    prior_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=np.eye(4, dtype=np.float32) if is_world else object_t_camera,
        wrist_translation_camera=prior_wrist_raw,
        global_orient=prior_global_orient,
        hand_pose=prior_hand_pose_raw,
        betas=mano_betas,
    )
    posterior_translation = _mano_translation_for_wrist_camera(
        mano_model=mano_model,
        object_t_camera=np.eye(4, dtype=np.float32) if is_world else object_t_camera,
        wrist_translation_camera=posterior_wrist_raw,
        global_orient=posterior_global_orient,
        hand_pose=posterior_hand_pose_raw,
        betas=mano_betas,
    )

    gt_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=gt_global_orient,
        hand_pose=gt_hand_pose_raw,
        betas=mano_betas,
        transl=gt_translation,
    )
    prior_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=prior_global_orient,
        hand_pose=prior_hand_pose_raw,
        betas=mano_betas,
        transl=prior_translation,
    )
    posterior_vertices = _mano_vertices(
        mano_model=mano_model,
        global_orient=posterior_global_orient,
        hand_pose=posterior_hand_pose_raw,
        betas=mano_betas,
        transl=posterior_translation,
    )
    partial_object_path = output_dir / f"object_partial_points_{export_frame}.ply"
    gt_object_path = output_dir / f"mano_gt_{export_frame}.ply"
    prior_object_path = output_dir / f"mano_prior_{export_frame}.ply"
    posterior_object_path = output_dir / f"mano_posterior_{export_frame}.ply"
    contact_paths = {}
    write_point_cloud_ply(partial_object_path, partial_points_export, rgb=OBJECT_COLOR)
    if contact_points_export is not None:
        if contact_target is None or contact_scores is None:
            raise RuntimeError("contact outputs must be provided together")
        contact_paths = {
            f"contact_gt_{export_frame}": output_dir / f"contact_gt_{export_frame}.ply",
            f"contact_pred_{export_frame}": output_dir / f"contact_pred_{export_frame}.ply",
            f"contact_abs_error_{export_frame}": output_dir / f"contact_abs_error_{export_frame}.ply",
        }
        contact_path_values = list(contact_paths.values())
        write_colored_point_cloud_ply(
            contact_path_values[0], contact_points_export, _heatmap_colors(contact_target)
        )
        write_colored_point_cloud_ply(
            contact_path_values[1], contact_points_export, _heatmap_colors(contact_scores)
        )
        write_colored_point_cloud_ply(
            contact_path_values[2],
            contact_points_export,
            _heatmap_colors(np.abs(contact_scores - contact_target)),
        )
    write_colored_mesh_ply(
        gt_object_path,
        gt_vertices,
        mano_model.faces,
        _solid_colors(gt_vertices.shape[0], GT_MANO_COLOR),
    )
    write_colored_mesh_ply(
        prior_object_path,
        prior_vertices,
        mano_model.faces,
        _solid_colors(prior_vertices.shape[0], PRED_MANO_COLOR),
    )
    write_colored_mesh_ply(
        posterior_object_path,
        posterior_vertices,
        mano_model.faces,
        _solid_colors(posterior_vertices.shape[0], POSTERIOR_MANO_COLOR),
    )
    hand_metadata: dict[str, Any] = {}
    if hand_exporter is not None:
        prediction = RobotHandPrediction(
            global_orient=prior_global_orient,
            hand_pose=prior_hand_pose_raw,
            betas=mano_betas,
            transl=prior_translation,
            color=PRED_HAND_COLOR,
        )
        retargeted = hand_exporter.retarget_prediction(
            prediction=prediction,
            gripper_t_object=frame_transform,
        )
        hand_metadata = {
            "hand_type": hand_exporter.debug_spec.hand_type,
            **hand_exporter.export_robot_pose(
                output_dir=output_dir,
                name="prior",
                joint_names=retargeted.robot_joint_names,
                joints=retargeted.robot_joints,
                trans=retargeted.robot_trans,
                global_orient=retargeted.robot_global_orient,
                color=prediction.color,
                export_gripper=False,
            ),
        }
        if contact_refiner is not None:
            if contact_points_export is None or contact_scores is None:
                raise RuntimeError("contact outputs are required for refinement")
            with torch.enable_grad():
                refined = contact_refiner.refine(
                    object_points=contact_points_export,
                    contact_scores=contact_scores,
                    sdf_object_points=sdf_points_export,
                    seed_trans=retargeted.robot_trans,
                    seed_global_orient=retargeted.robot_global_orient,
                    seed_joints=retargeted.robot_joints,
                )
            hand_metadata.update(
                hand_exporter.export_robot_pose(
                    output_dir=output_dir,
                    name="refined_prior",
                    joint_names=retargeted.robot_joint_names,
                    joints=refined.robot_joints,
                    trans=refined.robot_trans,
                    global_orient=refined.robot_global_orient,
                    color=REFINED_HAND_COLOR,
                    export_gripper=False,
                )
            )
        prefix = hand_exporter.debug_spec.metadata_prefix
        hand_metadata[f"{prefix}_prior_fit_error"] = dict(retargeted.fit_error)
        if contact_refiner is not None:
            hand_metadata[f"{prefix}_refined_prior_metadata"] = refined.metadata
        hand_metadata[f"{prefix}_joint_names"] = retargeted.robot_joint_names

    metadata = {
        "sample_index": int(sample_index),
        "dataset_index": int(sample["dataset_index"]),
        "split": str(sample.get("split", "")),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "frame_contract": (
            "World-frame inputs and wrist targets subtract object_bbox_center_world at "
            "the network boundary and restore it on prediction."
            if is_world
            else "Legacy camera-frame packed contract exported in the object frame."
        ),
        f"object_bbox_center_{'world' if is_world else 'camera'}": object_center.tolist(),
        f"object_partial_points_{export_frame}_ply": partial_object_path.as_posix(),
        f"mano_gt_{export_frame}_ply": gt_object_path.as_posix(),
        f"mano_prior_{export_frame}_ply": prior_object_path.as_posix(),
        f"mano_posterior_{export_frame}_ply": posterior_object_path.as_posix(),
        **hand_metadata,
        f"gt_wrist_translation_{export_frame}": gt_wrist_raw.tolist(),
        f"prior_wrist_translation_{export_frame}": prior_wrist_raw.tolist(),
        f"posterior_wrist_translation_{export_frame}": posterior_wrist_raw.tolist(),
        f"gt_mano_global_orient_{export_frame}": gt_global_orient.tolist(),
        f"prior_mano_global_orient_{export_frame}": prior_global_orient.tolist(),
        f"posterior_mano_global_orient_{export_frame}": posterior_global_orient.tolist(),
        f"gt_mano_translation_{export_frame}": gt_translation.tolist(),
        f"prior_mano_translation_{export_frame}": prior_translation.tolist(),
        f"posterior_mano_translation_{export_frame}": posterior_translation.tolist(),
        "prior_metrics": _prediction_metrics(
            wrist_raw=prior_wrist_raw,
            mano_orient_raw=prior_orient_raw,
            hand_pose_raw=prior_hand_pose_raw,
            gt_wrist_raw=gt_wrist_raw,
            gt_mano_orient_raw=gt_orient_raw,
            gt_hand_pose_raw=gt_hand_pose_raw,
        ),
        "posterior_metrics": _prediction_metrics(
            wrist_raw=posterior_wrist_raw,
            mano_orient_raw=posterior_orient_raw,
            hand_pose_raw=posterior_hand_pose_raw,
            gt_wrist_raw=gt_wrist_raw,
            gt_mano_orient_raw=gt_orient_raw,
            gt_hand_pose_raw=gt_hand_pose_raw,
        ),
    }
    if contact_scores is not None and contact_logits is not None:
        metadata.update(
            {
                "contact_ply_files": {
                    key: path.as_posix() for key, path in sorted(contact_paths.items())
                },
                "contact_score_min": float(contact_scores.min()),
                "contact_score_max": float(contact_scores.max()),
                "contact_logit_min": float(contact_logits.min()),
                "contact_logit_max": float(contact_logits.max()),
            }
        )
    if not is_world:
        metadata["camera_offset_m"] = float(_sample_numpy(sample, "camera_offset_m"))
        metadata["view_jitter_rotvec"] = _sample_numpy(
            sample, "view_jitter_rotvec"
        ).astype(float).tolist()
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _load_checkpoint(
    model: GraspGeneratorModel,
    checkpoint: dict[str, Any],
    *,
    weights: str,
) -> None:
    if weights == "ema" and "ema_state_dict" in checkpoint:
        state = dict(checkpoint["model_state_dict"])
        state.update(dict(checkpoint["ema_state_dict"]["shadow"]))
        model.load_state_dict(state)
        return
    model.load_state_dict(checkpoint["model_state_dict"])


def _predict_contact_scores(
    *,
    sample: dict[str, Any],
    backbone: GraspGeneratorModel,
    head: ContactMapHead,
    training_args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    batch = {
        key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    contact_points = batch["partial_points"]
    apply_partial_points_source(batch, args=training_args)
    if str(training_args.point_translation_normalization) != "none":
        apply_point_translation_normalization(batch, args=training_args)
        center = batch.get("object_bbox_center_world", batch.get("object_center_camera"))
        if not isinstance(center, torch.Tensor):
            raise KeyError("bbox translation requires a stored object center")
        contact_points = contact_points - center.unsqueeze(1)
    backbone_points = batch["partial_points"].to(device)
    contact_points = contact_points.to(device)
    encoded = backbone.encoder(backbone_points)
    prior = backbone.prior_encoder(
        partial_feature=encoded.latent_input,
        sample_latent=False,
    )
    output = head(
        points=contact_points,
        condition_feature=encoded.latent_input,
        prior_mu=prior.mu,
    )
    return (
        output.scores[0].detach().cpu().numpy().astype(np.float32),
        output.logits[0].detach().cpu().numpy().astype(np.float32),
    )


def _make_contact_head(checkpoint: dict[str, Any]) -> ContactMapHead:
    config = dict(checkpoint.get("contact_head_config", {}))
    allowed = {
        "point_dim",
        "condition_dim",
        "latent_dim",
        "hidden_dim",
        "num_layers",
        "dropout",
        "num_fingers",
        "binary_threshold",
    }
    return ContactMapHead(**{key: value for key, value in config.items() if key in allowed})


def _resolve_contact_backbone_checkpoint_path(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> Path:
    if args.contact_backbone_checkpoint is not None:
        path = Path(args.contact_backbone_checkpoint)
    else:
        stored = checkpoint.get("backbone_checkpoint")
        checkpoint_args = checkpoint.get("args", {})
        if not stored and isinstance(checkpoint_args, dict):
            stored = checkpoint_args.get("backbone_checkpoint")
        if not stored:
            raise ValueError(
                "contact checkpoint does not store its backbone checkpoint; "
                "pass --contact-backbone-checkpoint"
            )
        path = Path(str(stored))
    if not path.is_file():
        raise FileNotFoundError(f"contact backbone checkpoint does not exist: {path}")
    return path


def _resolve_contact_backbone_weights(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> str:
    if args.contact_backbone_weights is not None:
        return str(args.contact_backbone_weights)
    checkpoint_args = checkpoint.get("args", {})
    if isinstance(checkpoint_args, dict) and checkpoint_args.get("weights") in (
        "ema",
        "model",
    ):
        return str(checkpoint_args["weights"])
    return "ema"


def _resolve_contact_posterior_conditioning(
    contact_checkpoint: dict[str, Any],
    backbone_checkpoint: dict[str, Any],
) -> str:
    value = contact_checkpoint.get("posterior_conditioning")
    if value in ("target_film", "full_feature_only"):
        return str(value)
    for checkpoint in (contact_checkpoint, backbone_checkpoint):
        checkpoint_args = checkpoint.get("args", {})
        if isinstance(checkpoint_args, dict):
            value = checkpoint_args.get("posterior_conditioning")
            if value in ("target_film", "full_feature_only"):
                return str(value)
    return "target_film"


def _checkpoint_contract(checkpoint: dict[str, Any], key: str) -> str:
    value = checkpoint.get(key)
    checkpoint_args = checkpoint.get("args", {})
    if value is None and isinstance(checkpoint_args, dict):
        value = checkpoint_args.get(key)
    if value is None:
        raise KeyError(f"contact checkpoint does not store {key}")
    return str(value)


def _resolve_posterior_conditioning(
    checkpoint: dict[str, Any],
    *,
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    checkpoint_args = checkpoint.get("args", {})
    if isinstance(checkpoint_args, dict):
        value = checkpoint_args.get("posterior_conditioning", "target_film")
        if value in ("target_film", "full_feature_only"):
            return str(value)
    return "target_film"


def _training_args_from_checkpoint(checkpoint: dict[str, Any]) -> argparse.Namespace:
    checkpoint_args = checkpoint.get("args")
    if not isinstance(checkpoint_args, dict):
        raise KeyError("checkpoint does not contain training args")
    required = ("partial_points_source", "point_translation_normalization")
    missing = [key for key in required if key not in checkpoint_args]
    if missing:
        raise KeyError(f"checkpoint training args missing: {', '.join(missing)}")
    return argparse.Namespace(**checkpoint_args)


def _resolve_segmentation_cache_root(
    args: argparse.Namespace,
    training_args: argparse.Namespace,
) -> Path | None:
    if str(training_args.partial_points_source) != "segmentation_cache":
        if args.segmentation_cache_root is not None:
            raise ValueError(
                "--segmentation-cache-root can only be used with a segmentation_cache checkpoint"
            )
        return None
    cache_root = args.segmentation_cache_root
    if cache_root is None:
        stored = getattr(training_args, "segmentation_cache_root", None)
        if stored is not None:
            cache_root = Path(stored)
    if cache_root is None:
        raise ValueError(
            "segmentation_cache checkpoint does not store a cache path; "
            "pass --segmentation-cache-root"
        )
    if not cache_root.is_dir():
        raise FileNotFoundError(f"segmentation cache does not exist: {cache_root}")
    return cache_root


def _resolve_checkpoint_segmentation_cache_root(
    *,
    override: Path | None,
    checkpoint_args: Any,
    partial_points_source: str,
    role: str,
) -> Path | None:
    if partial_points_source != "segmentation_cache":
        return None
    cache_root = override
    if cache_root is None and isinstance(checkpoint_args, dict):
        stored = checkpoint_args.get("segmentation_cache_root")
        if stored is not None:
            cache_root = Path(str(stored))
    if cache_root is None:
        raise ValueError(
            f"{role} segmentation_cache checkpoint has no cache path; "
            "pass --segmentation-cache-root"
        )
    if not cache_root.is_dir():
        raise FileNotFoundError(f"{role} segmentation cache does not exist: {cache_root}")
    return cache_root


def _target_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspTargetNormalizer:
    target_config = checkpoint.get("target_normalization")
    if isinstance(target_config, dict):
        return GraspTargetNormalizer.from_config(target_config)
    data_config = checkpoint.get("normalization")
    if isinstance(data_config, dict):
        return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer(**data_config))
    return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer())


def _denormalized_prediction(
    prediction: Any,
    *,
    target_normalizer: GraspTargetNormalizer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wrist = prediction.wrist_translation[0].detach().cpu().numpy().astype(np.float32)
    mano_orient = prediction.mano_orient[0].detach().cpu().numpy().astype(np.float32)
    hand_pose = prediction.hand_pose[0].detach().cpu().numpy().astype(np.float32)
    return (
        target_normalizer.denormalize_wrist_translation(wrist),
        target_normalizer.denormalize_mano_orient(mano_orient),
        target_normalizer.denormalize_hand_pose(hand_pose),
    )


def _prediction_metrics(
    *,
    wrist_raw: np.ndarray,
    mano_orient_raw: np.ndarray,
    hand_pose_raw: np.ndarray,
    gt_wrist_raw: np.ndarray,
    gt_mano_orient_raw: np.ndarray,
    gt_hand_pose_raw: np.ndarray,
) -> dict[str, float]:
    wrist_raw = np.asarray(wrist_raw, dtype=np.float32).reshape(3)
    mano_orient_raw = np.asarray(mano_orient_raw, dtype=np.float32).reshape(3)
    hand_pose_raw = np.asarray(hand_pose_raw, dtype=np.float32).reshape(45)
    gt_wrist_raw = np.asarray(gt_wrist_raw, dtype=np.float32).reshape(3)
    gt_mano_orient_raw = np.asarray(gt_mano_orient_raw, dtype=np.float32).reshape(3)
    gt_hand_pose_raw = np.asarray(gt_hand_pose_raw, dtype=np.float32).reshape(45)
    mano_orient_error = mano_orient_raw - gt_mano_orient_raw
    hand_pose_error = hand_pose_raw - gt_hand_pose_raw
    return {
        "wrist_mse": float(np.mean(np.square(wrist_raw - gt_wrist_raw))),
        "wrist_translation_error_m": float(np.linalg.norm(wrist_raw[:3] - gt_wrist_raw[:3])),
        "mano_orient_rmse_rad": float(np.sqrt(np.mean(np.square(mano_orient_error)))),
        "mano_orient_rmse_deg": float(
            np.rad2deg(np.sqrt(np.mean(np.square(mano_orient_error))))
        ),
        "hand_pose_rmse_rad": float(np.sqrt(np.mean(np.square(hand_pose_error)))),
        "hand_pose_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(np.square(hand_pose_error))))),
    }


def _mano_translation_for_wrist_camera(
    *,
    mano_model: ManoModel,
    object_t_camera: np.ndarray,
    wrist_translation_camera: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    wrist_translation_object = _transform_points(
        object_t_camera,
        np.asarray(wrist_translation_camera, dtype=np.float32).reshape(1, 3),
    ).reshape(3)
    zero_translation = np.zeros(3, dtype=np.float32)
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=zero_translation,
    )
    wrist_at_zero = np.asarray(zero_output["joints"][0, 0], dtype=np.float32).reshape(3)
    return (wrist_translation_object - wrist_at_zero).astype(np.float32)


def _mano_orient_camera_to_object(
    object_t_camera: np.ndarray,
    mano_orient_camera: np.ndarray,
) -> np.ndarray:
    object_t_camera = np.asarray(object_t_camera, dtype=np.float32).reshape(4, 4)
    object_r_camera = object_t_camera[:3, :3]
    camera_r_mano = Rotation.from_rotvec(
        np.asarray(mano_orient_camera, dtype=np.float32).reshape(3)
    ).as_matrix()
    object_r_mano = object_r_camera @ camera_r_mano
    return Rotation.from_matrix(object_r_mano).as_rotvec().astype(np.float32)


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


def _mano_vertices(
    *,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
) -> np.ndarray:
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    return output["vertices"][0].astype(np.float32)


def _sample_dir_name(sample_index: int, sample: dict[str, Any]) -> str:
    object_code = str(sample["object_code"])
    grasp_index = int(sample["grasp_index"])
    return f"sample_{sample_index:06d}_{object_code}_grasp_{grasp_index:06d}"


def _sample_numpy(sample: dict[str, Any], key: str) -> np.ndarray:
    value = sample.get(key)
    if value is None:
        value = sample.get("metadata", {}).get(key)
    if value is None:
        raise KeyError(f"packed sample does not provide required debug field: {key}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(90.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
