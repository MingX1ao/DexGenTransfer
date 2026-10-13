"""Checkpoint loading and MANO geometry for point-cloud inference."""
from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch

from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, GraspTargetNormalizer
from grasp_generator.models import GraspGeneratorModel
from grasp_generator.retargeting.mano_model import ManoModel

OBJECT_COLOR = (180, 180, 180)
PRED_MANO_COLOR = (255, 130, 80)
PRED_HAND_COLOR = (230, 90, 45)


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


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)
