"""Shared checkpoint weights, normalization, architecture, and frame contracts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, GraspTargetNormalizer
from grasp_generator.models import GraspGeneratorModel, PointNetPlusPlusSegmentation


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def load_model_weights(
    model: GraspGeneratorModel, checkpoint: dict[str, Any], *, weights: str
) -> None:
    if weights == "ema" and "ema_state_dict" in checkpoint:
        state = dict(checkpoint["model_state_dict"])
        state.update(dict(checkpoint["ema_state_dict"]["shadow"]))
        model.load_state_dict(state)
        return
    if weights not in {"model", "ema"}:
        raise ValueError("weights must be 'ema' or 'model'")
    model.load_state_dict(checkpoint["model_state_dict"])


def resolve_posterior_conditioning(
    checkpoint: dict[str, Any],
    *,
    requested: str,
    contract_checkpoint: dict[str, Any] | None = None,
) -> str:
    if requested != "auto":
        if requested not in {"target_film", "full_feature_only"}:
            raise ValueError("invalid posterior_conditioning")
        return requested
    for candidate in (contract_checkpoint, checkpoint):
        if not candidate:
            continue
        value = candidate.get("posterior_conditioning")
        if value in {"target_film", "full_feature_only"}:
            return str(value)
        args = candidate.get("args", {})
        if isinstance(args, dict) and args.get("posterior_conditioning") in {
            "target_film", "full_feature_only"
        }:
            return str(args["posterior_conditioning"])
    return "target_film"


def make_segmentation_model(checkpoint: dict[str, Any]) -> PointNetPlusPlusSegmentation:
    config = dict(checkpoint.get("model_config", {}))
    allowed = {"point_dim", "hidden_dim", "first_center_count", "second_center_count", "dropout"}
    return PointNetPlusPlusSegmentation(
        **{key: value for key, value in config.items() if key in allowed}
    )


def target_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspTargetNormalizer:
    config = checkpoint.get("target_normalization")
    if isinstance(config, dict):
        return GraspTargetNormalizer.from_config(config)
    return GraspTargetNormalizer.from_data_normalizer(data_normalizer_from_checkpoint(checkpoint))


def data_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspDataNormalizer:
    config = checkpoint.get("normalization")
    if not isinstance(config, dict):
        return GraspDataNormalizer()
    allowed = {"point_scale_m", "wrist_translation_scale_m", "mano_pose_scale_rad", "hand_joint_scale_rad"}
    return GraspDataNormalizer(**{key: value for key, value in config.items() if key in allowed})


def checkpoint_contract(checkpoint: dict[str, Any], key: str) -> str:
    value = checkpoint.get(key)
    args = checkpoint.get("args", {})
    if value is None and isinstance(args, dict):
        value = args.get(key)
    if value is None:
        raise KeyError(f"checkpoint does not store {key}")
    return str(value)


def partial_points_source(checkpoint: dict[str, Any]) -> str:
    return checkpoint_contract(checkpoint, "partial_points_source")


def point_translation_normalization(checkpoint: dict[str, Any]) -> str:
    return checkpoint_contract(checkpoint, "point_translation_normalization")


def require_world_contract(checkpoint: dict[str, Any], role: str) -> None:
    contract = checkpoint.get("coordinate_contract")
    if not isinstance(contract, dict):
        raise ValueError(f"{role} checkpoint has no coordinate_contract")
    frame = contract.get("physical_frame")
    if frame != "robodex_world_z_up":
        raise ValueError(f"{role} checkpoint is not world-frame compatible: {frame!r}")
    view = checkpoint.get("pointcloud_view")
    if view != "fused":
        raise ValueError(f"{role} checkpoint is not fused-view compatible: {view!r}")


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
