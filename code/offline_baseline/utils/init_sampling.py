from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from utils.contactmap_dataset import CanonicalContactSample
from utils.kinematics_module import HandKinematics
from utils.validation import validate_finite_scalar


@dataclass(frozen=True)
class InitSamplingConfig:
    urdf_path: Path
    num_candidates: int = 32
    joint_seed_labels: tuple[str, ...] = ("relaxed-open",)
    clearance: float = 0.02
    radial_jitter: float = 0.01
    apply_orientation_flip: bool = True
    random_seed: int = 0
    device: str = "cpu"


@dataclass(frozen=True)
class InitSamplingResult:
    trans: torch.Tensor
    rot6d: torch.Tensor
    joints: torch.Tensor
    joint_seed_labels: tuple[str, ...]
    joint_seed_index_per_candidate: torch.Tensor
    object_center: torch.Tensor
    object_radius: float
    palm_length: float
    sampling_radius: float


def sample_initial_hand_poses(
    sample: CanonicalContactSample,
    config: InitSamplingConfig,
) -> InitSamplingResult:
    _validate_config(config)

    device = torch.device(config.device)
    dtype = torch.float32
    hand_model = HandKinematics(config.urdf_path).to(device=device, dtype=dtype)

    obj_points = torch.from_numpy(sample.obj_points).to(device=device, dtype=dtype)
    object_center = obj_points.mean(dim=0)
    object_radius = torch.linalg.norm(obj_points - object_center.unsqueeze(0), dim=1).max()
    palm_length = hand_model.estimate_palm_length(device=device, dtype=dtype)
    sampling_radius = object_radius + palm_length + config.clearance

    generator = torch.Generator(device=device)
    generator.manual_seed(config.random_seed)

    directions = _sample_unit_vectors(
        num_vectors=config.num_candidates,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    radial_offsets = torch.empty(
        (config.num_candidates,),
        device=device,
        dtype=dtype,
    ).uniform_(-config.radial_jitter, config.radial_jitter, generator=generator)
    radii = sampling_radius + radial_offsets
    trans = object_center.unsqueeze(0) + directions * radii.unsqueeze(1)

    contact_direction_local = torch.tensor(
        [0.0, 0.0, 1.0],
        device=device,
        dtype=dtype,
    )
    if config.apply_orientation_flip:
        contact_direction_local[2] = -contact_direction_local[2]
    desired_contact_direction = -directions
    rot_mats = _batch_align_vectors(
        source=contact_direction_local.unsqueeze(0).expand(config.num_candidates, -1),
        target=desired_contact_direction,
    )
    rot6d = rot_mats[:, :, :2].reshape(config.num_candidates, 6)

    seed_bank = _build_joint_seed_bank(
        hand_model,
        joint_seed_labels=config.joint_seed_labels,
        device=device,
        dtype=dtype,
    )
    joint_seed_index_per_candidate = torch.arange(
        config.num_candidates,
        device=device,
        dtype=torch.int64,
    ) % seed_bank.shape[0]
    joints = seed_bank.index_select(dim=0, index=joint_seed_index_per_candidate).clone()

    return InitSamplingResult(
        trans=trans,
        rot6d=rot6d,
        joints=joints,
        joint_seed_labels=config.joint_seed_labels,
        joint_seed_index_per_candidate=joint_seed_index_per_candidate,
        object_center=object_center,
        object_radius=float(object_radius.item()),
        palm_length=float(palm_length.item()),
        sampling_radius=float(sampling_radius.item()),
    )


def _validate_config(config: InitSamplingConfig) -> None:
    if config.num_candidates <= 0:
        raise ValueError(f"num_candidates must be positive, got {config.num_candidates}")
    if not config.joint_seed_labels:
        raise ValueError("joint_seed_labels must contain at least one label")
    validate_finite_scalar("clearance", config.clearance)
    validate_finite_scalar("radial_jitter", config.radial_jitter)
    if config.clearance < 0.0:
        raise ValueError(f"clearance must be >= 0, got {config.clearance}")
    if config.radial_jitter < 0.0:
        raise ValueError(f"radial_jitter must be >= 0, got {config.radial_jitter}")
    if config.device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {config.device}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("InitSamplingConfig requested device='cuda' but CUDA is not available")


def _build_joint_seed_bank(
    hand_model: HandKinematics,
    *,
    joint_seed_labels: tuple[str, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    seeds: list[torch.Tensor] = []
    for label in joint_seed_labels:
        if label == "relaxed-open":
            seed = hand_model.get_relaxed_open_joints(device=device, dtype=dtype)
        elif label == "half-closed":
            seed = hand_model.get_half_closed_joints(device=device, dtype=dtype)
        elif label == "pinch-like":
            seed = hand_model.get_pinch_joints(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported joint seed label: {label}")
        seeds.append(seed)
    return torch.stack(seeds, dim=0)


def _sample_unit_vectors(
    *,
    num_vectors: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    samples = torch.randn((num_vectors, 3), generator=generator, device=device, dtype=dtype)
    return torch.nn.functional.normalize(samples, dim=1, eps=1e-8)


def _batch_align_vectors(
    *,
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    source = torch.nn.functional.normalize(source, dim=1, eps=1e-8)
    target = torch.nn.functional.normalize(target, dim=1, eps=1e-8)

    cross = torch.cross(source, target, dim=1)
    dot = (source * target).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    cross_norm = torch.linalg.norm(cross, dim=1, keepdim=True)

    eye = torch.eye(3, dtype=source.dtype, device=source.device).unsqueeze(0).expand(source.shape[0], -1, -1)
    skew = _skew_symmetric(cross)
    denom = torch.clamp(cross_norm.square(), min=1e-8)
    rotation = eye + skew + torch.matmul(skew, skew) * ((1.0 - dot).unsqueeze(-1) / denom.unsqueeze(-1))

    opposite_mask = dot.squeeze(1) < -0.9999
    if opposite_mask.any():
        fallback_axis = _orthogonal_unit_vector(source[opposite_mask])
        fallback_skew = _skew_symmetric(fallback_axis)
        rotation[opposite_mask] = eye[opposite_mask] + 2.0 * torch.matmul(
            fallback_skew,
            fallback_skew,
        )

    aligned = torch.matmul(rotation, source.unsqueeze(-1)).squeeze(-1)
    if torch.max(torch.linalg.norm(aligned - target, dim=1)) > 1e-3:
        raise RuntimeError("Vector alignment produced an invalid rotation batch")
    return rotation


def _skew_symmetric(vectors: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros((vectors.shape[0],), dtype=vectors.dtype, device=vectors.device)
    x = vectors[:, 0]
    y = vectors[:, 1]
    z = vectors[:, 2]
    return torch.stack(
        [
            torch.stack([zeros, -z, y], dim=1),
            torch.stack([z, zeros, -x], dim=1),
            torch.stack([-y, x, zeros], dim=1),
        ],
        dim=1,
    )


def _orthogonal_unit_vector(vectors: torch.Tensor) -> torch.Tensor:
    basis_x = torch.tensor([1.0, 0.0, 0.0], dtype=vectors.dtype, device=vectors.device)
    basis_y = torch.tensor([0.0, 1.0, 0.0], dtype=vectors.dtype, device=vectors.device)
    use_x = torch.abs(vectors[:, 0]) < 0.9
    basis = torch.where(use_x.unsqueeze(1), basis_x.unsqueeze(0), basis_y.unsqueeze(0))
    orthogonal = torch.cross(vectors, basis, dim=1)
    return torch.nn.functional.normalize(orthogonal, dim=1, eps=1e-8)
