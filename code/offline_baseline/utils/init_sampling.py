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
    num_surface_anchors: int = 6
    min_anchor_separation: float = 0.03
    tangential_rotation_deg: tuple[float, ...] = (-20.0, 0.0, 20.0)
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
    candidate_anchor_scores: torch.Tensor
    candidate_anchor_indices: torch.Tensor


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
    obj_normals = torch.from_numpy(sample.obj_normals).to(device=device, dtype=dtype)

    generator = torch.Generator(device=device)
    generator.manual_seed(config.random_seed)

    anchor_points, anchor_normals, anchor_scores, anchor_indices = _select_surface_anchors(
        obj_points=obj_points,
        obj_normals=obj_normals,
        object_center=object_center,
        num_anchors=config.num_surface_anchors,
        min_anchor_separation=config.min_anchor_separation,
    )
    directions = _build_candidate_directions(
        anchor_normals=anchor_normals,
        object_center=object_center,
        anchor_points=anchor_points,
        tangential_rotation_deg=config.tangential_rotation_deg,
        device=device,
        dtype=dtype,
    )
    anchor_repeat_count = directions.shape[0] // anchor_points.shape[0]
    candidate_anchor_scores = anchor_scores.repeat_interleave(anchor_repeat_count)
    candidate_anchor_indices = anchor_indices.repeat_interleave(anchor_repeat_count)
    if directions.shape[0] < config.num_candidates:
        raise RuntimeError(
            "Rule-based initializer generated fewer candidates than requested: "
            f"{directions.shape[0]} < {config.num_candidates}"
        )
    directions = directions[: config.num_candidates]
    candidate_anchor_scores = candidate_anchor_scores[: config.num_candidates]
    candidate_anchor_indices = candidate_anchor_indices[: config.num_candidates]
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
        candidate_anchor_scores=candidate_anchor_scores,
        candidate_anchor_indices=candidate_anchor_indices,
    )


def _validate_config(config: InitSamplingConfig) -> None:
    if config.num_candidates <= 0:
        raise ValueError(f"num_candidates must be positive, got {config.num_candidates}")
    if config.num_surface_anchors <= 0:
        raise ValueError(
            f"num_surface_anchors must be positive, got {config.num_surface_anchors}"
        )
    if not config.joint_seed_labels:
        raise ValueError("joint_seed_labels must contain at least one label")
    validate_finite_scalar("clearance", config.clearance)
    validate_finite_scalar("radial_jitter", config.radial_jitter)
    validate_finite_scalar("min_anchor_separation", config.min_anchor_separation)
    if config.clearance < 0.0:
        raise ValueError(f"clearance must be >= 0, got {config.clearance}")
    if config.radial_jitter < 0.0:
        raise ValueError(f"radial_jitter must be >= 0, got {config.radial_jitter}")
    if config.min_anchor_separation < 0.0:
        raise ValueError(
            f"min_anchor_separation must be >= 0, got {config.min_anchor_separation}"
        )
    if not config.tangential_rotation_deg:
        raise ValueError("tangential_rotation_deg must contain at least one angle")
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


def _select_surface_anchors(
    *,
    obj_points: torch.Tensor,
    obj_normals: torch.Tensor,
    object_center: torch.Tensor,
    num_anchors: int,
    min_anchor_separation: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    centered_points = obj_points - object_center.unsqueeze(0)
    point_radii = torch.linalg.norm(centered_points, dim=1)
    outward_dirs = torch.nn.functional.normalize(centered_points, dim=1, eps=1e-8)
    normal_alignment = torch.clamp((outward_dirs * obj_normals).sum(dim=1), min=0.0)
    anchor_scores = point_radii + 0.5 * normal_alignment
    sorted_indices = torch.argsort(anchor_scores, descending=True)

    selected: list[int] = []
    for index_tensor in sorted_indices:
        index = int(index_tensor.item())
        candidate_point = obj_points[index]
        if not selected:
            selected.append(index)
        else:
            selected_points = obj_points[selected]
            min_distance = torch.min(
                torch.linalg.norm(selected_points - candidate_point.unsqueeze(0), dim=1)
            )
            if min_distance >= min_anchor_separation:
                selected.append(index)
        if len(selected) == num_anchors:
            break

    if len(selected) < num_anchors:
        for index_tensor in sorted_indices:
            index = int(index_tensor.item())
            if index not in selected:
                selected.append(index)
            if len(selected) == num_anchors:
                break

    selected_indices = torch.tensor(selected, device=obj_points.device, dtype=torch.int64)
    return (
        obj_points.index_select(dim=0, index=selected_indices),
        obj_normals.index_select(dim=0, index=selected_indices),
        anchor_scores.index_select(dim=0, index=selected_indices),
        selected_indices,
    )


def _build_candidate_directions(
    *,
    anchor_normals: torch.Tensor,
    object_center: torch.Tensor,
    anchor_points: torch.Tensor,
    tangential_rotation_deg: tuple[float, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    approach_dirs = torch.nn.functional.normalize(anchor_normals, dim=1, eps=1e-8)
    center_dirs = torch.nn.functional.normalize(
        object_center.unsqueeze(0) - anchor_points,
        dim=1,
        eps=1e-8,
    )
    tangent_1 = center_dirs - (center_dirs * approach_dirs).sum(dim=1, keepdim=True) * approach_dirs
    tangent_1_norm = torch.linalg.norm(tangent_1, dim=1, keepdim=True)
    fallback_tangent = _orthogonal_unit_vector(approach_dirs)
    tangent_1 = torch.where(
        tangent_1_norm > 1e-6,
        tangent_1 / torch.clamp(tangent_1_norm, min=1e-8),
        fallback_tangent,
    )
    tangent_2 = torch.nn.functional.normalize(
        torch.cross(approach_dirs, tangent_1, dim=1),
        dim=1,
        eps=1e-8,
    )

    candidate_dirs: list[torch.Tensor] = []
    for angle_deg in tangential_rotation_deg:
        angle_rad = angle_deg * np.pi / 180.0
        angle_cos = torch.cos(torch.tensor(angle_rad, device=device, dtype=dtype))
        angle_sin = torch.sin(torch.tensor(angle_rad, device=device, dtype=dtype))
        rotated = angle_cos * approach_dirs + angle_sin * tangent_1
        candidate_dirs.append(torch.nn.functional.normalize(rotated, dim=1, eps=1e-8))
        if abs(angle_deg) > 1e-6:
            mirrored = angle_cos * approach_dirs - angle_sin * tangent_1
            candidate_dirs.append(torch.nn.functional.normalize(mirrored, dim=1, eps=1e-8))

    return torch.cat(candidate_dirs, dim=0)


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
