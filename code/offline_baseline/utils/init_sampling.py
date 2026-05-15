from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pytorch_kinematics as pk
import torch

from utils.contactmap_dataset import CanonicalContactSample
from utils.kinematics import HandKinematics
from utils.object_sdf import SDFVolume, build_sdf_volume, query_sdf, resolve_grab_mesh_path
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
    apply_orientation_flip: bool = False
    grab_mesh_root: Path = Path("data/contactmap/GRAB")
    sdf_resolution: int = 24
    sdf_padding: float = 5e-3
    min_object_clearance: float = 2e-3
    max_object_clearance_refinement_steps: int = 64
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
    candidate_object_clearance: torch.Tensor
    candidate_clearance_adjustment: torch.Tensor


def sample_initial_hand_poses(
    sample: CanonicalContactSample,
    config: InitSamplingConfig,
    *,
    sdf_volume: SDFVolume | None = None,
) -> InitSamplingResult:
    _validate_config(config)

    device = torch.device(config.device)
    dtype = torch.float32
    hand_model = HandKinematics(config.urdf_path).to(device=device, dtype=dtype)
    sdf_volume = _resolve_sdf_volume(sample, config, sdf_volume=sdf_volume)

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
    anchor_outward_dirs = _build_anchor_outward_directions(
        anchor_normals=anchor_normals,
        object_center=object_center,
        anchor_points=anchor_points,
    )
    roll_angles = _build_roll_angle_tensor(
        config.tangential_rotation_deg,
        device=device,
        dtype=dtype,
    )
    roll_count = roll_angles.shape[0]
    directions = anchor_outward_dirs.repeat_interleave(roll_count, dim=0)
    candidate_anchor_points = anchor_points.repeat_interleave(roll_count, dim=0)
    candidate_anchor_scores = anchor_scores.repeat_interleave(roll_count)
    candidate_anchor_indices = anchor_indices.repeat_interleave(roll_count)
    candidate_roll_angles = roll_angles.repeat(anchor_points.shape[0])

    (
        directions,
        candidate_anchor_points,
        candidate_anchor_scores,
        candidate_anchor_indices,
        candidate_roll_angles,
    ) = _repeat_candidates_to_count(
        config.num_candidates,
        directions,
        candidate_anchor_points,
        candidate_anchor_scores,
        candidate_anchor_indices,
        candidate_roll_angles,
    )
    candidate_pool_size = directions.shape[0]
    radial_offsets = torch.empty(
        (candidate_pool_size,),
        device=device,
        dtype=dtype,
    ).uniform_(-config.radial_jitter, config.radial_jitter, generator=generator)
    anchor_offsets = torch.clamp(
        palm_length + config.clearance + radial_offsets,
        min=config.min_object_clearance,
    )
    trans = candidate_anchor_points + directions * anchor_offsets.unsqueeze(1)

    grasp_direction_local = hand_model.estimate_local_contact_direction(
        device=device,
        dtype=dtype,
    )
    if config.apply_orientation_flip:
        grasp_direction_local = -grasp_direction_local
    desired_grasp_direction = torch.nn.functional.normalize(
        candidate_anchor_points - trans,
        dim=1,
        eps=1e-8,
    )
    rot_mats = _build_object_facing_rotations(
        local_grasp_direction=grasp_direction_local,
        target_grasp_directions=desired_grasp_direction,
        roll_angles_deg=candidate_roll_angles,
    )
    rot6d = pk.matrix_to_rotation_6d(rot_mats)

    seed_bank = _build_joint_seed_bank(
        hand_model,
        joint_seed_labels=config.joint_seed_labels,
        device=device,
        dtype=dtype,
    )
    joint_seed_index_per_candidate = torch.arange(
        candidate_pool_size,
        device=device,
        dtype=torch.int64,
    ) % seed_bank.shape[0]
    joints = seed_bank.index_select(dim=0, index=joint_seed_index_per_candidate).clone()
    trans, candidate_object_clearance, candidate_clearance_adjustment = (
        _refine_translations_to_clear_object(
            hand_model=hand_model,
            sdf_volume=sdf_volume,
            trans=trans,
            rot6d=rot6d,
            joints=joints,
            directions=directions,
            min_object_clearance=config.min_object_clearance,
            max_steps=config.max_object_clearance_refinement_steps,
        )
    )
    _validate_object_facing_rotations(
        rot6d=rot6d,
        trans=trans,
        anchor_points=candidate_anchor_points,
        local_grasp_direction=grasp_direction_local,
    )

    (
        trans,
        rot6d,
        joints,
        candidate_anchor_scores,
        candidate_anchor_indices,
        joint_seed_index_per_candidate,
        candidate_object_clearance,
        candidate_clearance_adjustment,
    ) = _take_first_n(
        config.num_candidates,
        trans,
        rot6d,
        joints,
        candidate_anchor_scores,
        candidate_anchor_indices,
        joint_seed_index_per_candidate,
        candidate_object_clearance,
        candidate_clearance_adjustment,
    )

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
        candidate_object_clearance=candidate_object_clearance,
        candidate_clearance_adjustment=candidate_clearance_adjustment,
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
    validate_finite_scalar("sdf_padding", config.sdf_padding)
    validate_finite_scalar("min_object_clearance", config.min_object_clearance)
    if config.clearance < 0.0:
        raise ValueError(f"clearance must be >= 0, got {config.clearance}")
    if config.radial_jitter < 0.0:
        raise ValueError(f"radial_jitter must be >= 0, got {config.radial_jitter}")
    if config.min_anchor_separation < 0.0:
        raise ValueError(
            f"min_anchor_separation must be >= 0, got {config.min_anchor_separation}"
        )
    if config.sdf_resolution <= 1:
        raise ValueError(f"sdf_resolution must be > 1, got {config.sdf_resolution}")
    if config.sdf_padding < 0.0:
        raise ValueError(f"sdf_padding must be >= 0, got {config.sdf_padding}")
    if config.min_object_clearance < 0.0:
        raise ValueError(
            f"min_object_clearance must be >= 0, got {config.min_object_clearance}"
        )
    if config.max_object_clearance_refinement_steps <= 0:
        raise ValueError(
            "max_object_clearance_refinement_steps must be positive, got "
            f"{config.max_object_clearance_refinement_steps}"
        )
    if not config.tangential_rotation_deg:
        raise ValueError("tangential_rotation_deg must contain at least one angle")
    if config.device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {config.device}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("InitSamplingConfig requested device='cuda' but CUDA is not available")


def _resolve_sdf_volume(
    sample: CanonicalContactSample,
    config: InitSamplingConfig,
    *,
    sdf_volume: SDFVolume | None,
) -> SDFVolume:
    if sdf_volume is not None:
        return sdf_volume
    mesh_path = resolve_grab_mesh_path(
        sample.metadata["mesh_source"],
        grab_root=config.grab_mesh_root,
    )
    return build_sdf_volume(
        mesh_path,
        resolution=config.sdf_resolution,
        padding=config.sdf_padding,
    )


def _repeat_candidates_to_count(
    count: int,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    if tensors[0].shape[0] >= count:
        return tensors
    repeat_count = math.ceil(count / tensors[0].shape[0])
    return tuple(tensor.repeat((repeat_count,) + (1,) * (tensor.ndim - 1)) for tensor in tensors)


def _take_first_n(
    count: int,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return tuple(tensor[:count] for tensor in tensors)


def _build_anchor_outward_directions(
    *,
    anchor_normals: torch.Tensor,
    object_center: torch.Tensor,
    anchor_points: torch.Tensor,
) -> torch.Tensor:
    radial_dirs = torch.nn.functional.normalize(
        anchor_points - object_center.unsqueeze(0),
        dim=1,
        eps=1e-8,
    )
    normal_dirs = torch.nn.functional.normalize(anchor_normals, dim=1, eps=1e-8)
    normal_alignment = (normal_dirs * radial_dirs).sum(dim=1, keepdim=True)
    normal_dirs = torch.where(normal_alignment >= 0.0, normal_dirs, -normal_dirs)
    return torch.nn.functional.normalize(
        0.75 * normal_dirs + 0.25 * radial_dirs,
        dim=1,
        eps=1e-8,
    )


def _build_roll_angle_tensor(
    tangential_rotation_deg: tuple[float, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    roll_angles: list[float] = []
    for angle_deg in tangential_rotation_deg:
        _append_unique_angle(roll_angles, float(angle_deg))
        if abs(angle_deg) > 1e-6:
            _append_unique_angle(roll_angles, float(-angle_deg))
    return torch.tensor(roll_angles, device=device, dtype=dtype)


def _append_unique_angle(roll_angles: list[float], angle_deg: float) -> None:
    if not any(abs(existing - angle_deg) <= 1e-6 for existing in roll_angles):
        roll_angles.append(angle_deg)


def _build_object_facing_rotations(
    *,
    local_grasp_direction: torch.Tensor,
    target_grasp_directions: torch.Tensor,
    roll_angles_deg: torch.Tensor,
) -> torch.Tensor:
    align_rotations = _batch_align_vectors(
        source=local_grasp_direction.unsqueeze(0).expand(
            target_grasp_directions.shape[0],
            -1,
        ),
        target=target_grasp_directions,
    )
    roll_rotations = _axis_angle_rotation(
        axes=target_grasp_directions,
        angles=roll_angles_deg * math.pi / 180.0,
    )
    return torch.matmul(roll_rotations, align_rotations)


def _validate_object_facing_rotations(
    *,
    rot6d: torch.Tensor,
    trans: torch.Tensor,
    anchor_points: torch.Tensor,
    local_grasp_direction: torch.Tensor,
) -> None:
    rotations = pk.rotation_6d_to_matrix(rot6d)
    world_grasp_direction = torch.matmul(
        rotations,
        local_grasp_direction.view(1, 3, 1).expand(rot6d.shape[0], -1, -1),
    ).squeeze(-1)
    target_direction = torch.nn.functional.normalize(
        anchor_points - trans,
        dim=1,
        eps=1e-8,
    )
    alignment = (world_grasp_direction * target_direction).sum(dim=1)
    if torch.any(alignment < 0.95):
        raise RuntimeError(
            "Initial pose sampler produced a hand orientation that does not face the object; "
            f"minimum alignment is {alignment.min().item():.6f}"
        )


def _refine_translations_to_clear_object(
    *,
    hand_model: HandKinematics,
    sdf_volume: SDFVolume,
    trans: torch.Tensor,
    rot6d: torch.Tensor,
    joints: torch.Tensor,
    directions: torch.Tensor,
    min_object_clearance: float,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    trans = trans.clone()
    accumulated_adjustment = torch.zeros(
        (trans.shape[0],),
        device=trans.device,
        dtype=trans.dtype,
    )
    min_clearance = torch.tensor(
        min_object_clearance,
        device=trans.device,
        dtype=trans.dtype,
    )

    with torch.no_grad():
        for _ in range(max_steps):
            hand_output = hand_model.forward(trans, rot6d, joints)
            sampled_sdf = query_sdf(sdf_volume, hand_output.collision_points)
            max_signed_distance = sampled_sdf.max(dim=1).values
            violation = max_signed_distance + min_clearance
            invalid = violation > 0.0
            if not invalid.any():
                break
            push_distance = torch.clamp(
                2.0 * violation[invalid] + 1e-4,
                min=5e-3,
            )
            trans[invalid] = trans[invalid] + directions[invalid] * push_distance.unsqueeze(1)
            accumulated_adjustment[invalid] += push_distance

        hand_output = hand_model.forward(trans, rot6d, joints)
        sampled_sdf = query_sdf(sdf_volume, hand_output.collision_points)
        max_signed_distance = sampled_sdf.max(dim=1).values
        if torch.any(max_signed_distance > -min_clearance):
            worst_violation = torch.max(max_signed_distance + min_clearance).item()
            raise RuntimeError(
                "Failed to sample collision-free initial poses with the requested object "
                f"clearance; worst residual violation is {worst_violation:.6f} m"
            )
        object_clearance = -max_signed_distance

    return trans, object_clearance, accumulated_adjustment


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


def _axis_angle_rotation(
    *,
    axes: torch.Tensor,
    angles: torch.Tensor,
) -> torch.Tensor:
    axes = torch.nn.functional.normalize(axes, dim=1, eps=1e-8)
    cos = torch.cos(angles).view(-1, 1, 1)
    sin = torch.sin(angles).view(-1, 1, 1)
    eye = torch.eye(3, dtype=axes.dtype, device=axes.device).unsqueeze(0).expand(
        axes.shape[0],
        -1,
        -1,
    )
    outer = axes.unsqueeze(2) * axes.unsqueeze(1)
    skew = _skew_symmetric(axes)
    return cos * eye + (1.0 - cos) * outer + sin * skew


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
