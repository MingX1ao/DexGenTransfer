from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from anygrasp_sapien.rl.action_transform import RobotHandTarget
from anygrasp_sapien.rl.contact_surface_regions import (
    FingerSurfaceRegions,
    build_sharpa_finger_surface_regions,
)


@dataclass(frozen=True)
class VirtualGeometryConfig:
    collision_samples_per_geometry: int = 64
    normal_neighbors: int = 16
    contact_distance_m: float = 0.008
    contact_temperature_m: float = 0.004
    contact_topk_fraction: float = 0.10
    normal_alignment_threshold: float = 0.5
    normal_alignment_temperature: float = 0.1
    inner_max_angle_deg: float = 60.0
    undesired_contact_distance_m: float = 0.002
    undesired_contact_temperature_m: float = 0.001
    undesired_contact_topk_fraction: float = 0.02
    fingertip_coverage_weight: float = 0.40
    distal_coverage_weight: float = 0.25
    middle_coverage_weight: float = 0.20
    proximal_coverage_weight: float = 0.15

    def __post_init__(self) -> None:
        for name in (
            "collision_samples_per_geometry",
            "normal_neighbors",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "contact_distance_m",
            "contact_temperature_m",
            "normal_alignment_temperature",
            "undesired_contact_distance_m",
            "undesired_contact_temperature_m",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("contact_topk_fraction", "undesired_contact_topk_fraction"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if not -1.0 <= self.normal_alignment_threshold <= 1.0:
            raise ValueError("normal_alignment_threshold must be in [-1, 1]")
        if not 0.0 < self.inner_max_angle_deg < 90.0:
            raise ValueError("inner_max_angle_deg must be between 0 and 90")
        for name in (
            "fingertip_coverage_weight",
            "distal_coverage_weight",
            "middle_coverage_weight",
            "proximal_coverage_weight",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if (
            self.fingertip_coverage_weight
            + self.distal_coverage_weight
            + self.proximal_coverage_weight
            <= 0.0
        ):
            raise ValueError(
                "at least one fingertip/distal/proximal coverage weight must be positive"
            )


@dataclass(frozen=True)
class VirtualGeometryResult:
    contact_feasibility: float
    inner_contact_coverage: float
    antipodal_score: float
    undesired_contact_score: float
    max_penetration_depth_m: float
    inner_contact_by_finger: dict[str, float]
    inner_coverage_by_finger: dict[str, float]
    inner_coverage_by_segment: dict[str, float]

    def diagnostics(self) -> dict[str, object]:
        return {
            "contact_feasibility": self.contact_feasibility,
            "inner_contact_coverage": self.inner_contact_coverage,
            "antipodal_score": self.antipodal_score,
            "undesired_contact_score": self.undesired_contact_score,
            "max_penetration_depth_m": self.max_penetration_depth_m,
            "inner_contact_by_finger": dict(self.inner_contact_by_finger),
            "inner_coverage_by_finger": dict(self.inner_coverage_by_finger),
            "inner_coverage_by_segment": dict(self.inner_coverage_by_segment),
        }


class VirtualContactEvaluator:
    schema_version = 8

    def __init__(self, robot_model, *, config: VirtualGeometryConfig | None = None) -> None:
        self.robot_model = robot_model
        self.config = VirtualGeometryConfig() if config is None else config
        self.surface_regions = build_sharpa_finger_surface_regions(
            robot_model,
            samples_per_geometry=self.config.collision_samples_per_geometry,
            inner_max_angle_deg=self.config.inner_max_angle_deg,
        )

    def contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "geometry_source": "object_and_finger_surface_geometry",
            "finger_links": list(self.robot_model.spec.contact_links),
            "semantic_finger_links": [
                patch.link_name for patch in self.surface_regions.patches
            ],
            "surface_region_schema": 1,
            **asdict(self.config),
        }

    @torch.no_grad()
    def evaluate(
        self,
        target: RobotHandTarget,
        *,
        object_points: np.ndarray,
        collision_geometry=None,
        object_pose_world: np.ndarray | None = None,
    ) -> VirtualGeometryResult:
        device = getattr(self.robot_model, "_device", torch.device("cpu"))
        points = torch.as_tensor(object_points, dtype=torch.float32, device=device)
        outward_normals = _estimate_outward_normals(points, self.config.normal_neighbors)
        trans = torch.as_tensor(
            target.root_translation, dtype=torch.float32, device=device
        ).reshape(1, 3)
        orient = torch.as_tensor(
            target.root_orientation, dtype=torch.float32, device=device
        ).reshape(1, 3)
        joints = torch.as_tensor(
            target.joints, dtype=torch.float32, device=device
        ).reshape(1, -1)

        posed_patches = _pose_surface_regions(
            self.robot_model,
            self.surface_regions,
            trans=trans,
            orient=orient,
            joints=joints,
        )
        semantic_points = torch.cat([item[1] for item in posed_patches], dim=0)
        semantic_query = _query_object_surface(
            semantic_points,
            object_points=points,
            object_outward_normals=outward_normals,
            collision_geometry=collision_geometry,
            object_pose_world=object_pose_world,
        )

        by_finger: dict[str, dict[str, list]] = {
            name: {
                "contact": [],
                "coverage": [],
                "coverage_weight": [],
                "points": [],
                "normals": [],
                "quality": [],
            }
            for name in ("thumb", "index", "middle", "ring", "pinky")
        }
        undesired_confidences = []
        coverage_by_segment: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("fingertip", "distal", "middle", "proximal")
        }
        penetration_values = [semantic_query.penetration_depths]
        offset = 0
        for patch, patch_points, patch_normals, inner_mask in posed_patches:
            count = patch_points.shape[0]
            selection = slice(offset, offset + count)
            distances = semantic_query.distances[selection]
            object_normals = semantic_query.inward_normals[selection]
            distance_confidence = torch.sigmoid(
                (self.config.contact_distance_m - distances)
                / self.config.contact_temperature_m
            )
            alignment = torch.sum(patch_normals * object_normals, dim=1)
            alignment_confidence = torch.sigmoid(
                (alignment - self.config.normal_alignment_threshold)
                / self.config.normal_alignment_temperature
            )
            inner_quality = (distance_confidence * alignment_confidence)[inner_mask]
            finger = by_finger[patch.finger]
            finger["contact"].append(
                _topk_mean(inner_quality, self.config.contact_topk_fraction)
            )
            patch_coverage = _mean_or_zero(inner_quality)
            finger["coverage"].append(patch_coverage)
            coverage_by_segment[patch.segment].append(patch_coverage)
            finger["coverage_weight"].append(
                _coverage_weight(self.config, patch.segment)
            )
            finger["points"].append(patch_points[inner_mask])
            finger["normals"].append(object_normals[inner_mask])
            finger["quality"].append(inner_quality)
            outer_distances = distances[~inner_mask]
            undesired_confidences.append(
                torch.sigmoid(
                    (self.config.undesired_contact_distance_m - outer_distances)
                    / self.config.undesired_contact_temperature_m
                )
            )
            offset += count

        semantic_links = {patch.link_name for patch in self.surface_regions.patches}
        other_links = tuple(
            name
            for name in self.robot_model.collision_link_names
            if name not in semantic_links
        )
        if other_links:
            other_points = self.robot_model.collision_surface_points(
                trans=trans,
                global_orient=orient,
                joints=joints,
                samples_per_geometry=self.config.collision_samples_per_geometry,
                link_names=other_links,
            )[0]
            other_query = _query_object_surface(
                other_points,
                object_points=points,
                object_outward_normals=outward_normals,
                collision_geometry=collision_geometry,
                object_pose_world=object_pose_world,
            )
            undesired_confidences.append(
                torch.sigmoid(
                    (self.config.undesired_contact_distance_m - other_query.distances)
                    / self.config.undesired_contact_temperature_m
                )
            )
            penetration_values.append(other_query.penetration_depths)

        finger_confidences = []
        finger_coverages = []
        finger_contact_points = []
        finger_contact_normals = []
        for finger_name in ("thumb", "index", "middle", "ring", "pinky"):
            values = by_finger[finger_name]
            finger_confidences.append(torch.stack(values["contact"]).max())
            coverage_weights = torch.as_tensor(
                values["coverage_weight"], dtype=points.dtype, device=device
            )
            finger_coverages.append(
                torch.sum(torch.stack(values["coverage"]) * coverage_weights)
                / coverage_weights.sum()
            )
            contact_points = torch.cat(values["points"], dim=0)
            contact_normals = torch.cat(values["normals"], dim=0)
            quality = torch.cat(values["quality"], dim=0)
            normalized_quality = quality / quality.sum().clamp_min(1e-8)
            finger_contact_points.append(
                torch.sum(contact_points * normalized_quality[:, None], dim=0)
            )
            finger_contact_normals.append(
                torch.nn.functional.normalize(
                    torch.sum(contact_normals * normalized_quality[:, None], dim=0),
                    dim=0,
                )
            )

        finger_confidence_t = torch.stack(finger_confidences)
        opposing_confidence = torch.topk(finger_confidence_t[1:], k=3).values
        feasibility = torch.sqrt(
            finger_confidence_t[0] * opposing_confidence[-1]
        )
        inner_coverage = torch.stack(finger_coverages).mean()
        antipodal_score = _thumb_closure_score(
            torch.stack(finger_contact_points),
            torch.stack(finger_contact_normals),
            finger_confidence_t,
        )
        undesired_contact = _topk_mean(
            torch.cat(undesired_confidences),
            self.config.undesired_contact_topk_fraction,
        )
        max_penetration = torch.cat(penetration_values).max()
        finger_names = ("thumb", "index", "middle", "ring", "pinky")

        return VirtualGeometryResult(
            contact_feasibility=float(feasibility.cpu()),
            inner_contact_coverage=float(inner_coverage.cpu()),
            antipodal_score=float(antipodal_score.cpu()),
            undesired_contact_score=float(undesired_contact.cpu()),
            max_penetration_depth_m=float(max_penetration.cpu()),
            inner_contact_by_finger={
                name: float(value.cpu())
                for name, value in zip(finger_names, finger_confidence_t)
            },
            inner_coverage_by_finger={
                name: float(value.cpu())
                for name, value in zip(finger_names, finger_coverages)
            },
            inner_coverage_by_segment={
                name: float(torch.stack(values).mean().cpu())
                for name, values in coverage_by_segment.items()
                if values
            },
        )


@dataclass(frozen=True)
class _ObjectSurfaceQuery:
    distances: torch.Tensor
    inward_normals: torch.Tensor
    penetration_depths: torch.Tensor


def _pose_surface_regions(
    robot_model,
    regions: FingerSurfaceRegions,
    *,
    trans: torch.Tensor,
    orient: torch.Tensor,
    joints: torch.Tensor,
):
    root_rotation = robot_model._axis_angle_to_matrix(orient)[0]
    fk_results = robot_model.chain.forward_kinematics(joints)
    posed = []
    for patch in regions.patches:
        local_points = torch.as_tensor(
            patch.points_local, dtype=trans.dtype, device=trans.device
        )
        local_normals = torch.as_tensor(
            patch.normals_local, dtype=trans.dtype, device=trans.device
        )
        link_transform = fk_results[patch.link_name]
        link_points = link_transform.transform_points(local_points.unsqueeze(0))[0]
        link_rotation = link_transform.get_matrix()[0, :3, :3]
        link_normals = local_normals @ link_rotation.T
        world_points = link_points @ root_rotation.T + trans[0]
        world_normals = torch.nn.functional.normalize(
            link_normals @ root_rotation.T, dim=1
        )
        inner_mask = torch.as_tensor(
            patch.inner_mask, dtype=torch.bool, device=trans.device
        )
        posed.append((patch, world_points, world_normals, inner_mask))
    return posed


def _query_object_surface(
    query_points: torch.Tensor,
    *,
    object_points: torch.Tensor,
    object_outward_normals: torch.Tensor,
    collision_geometry,
    object_pose_world,
) -> _ObjectSurfaceQuery:
    if collision_geometry is not None:
        if object_pose_world is None:
            raise ValueError("object_pose_world is required with collision_geometry")
        result = collision_geometry.query(query_points, object_pose_world)
        return _ObjectSurfaceQuery(
            distances=result.distances_m,
            inward_normals=result.inward_normals_world,
            penetration_depths=result.penetration_depths_m,
        )
    distances, nearest = torch.cdist(
        query_points.unsqueeze(0), object_points.unsqueeze(0)
    )[0].min(dim=1)
    closest = object_points[nearest]
    outward = object_outward_normals[nearest]
    signed_distance = torch.sum((query_points - closest) * outward, dim=1)
    return _ObjectSurfaceQuery(
        distances=distances,
        inward_normals=-outward,
        penetration_depths=torch.relu(-signed_distance),
    )


def _topk_mean(values: torch.Tensor, fraction: float) -> torch.Tensor:
    if values.numel() == 0:
        return torch.zeros((), dtype=values.dtype, device=values.device)
    count = max(1, min(values.numel(), math.ceil(values.numel() * fraction)))
    return torch.topk(values, k=count).values.mean()


def _mean_or_zero(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return torch.zeros((), dtype=values.dtype, device=values.device)
    return values.mean()


def _coverage_weight(config: VirtualGeometryConfig, segment: str) -> float:
    return float(getattr(config, f"{segment}_coverage_weight"))


def _thumb_closure_score(
    points: torch.Tensor,
    normals: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    scores = []
    thumb = 0
    for other in range(1, points.shape[0]):
        direction = torch.nn.functional.normalize(points[other] - points[thumb], dim=0)
        thumb_alignment = torch.relu(torch.dot(normals[thumb], direction))
        other_alignment = torch.relu(torch.dot(normals[other], -direction))
        scores.append(
            confidence[thumb]
            * confidence[other]
            * torch.minimum(thumb_alignment, other_alignment)
        )
    values = torch.topk(torch.stack(scores), k=min(3, len(scores))).values
    return values.mean()


def _estimate_outward_normals(points: torch.Tensor, neighbors: int) -> torch.Tensor:
    count = min(int(neighbors), int(points.shape[0]) - 1)
    distances = torch.cdist(points.unsqueeze(0), points.unsqueeze(0))[0]
    indices = torch.topk(distances, k=count + 1, largest=False).indices[:, 1:]
    neighborhoods = points[indices]
    centered = neighborhoods - neighborhoods.mean(dim=1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered / float(count)
    normals = torch.linalg.eigh(covariance).eigenvectors[:, :, 0]
    reference = points - points.mean(dim=0, keepdim=True)
    normals = torch.nn.functional.normalize(normals, dim=1)
    return torch.where(
        torch.sum(normals * reference, dim=1, keepdim=True) < 0,
        -normals,
        normals,
    )
