from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from anygrasp_sapien.rl.action_transform import RobotHandTarget
from grasp_generator.mano_data_generation.force_closure import _force_closure_margin


@dataclass(frozen=True)
class VirtualGeometryConfig:
    collision_samples_per_geometry: int = 64
    normal_neighbors: int = 16
    candidate_count: int = 32
    candidate_separation_m: float = 0.01
    contact_distance_m: float = 0.008
    contact_temperature_m: float = 0.004
    friction_mu: float = 0.8
    cone_edges: int = 8
    qfc_scale: float = 1e-3
    wrench_balance_scale: float = 1e-2


@dataclass(frozen=True)
class VirtualGeometryResult:
    finger_positions: np.ndarray
    finger_normals: np.ndarray
    finger_distances: np.ndarray
    candidate_points: np.ndarray
    candidate_normals: np.ndarray
    candidate_scores: np.ndarray
    contact_feasibility: float
    antipodal_score: float
    force_closure_quality: float
    contact_coverage: float
    wrench_imbalance: float
    qfc_margin: float
    max_penetration_depth_m: float
    thumb_penetration_depth_m: float
    max_nonthumb_penetration_depth_m: float

    def diagnostics(self) -> dict[str, object]:
        return {
            "finger_distances_m": self.finger_distances.astype(float).tolist(),
            "contact_feasibility": self.contact_feasibility,
            "antipodal_score": self.antipodal_score,
            "force_closure_quality": self.force_closure_quality,
            "contact_coverage": self.contact_coverage,
            "wrench_imbalance": self.wrench_imbalance,
            "qfc_margin": self.qfc_margin,
            "max_penetration_depth_m": self.max_penetration_depth_m,
            "thumb_penetration_depth_m": self.thumb_penetration_depth_m,
            "max_nonthumb_penetration_depth_m": self.max_nonthumb_penetration_depth_m,
        }


class VirtualContactEvaluator:
    schema_version = 6

    def __init__(self, robot_model, *, config: VirtualGeometryConfig | None = None) -> None:
        self.robot_model = robot_model
        self.config = VirtualGeometryConfig() if config is None else config

    def contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "geometry_source": "contact_prior_candidates_and_finger_elastomer_surfaces",
            "finger_links": list(self.robot_model.spec.contact_links),
            **asdict(self.config),
        }

    @torch.no_grad()
    def evaluate(
        self,
        target: RobotHandTarget,
        *,
        object_points: np.ndarray,
        contact_points: np.ndarray,
        contact_scores: np.ndarray,
        collision_geometry=None,
        object_pose_world: np.ndarray | None = None,
    ) -> VirtualGeometryResult:
        device = getattr(self.robot_model, "_device", torch.device("cpu"))
        points = torch.as_tensor(object_points, dtype=torch.float32, device=device)
        object_center = points.mean(dim=0)
        outward_normals = _estimate_outward_normals(points, self.config.normal_neighbors)
        inward_normals = -outward_normals
        trans = torch.as_tensor(
            target.root_translation, dtype=torch.float32, device=device
        ).reshape(1, 3)
        orient = torch.as_tensor(
            target.root_orientation, dtype=torch.float32, device=device
        ).reshape(1, 3)
        joints = torch.as_tensor(
            target.joints, dtype=torch.float32, device=device
        ).reshape(1, -1)

        finger_surfaces = []
        finger_surface_normals = []
        for link_name in self.robot_model.spec.contact_links:
            surface, normals = self.robot_model.collision_surface_samples(
                trans=trans,
                global_orient=orient,
                joints=joints,
                samples_per_geometry=self.config.collision_samples_per_geometry,
                link_names=(link_name,),
            )
            finger_surfaces.append(surface[0])
            finger_surface_normals.append(normals[0])

        finger_surfaces_t = torch.stack(finger_surfaces)
        finger_surface_normals_t = torch.stack(finger_surface_normals)
        if collision_geometry is None:
            finger_points = []
            finger_normals = []
            surface_points = []
            surface_normals = []
            finger_distances = []
            for surface, normals in zip(
                finger_surfaces_t, finger_surface_normals_t
            ):
                distances = torch.cdist(
                    surface.unsqueeze(0), points.unsqueeze(0)
                )[0]
                flat_index = distances.argmin()
                hand_index = flat_index // points.shape[0]
                object_index = flat_index % points.shape[0]
                closest_point = points[object_index]
                inward_normal = inward_normals[object_index]
                distance = distances[hand_index, object_index]
                finger_points.append(surface[hand_index])
                finger_normals.append(normals[hand_index])
                surface_points.append(closest_point)
                surface_normals.append(inward_normal)
                finger_distances.append(distance)
            finger_points_t = torch.stack(finger_points)
            finger_normals_t = torch.stack(finger_normals)
            surface_points_t = torch.stack(surface_points)
            surface_normals_t = torch.stack(surface_normals)
            finger_distances_t = torch.stack(finger_distances)
            finger_penetration = None
        else:
            if object_pose_world is None:
                raise ValueError(
                    "object_pose_world is required with collision_geometry"
                )
            finger_count, sample_count, _ = finger_surfaces_t.shape
            mesh_query = collision_geometry.query(
                finger_surfaces_t.reshape(-1, 3), object_pose_world
            )
            distances = mesh_query.distances_m.reshape(
                finger_count, sample_count
            )
            nearest = distances.argmin(dim=1)
            rows = torch.arange(finger_count, device=device)
            finger_points_t = finger_surfaces_t[rows, nearest]
            finger_normals_t = finger_surface_normals_t[rows, nearest]
            surface_points_t = mesh_query.closest_points_world.reshape(
                finger_count, sample_count, 3
            )[rows, nearest]
            surface_normals_t = mesh_query.inward_normals_world.reshape(
                finger_count, sample_count, 3
            )[rows, nearest]
            finger_distances_t = distances[rows, nearest]
            finger_penetration = mesh_query.penetration_depths_m.reshape(
                finger_count, sample_count
            ).max(dim=1).values
        confidence = torch.sigmoid(
            (self.config.contact_distance_m - finger_distances_t)
            / self.config.contact_temperature_m
        )
        # Require the thumb and at least three of the four opposing fingers.
        opposing_confidence = torch.topk(
            confidence[1:], k=min(3, confidence.numel() - 1)
        ).values
        feasibility = torch.sqrt(confidence[0] * opposing_confidence[-1])
        weights = confidence / confidence.sum()
        qfc_margin, wrench_balance = _force_closure_margin(
            contact_points=surface_points_t,
            normals=surface_normals_t,
            center=object_center,
            contact_weights=weights,
            mu=self.config.friction_mu,
            cone_edges=self.config.cone_edges,
        )
        qfc_quality = qfc_margin / (qfc_margin + self.config.qfc_scale)
        force_closure_quality = feasibility * qfc_quality
        wrench_imbalance = feasibility * (
            1.0 - torch.exp(-wrench_balance / self.config.wrench_balance_scale)
        )
        antipodal_score = _thumb_closure_score(
            surface_points_t, surface_normals_t, confidence
        )
        object_scale = torch.linalg.vector_norm(
            points.amax(dim=0) - points.amin(dim=0)
        )
        contact_coverage = feasibility * _contact_coverage(
            surface_points_t,
            confidence,
            object_scale,
        )

        hand_points = self.robot_model.collision_surface_points(
            trans=trans,
            global_orient=orient,
            joints=joints,
            samples_per_geometry=self.config.collision_samples_per_geometry,
        )[0]
        if collision_geometry is None:
            nearest = torch.cdist(
                hand_points.unsqueeze(0), points.unsqueeze(0)
            )[0].argmin(dim=1)
            signed = torch.sum(
                (hand_points - points[nearest]) * outward_normals[nearest], dim=1
            )
            finger_signed = torch.sum(
                (finger_points_t - surface_points_t) * (-surface_normals_t), dim=1
            )
            hand_penetration = torch.relu(-signed)
            finger_penetration = torch.relu(-finger_signed)
        else:
            hand_mesh_query = collision_geometry.query(
                hand_points, object_pose_world
            )
            hand_penetration = hand_mesh_query.penetration_depths_m

        contact_points_np = np.asarray(contact_points, dtype=np.float32)
        contact_normals = _estimate_outward_normals(
            torch.as_tensor(contact_points_np, dtype=torch.float32, device=device),
            self.config.normal_neighbors,
        ).cpu().numpy()
        candidate_indices = _select_candidates(
            contact_points_np,
            np.asarray(contact_scores, dtype=np.float32),
            self.config.candidate_count,
            self.config.candidate_separation_m,
        )
        rotation = Rotation.from_rotvec(
            np.asarray(target.root_orientation, dtype=np.float32)
        ).as_matrix()
        center_np = object_center.cpu().numpy()
        return VirtualGeometryResult(
            finger_positions=((finger_points_t.cpu().numpy() - center_np) @ rotation).astype(np.float32),
            finger_normals=(finger_normals_t.cpu().numpy() @ rotation).astype(np.float32),
            finger_distances=finger_distances_t.cpu().numpy().astype(np.float32),
            candidate_points=((contact_points_np[candidate_indices] - center_np) @ rotation).astype(np.float32),
            candidate_normals=(contact_normals[candidate_indices] @ rotation).astype(np.float32),
            candidate_scores=np.asarray(contact_scores, dtype=np.float32)[candidate_indices],
            contact_feasibility=float(feasibility.cpu()),
            antipodal_score=float(antipodal_score.cpu()),
            force_closure_quality=float(force_closure_quality.cpu()),
            contact_coverage=float(contact_coverage.cpu()),
            wrench_imbalance=float(wrench_imbalance.cpu()),
            qfc_margin=float(qfc_margin.cpu()),
            max_penetration_depth_m=float(hand_penetration.max().cpu()),
            thumb_penetration_depth_m=float(finger_penetration[0].cpu()),
            max_nonthumb_penetration_depth_m=float(finger_penetration[1:].max().cpu()),
        )


def _contact_coverage(
    points: torch.Tensor,
    confidence: torch.Tensor,
    object_scale: torch.Tensor,
) -> torch.Tensor:
    distances = torch.pdist(points)
    pair_weights = torch.stack(
        [
            confidence[first] * confidence[second]
            for first in range(points.shape[0])
            for second in range(first + 1, points.shape[0])
        ]
    )
    return torch.sum(distances * pair_weights) / (
        object_scale * torch.sum(pair_weights)
    )


def _antipodal_score(
    points: torch.Tensor,
    normals: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    scores = []
    for first in range(points.shape[0]):
        for second in range(first + 1, points.shape[0]):
            direction = torch.nn.functional.normalize(
                points[second] - points[first], dim=0
            )
            first_alignment = torch.relu(torch.dot(normals[first], direction))
            second_alignment = torch.relu(torch.dot(normals[second], -direction))
            scores.append(
                confidence[first]
                * confidence[second]
                * torch.minimum(first_alignment, second_alignment)
            )
    return torch.stack(scores).max()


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


def _select_candidates(
    points: np.ndarray,
    scores: np.ndarray,
    count: int,
    separation_m: float,
) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    selected = []
    for index in order:
        if not selected or np.linalg.norm(points[selected] - points[index], axis=1).min() >= separation_m:
            selected.append(int(index))
            if len(selected) == count:
                break
    if len(selected) < count:
        selected.extend(index for index in order if index not in selected)
    return np.asarray(selected[:count], dtype=np.int64)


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
