from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from anygrasp_sapien.rl.action_transform import RobotHandTarget


@dataclass(frozen=True)
class VirtualGeometryConfig:
    contact_sigma_m: float = 0.01
    contact_max_distance_m: float = 0.03
    collision_samples_per_geometry: int = 64
    normal_neighbors: int = 16


@dataclass(frozen=True)
class VirtualGeometryResult:
    robot_contact: np.ndarray
    contact_error: np.ndarray
    max_penetration_depth_m: float
    mean_penetration_depth_m: float
    penetrating_sample_count: int
    min_signed_distance_m: float

    def diagnostics(self) -> dict[str, float | int]:
        return {
            "max_penetration_depth_m": self.max_penetration_depth_m,
            "mean_penetration_depth_m": self.mean_penetration_depth_m,
            "penetrating_sample_count": self.penetrating_sample_count,
            "min_signed_distance_m": self.min_signed_distance_m,
            "contact_error_abs_mean": float(np.abs(self.contact_error).mean()),
            "contact_error_rms": float(np.sqrt(np.mean(np.square(self.contact_error)))),
        }


class VirtualContactEvaluator:
    """Evaluate a robot candidate against a fixed object point cloud without simulation."""

    schema_version = 1

    def __init__(self, robot_model, *, config: VirtualGeometryConfig | None = None) -> None:
        self.robot_model = robot_model
        self.config = VirtualGeometryConfig() if config is None else config
        if self.config.contact_sigma_m <= 0 or self.config.contact_max_distance_m <= 0:
            raise ValueError("contact distances must be positive")

    def contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "geometry_source": "robot_urdf_collision_mesh_and_segmented_object_points",
            "contact_score": "exp(-distance_m^2/sigma_m^2), zero beyond max distance",
            "penetration": "oriented_point_cloud_signed_distance",
            **asdict(self.config),
        }

    @torch.no_grad()
    def evaluate(
        self,
        target: RobotHandTarget,
        *,
        object_points: np.ndarray,
        desired_contact: np.ndarray,
    ) -> VirtualGeometryResult:
        points_np = np.asarray(object_points, dtype=np.float32)
        desired = np.asarray(desired_contact, dtype=np.float32).reshape(-1)
        if points_np.ndim != 2 or points_np.shape[1] != 3 or points_np.shape[0] < 4:
            raise ValueError("object_points must have shape (N, 3) with N >= 4")
        if desired.shape != (points_np.shape[0],):
            raise ValueError("desired_contact must align with object_points")
        device = getattr(self.robot_model, "_device", torch.device("cpu"))
        points = torch.as_tensor(points_np, dtype=torch.float32, device=device)
        trans = torch.as_tensor(target.root_translation, dtype=torch.float32, device=device).reshape(1, 3)
        orient = torch.as_tensor(target.root_orientation, dtype=torch.float32, device=device).reshape(1, 3)
        joints = torch.as_tensor(target.joints, dtype=torch.float32, device=device).reshape(1, -1)
        hand_points = self.robot_model.collision_surface_points(
            trans=trans,
            global_orient=orient,
            joints=joints,
            samples_per_geometry=self.config.collision_samples_per_geometry,
        )[0]
        distances = torch.cdist(points.unsqueeze(0), hand_points.unsqueeze(0))[0].amin(dim=1)
        robot_contact = torch.exp(-torch.square(distances / self.config.contact_sigma_m))
        robot_contact = torch.where(
            distances <= self.config.contact_max_distance_m,
            robot_contact,
            torch.zeros_like(robot_contact),
        )
        normals = _estimate_outward_normals(points, self.config.normal_neighbors)
        hand_to_object = torch.cdist(hand_points.unsqueeze(0), points.unsqueeze(0))[0]
        nearest = hand_to_object.argmin(dim=1)
        signed = torch.sum((hand_points - points[nearest]) * normals[nearest], dim=1)
        depth = torch.relu(-signed)
        robot_np = robot_contact.cpu().numpy().astype(np.float32)
        return VirtualGeometryResult(
            robot_contact=robot_np,
            contact_error=(desired - robot_np).astype(np.float32),
            max_penetration_depth_m=float(depth.max().cpu()),
            mean_penetration_depth_m=float(depth.mean().cpu()),
            penetrating_sample_count=int(torch.count_nonzero(depth > 0).cpu()),
            min_signed_distance_m=float(signed.min().cpu()),
        )

def _estimate_outward_normals(points: torch.Tensor, neighbors: int) -> torch.Tensor:
    if neighbors < 3:
        raise ValueError("normal_neighbors must be at least 3")
    count = min(int(neighbors), int(points.shape[0]) - 1)
    distances = torch.cdist(points.unsqueeze(0), points.unsqueeze(0))[0]
    indices = torch.topk(distances, k=count + 1, largest=False).indices[:, 1:]
    neighborhoods = points[indices]
    centered = neighborhoods - neighborhoods.mean(dim=1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered / float(count)
    normals = torch.linalg.eigh(covariance).eigenvectors[:, :, 0]
    reference = points - points.mean(dim=0, keepdim=True)
    normals = torch.nn.functional.normalize(normals, dim=1)
    return torch.where(torch.sum(normals * reference, dim=1, keepdim=True) < 0, -normals, normals)
