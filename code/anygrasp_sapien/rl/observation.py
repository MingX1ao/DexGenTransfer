from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anygrasp_sapien.rl.action_transform import RobotHandTarget, RobotResidualTransform


@dataclass(frozen=True)
class GraspRlObservation:
    """Contact-centric virtual hand state used before physical execution."""

    object_query_points: np.ndarray
    contact_error: np.ndarray
    robot_target: RobotHandTarget
    object_bbox_center: np.ndarray
    object_bbox_extent: np.ndarray


class ObservationPacker:
    schema_version = 2

    def __init__(
        self,
        action_transform: RobotResidualTransform,
        *,
        query_point_count: int,
        position_scale_m: float = 0.5,
    ) -> None:
        if query_point_count <= 0:
            raise ValueError("query_point_count must be positive")
        self.action_transform = action_transform
        self.query_point_count = int(query_point_count)
        self.position_scale_m = float(position_scale_m)

    @property
    def point_feature_size(self) -> int:
        return 4

    @property
    def state_size(self) -> int:
        return 9 + len(self.action_transform.joint_names)

    @property
    def observation_size(self) -> int:
        return self.query_point_count * self.point_feature_size + self.state_size

    @property
    def field_sizes(self) -> dict[str, int]:
        return {
            "object_centered_query_xyz_contact_error": (
                self.query_point_count * self.point_feature_size
            ),
            "robot_root_translation_relative_to_object": 3,
            "robot_root_orientation": 3,
            "robot_joints": len(self.action_transform.joint_names),
            "object_bbox_extent": 3,
        }

    def contract(self, observation: GraspRlObservation | None = None) -> dict[str, object]:
        del observation
        return {
            "schema_version": self.schema_version,
            "representation": "contact_error_pointset_plus_compact_hand_state",
            "query_point_count": self.query_point_count,
            "point_feature_size": self.point_feature_size,
            "state_size": self.state_size,
            "position_scale_m": self.position_scale_m,
            "fields": [
                {"name": name, "size": size} for name, size in self.field_sizes.items()
            ],
            "action_transform": self.action_transform.contract(),
        }

    def pack(self, observation: GraspRlObservation) -> np.ndarray:
        points = np.asarray(observation.object_query_points, dtype=np.float32)
        error = np.asarray(observation.contact_error, dtype=np.float32).reshape(-1)
        if points.shape != (self.query_point_count, 3):
            raise ValueError(
                "object_query_points must have shape "
                f"({self.query_point_count}, 3), got {points.shape}"
            )
        if error.shape != (self.query_point_count,):
            raise ValueError(
                f"contact_error must have shape ({self.query_point_count},), got {error.shape}"
            )
        if not np.isfinite(points).all() or not np.isfinite(error).all():
            raise ValueError("contact observation contains non-finite values")
        center = np.asarray(observation.object_bbox_center, dtype=np.float32).reshape(3)
        robot = observation.robot_target
        point_features = np.concatenate(
            ((points - center[None, :]) / self.position_scale_m, error[:, None]),
            axis=1,
        )
        fields = (
            point_features,
            (np.asarray(robot.root_translation, dtype=np.float32) - center)
            / self.position_scale_m,
            np.asarray(robot.root_orientation, dtype=np.float32) / np.float32(np.pi),
            self.action_transform.normalize_joints(robot.joints),
            np.asarray(observation.object_bbox_extent, dtype=np.float32)
            / self.position_scale_m,
        )
        packed = np.concatenate([field.reshape(-1) for field in fields]).astype(np.float32)
        if packed.size != self.observation_size:
            raise RuntimeError(
                f"packed observation has size {packed.size}, expected {self.observation_size}"
            )
        return packed
