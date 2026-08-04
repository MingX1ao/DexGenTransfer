from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anygrasp_sapien.rl.action_transform import RobotHandTarget, RobotResidualTransform


@dataclass(frozen=True)
class GraspRlObservation:
    condition_feature: np.ndarray
    prior_mu: np.ndarray
    prior_logvar: np.ndarray
    normalized_mano_grasp: np.ndarray
    robot_target: RobotHandTarget
    object_bbox_center: np.ndarray
    object_bbox_extent: np.ndarray
    selected_point_fraction: float


class ObservationPacker:
    schema_version = 1

    def __init__(
        self,
        action_transform: RobotResidualTransform,
        *,
        position_scale_m: float = 0.5,
    ) -> None:
        self.action_transform = action_transform
        self.position_scale_m = float(position_scale_m)

    @property
    def field_sizes(self) -> dict[str, int]:
        return {
            "condition_feature": 0,
            "prior_mu": 0,
            "prior_logvar": 0,
            "normalized_mano_grasp": 0,
            "robot_root_translation": 3,
            "robot_root_orientation": 3,
            "robot_joints": len(self.action_transform.joint_names),
            "object_bbox_center": 3,
            "object_bbox_extent": 3,
            "selected_point_fraction": 1,
        }

    def contract(self, observation: GraspRlObservation | None = None) -> dict[str, object]:
        sizes = self.field_sizes
        if observation is not None:
            sizes["condition_feature"] = int(np.asarray(observation.condition_feature).size)
            sizes["prior_mu"] = int(np.asarray(observation.prior_mu).size)
            sizes["prior_logvar"] = int(np.asarray(observation.prior_logvar).size)
            sizes["normalized_mano_grasp"] = int(
                np.asarray(observation.normalized_mano_grasp).size
            )
        return {
            "schema_version": self.schema_version,
            "position_scale_m": self.position_scale_m,
            "fields": [{"name": name, "size": size} for name, size in sizes.items()],
            "action_transform": self.action_transform.contract(),
        }

    def pack(self, observation: GraspRlObservation) -> np.ndarray:
        robot = observation.robot_target
        fields = (
            observation.condition_feature,
            observation.prior_mu,
            observation.prior_logvar,
            observation.normalized_mano_grasp,
            np.asarray(robot.root_translation) / self.position_scale_m,
            np.asarray(robot.root_orientation) / np.float32(np.pi),
            self.action_transform.normalize_joints(robot.joints),
            np.asarray(observation.object_bbox_center) / self.position_scale_m,
            np.asarray(observation.object_bbox_extent) / self.position_scale_m,
            np.asarray([observation.selected_point_fraction]),
        )
        return np.concatenate(
            [np.asarray(field, dtype=np.float32).reshape(-1) for field in fields]
        ).astype(np.float32)
