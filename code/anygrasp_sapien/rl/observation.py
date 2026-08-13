from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PRIOR_LATENT_SIZE = 128
OBJECT_POINT_COUNT = 64
OBJECT_POINT_DIM = 3


@dataclass(frozen=True)
class GraspRlObservation:
    object_points_palm: np.ndarray
    prior_mu: np.ndarray
    wrist_translation: np.ndarray
    wrist_orientation: np.ndarray
    robot_joints: np.ndarray
    phase: np.ndarray
    progress: np.ndarray


class ObservationPacker:
    schema_version = 10
    position_scale_m = 0.1

    def __init__(self, joint_names: tuple[str, ...] | list[str] = ()) -> None:
        self.joint_names = tuple(joint_names)

    @property
    def observation_size(self) -> int:
        return sum(self.field_sizes.values())

    @property
    def field_sizes(self) -> dict[str, int]:
        return {
            "object_points_palm": OBJECT_POINT_COUNT * OBJECT_POINT_DIM,
            "prior_mu": PRIOR_LATENT_SIZE,
            "wrist_translation": 3,
            "wrist_orientation": 3,
            "robot_joints": len(self.joint_names),
            "phase": 2,
            "progress": 1,
        }

    def contract(self, observation: GraspRlObservation | None = None) -> dict[str, object]:
        del observation
        return {
            "schema_version": self.schema_version,
            "representation": "palm_local_sa2_points_prior_latent_and_robot_hand_target",
            "object_point_shape": [OBJECT_POINT_COUNT, OBJECT_POINT_DIM],
            "object_point_frame": "generated_robot_palm",
            "object_point_scale_m": self.position_scale_m,
            "phase_names": ["refine", "close"],
            "joint_names": list(self.joint_names),
            "position_scale_m": self.position_scale_m,
            "fields": [
                {"name": name, "size": size} for name, size in self.field_sizes.items()
            ],
        }

    def pack(self, observation: GraspRlObservation) -> np.ndarray:
        object_points = np.asarray(observation.object_points_palm, dtype=np.float32)
        if object_points.shape != (OBJECT_POINT_COUNT, OBJECT_POINT_DIM):
            raise ValueError(
                "object_points_palm must have shape "
                f"({OBJECT_POINT_COUNT}, {OBJECT_POINT_DIM}), got {object_points.shape}"
            )
        fields = (
            object_points / np.float32(self.position_scale_m),
            observation.prior_mu,
            np.asarray(observation.wrist_translation) / np.float32(self.position_scale_m),
            observation.wrist_orientation,
            observation.robot_joints,
            observation.phase,
            observation.progress,
        )
        return np.concatenate(
            [np.asarray(field, dtype=np.float32).reshape(-1) for field in fields]
        )
