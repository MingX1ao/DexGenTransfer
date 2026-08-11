from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PRIOR_LATENT_SIZE = 128


@dataclass(frozen=True)
class GraspRlObservation:
    prior_mu: np.ndarray
    wrist_translation: np.ndarray
    wrist_orientation: np.ndarray
    robot_joints: np.ndarray


class ObservationPacker:
    schema_version = 7
    position_scale_m = 0.1

    def __init__(self, joint_names: tuple[str, ...] | list[str] = ()) -> None:
        self.joint_names = tuple(joint_names)

    @property
    def observation_size(self) -> int:
        return sum(self.field_sizes.values())

    @property
    def field_sizes(self) -> dict[str, int]:
        return {
            "prior_mu": PRIOR_LATENT_SIZE,
            "wrist_translation": 3,
            "wrist_orientation": 3,
            "robot_joints": len(self.joint_names),
        }

    def contract(self, observation: GraspRlObservation | None = None) -> dict[str, object]:
        del observation
        return {
            "schema_version": self.schema_version,
            "representation": "prior_latent_and_robot_hand_target",
            "joint_names": list(self.joint_names),
            "position_scale_m": self.position_scale_m,
            "fields": [
                {"name": name, "size": size} for name, size in self.field_sizes.items()
            ],
        }

    def pack(self, observation: GraspRlObservation) -> np.ndarray:
        fields = (
            observation.prior_mu,
            np.asarray(observation.wrist_translation) / np.float32(self.position_scale_m),
            observation.wrist_orientation,
            observation.robot_joints,
        )
        return np.concatenate(
            [np.asarray(field, dtype=np.float32).reshape(-1) for field in fields]
        )
