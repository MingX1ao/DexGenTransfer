from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anygrasp_sapien.rl.action_transform import FINGER_NAMES


CONDITION_FEATURE_SIZE = 384
PRIOR_LATENT_SIZE = 128
CONTACT_CANDIDATE_COUNT = 32
FORCE_STATE_SIZE = 6


@dataclass(frozen=True)
class GraspRlObservation:
    condition_feature: np.ndarray
    prior_mu: np.ndarray
    candidate_points: np.ndarray
    candidate_normals: np.ndarray
    candidate_scores: np.ndarray
    finger_positions: np.ndarray
    finger_normals: np.ndarray
    finger_closure: np.ndarray
    finger_lateral: np.ndarray
    force_state: np.ndarray


class ObservationPacker:
    schema_version = 6
    position_scale_m = 0.1

    @property
    def observation_size(self) -> int:
        return sum(self.field_sizes.values())

    @property
    def field_sizes(self) -> dict[str, int]:
        return {
            "condition_feature": CONDITION_FEATURE_SIZE,
            "prior_mu": PRIOR_LATENT_SIZE,
            "candidate_points": CONTACT_CANDIDATE_COUNT * 3,
            "candidate_normals": CONTACT_CANDIDATE_COUNT * 3,
            "candidate_scores": CONTACT_CANDIDATE_COUNT,
            "finger_positions": len(FINGER_NAMES) * 3,
            "finger_normals": len(FINGER_NAMES) * 3,
            "finger_closure": len(FINGER_NAMES),
            "finger_lateral": len(FINGER_NAMES),
            "force_state": FORCE_STATE_SIZE,
        }

    def contract(self, observation: GraspRlObservation | None = None) -> dict[str, object]:
        del observation
        return {
            "schema_version": self.schema_version,
            "representation": "backbone_latent_contact_geometry_and_finger_state",
            "finger_names": list(FINGER_NAMES),
            "candidate_count": CONTACT_CANDIDATE_COUNT,
            "position_scale_m": self.position_scale_m,
            "fields": [
                {"name": name, "size": size} for name, size in self.field_sizes.items()
            ],
        }

    def pack(self, observation: GraspRlObservation) -> np.ndarray:
        scale = np.float32(self.position_scale_m)
        fields = (
            observation.condition_feature,
            observation.prior_mu,
            np.asarray(observation.candidate_points) / scale,
            observation.candidate_normals,
            observation.candidate_scores,
            np.asarray(observation.finger_positions) / scale,
            observation.finger_normals,
            observation.finger_closure,
            observation.finger_lateral,
            observation.force_state,
        )
        return np.concatenate(
            [np.asarray(field, dtype=np.float32).reshape(-1) for field in fields]
        )
