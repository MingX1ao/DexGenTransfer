from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
ACTION_NAMES = (
    "wrist_translation_x",
    "wrist_translation_y",
    "wrist_translation_z",
    "wrist_rotation_x",
    "wrist_rotation_y",
    "wrist_rotation_z",
) + tuple(f"{name}_flexion" for name in FINGER_NAMES) + tuple(
    f"{name}_lateral" for name in FINGER_NAMES
)
LATERAL_SPREAD_SIGNS = np.asarray((1.0, 1.0, 1.0, -1.0, -1.0), dtype=np.float32)


@dataclass(frozen=True)
class RobotHandTarget:
    root_translation: np.ndarray
    root_orientation: np.ndarray
    joints: np.ndarray
    joint_names: tuple[str, ...]


@dataclass(frozen=True)
class RobotResidualLimits:
    wrist_translation_m: float = 0.02
    wrist_rotation_rad: float = float(np.deg2rad(10.0))
    flexion_range_fraction: float = 0.25
    lateral_range_fraction: float = 0.35
    palm_offset_from_hand_root_m: float = 0.029


class RobotResidualTransform:
    """Wrist-local pose correction and per-finger joint synergies."""

    schema_version = 5

    def __init__(
        self,
        *,
        joint_names: list[str] | tuple[str, ...],
        joint_limits: np.ndarray,
        limits: RobotResidualLimits | None = None,
    ) -> None:
        self.joint_names = tuple(joint_names)
        self.joint_limits = np.asarray(joint_limits, dtype=np.float32).reshape(-1, 2)
        self.limits = RobotResidualLimits() if limits is None else limits
        self.flexion_joint_indices = tuple(
            np.asarray(
                [
                    index
                    for index, joint_name in enumerate(self.joint_names)
                    if f"_{finger}_" in joint_name
                    and (
                        "FE" in joint_name
                        or joint_name.endswith(("_PIP", "_DIP", "_IP"))
                    )
                ],
                dtype=np.int64,
            )
            for finger in FINGER_NAMES
        )
        self.lateral_joint_indices = tuple(
            np.asarray(
                [
                    index
                    for index, joint_name in enumerate(self.joint_names)
                    if f"_{finger}_" in joint_name and "AA" in joint_name
                ],
                dtype=np.int64,
            )
            for finger in FINGER_NAMES
        )

    @property
    def action_size(self) -> int:
        return len(ACTION_NAMES)

    def contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "action_distribution": "tanh_squashed_diagonal_gaussian",
            "action_range": [-1.0, 1.0],
            "representation": "wrist_pose_and_per_finger_synergies",
            "action_names": list(ACTION_NAMES),
            "wrist_translation_scale_m": float(self.limits.wrist_translation_m),
            "wrist_rotation_scale_rad": float(self.limits.wrist_rotation_rad),
            "flexion_range_scale_fraction": float(
                self.limits.flexion_range_fraction
            ),
            "lateral_range_scale_fraction": float(
                self.limits.lateral_range_fraction
            ),
            "lateral_spread_signs": LATERAL_SPREAD_SIGNS.tolist(),
            "palm_offset_from_hand_root_m": float(
                self.limits.palm_offset_from_hand_root_m
            ),
            "joint_names": list(self.joint_names),
            "joint_limits": self.joint_limits.tolist(),
        }

    def apply(self, baseline: RobotHandTarget, action: np.ndarray) -> RobotHandTarget:
        action = np.asarray(action, dtype=np.float32).reshape(self.action_size)
        world_t_root = _pose_matrix(
            baseline.root_translation,
            baseline.root_orientation,
        )
        root_t_palm = np.eye(4, dtype=np.float32)
        root_t_palm[2, 3] = np.float32(self.limits.palm_offset_from_hand_root_m)
        world_t_palm = world_t_root @ root_t_palm
        palm_t_corrected = np.eye(4, dtype=np.float32)
        palm_t_corrected[:3, 3] = (
            action[:3] * np.float32(self.limits.wrist_translation_m)
        )
        palm_t_corrected[:3, :3] = Rotation.from_rotvec(
            action[3:6] * np.float32(self.limits.wrist_rotation_rad)
        ).as_matrix()
        world_t_corrected_root = (
            world_t_palm @ palm_t_corrected @ _invert_rigid(root_t_palm)
        )

        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        joints = np.asarray(baseline.joints, dtype=np.float32).copy()
        joint_range = upper - lower
        for finger_action, indices in zip(action[6:11], self.flexion_joint_indices):
            joints[indices] += (
                finger_action
                * np.float32(self.limits.flexion_range_fraction)
                * joint_range[indices]
            )
        for finger_action, spread_sign, indices in zip(
            action[11:], LATERAL_SPREAD_SIGNS, self.lateral_joint_indices
        ):
            joints[indices] += (
                finger_action
                * spread_sign
                * np.float32(self.limits.lateral_range_fraction)
                * joint_range[indices]
            )
        return RobotHandTarget(
            root_translation=world_t_corrected_root[:3, 3].astype(np.float32),
            root_orientation=Rotation.from_matrix(
                world_t_corrected_root[:3, :3]
            ).as_rotvec().astype(np.float32),
            joints=np.clip(joints, lower, upper).astype(np.float32),
            joint_names=self.joint_names,
        )

    def finger_closure(self, joints: np.ndarray) -> np.ndarray:
        joints = np.asarray(joints, dtype=np.float32)
        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        normalized = (joints - lower) / (upper - lower)
        return np.asarray(
            [normalized[indices].mean() for indices in self.flexion_joint_indices],
            dtype=np.float32,
        )

    def finger_lateral(self, joints: np.ndarray) -> np.ndarray:
        joints = np.asarray(joints, dtype=np.float32)
        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        normalized = 2.0 * (joints - lower) / (upper - lower) - 1.0
        return np.asarray(
            [
                sign * normalized[indices].mean()
                for sign, indices in zip(
                    LATERAL_SPREAD_SIGNS, self.lateral_joint_indices
                )
            ],
            dtype=np.float32,
        )


def _pose_matrix(translation: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = Rotation.from_rotvec(
        np.asarray(orientation, dtype=np.float32).reshape(3)
    ).as_matrix()
    transform[:3, 3] = np.asarray(translation, dtype=np.float32).reshape(3)
    return transform


def _invert_rigid(transform: np.ndarray) -> np.ndarray:
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse
