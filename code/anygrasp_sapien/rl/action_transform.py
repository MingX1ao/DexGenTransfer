from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RobotHandTarget:
    root_translation: np.ndarray
    root_orientation: np.ndarray
    joints: np.ndarray
    joint_names: tuple[str, ...]


@dataclass(frozen=True)
class RobotResidualLimits:
    """Physical unit scales for unbounded residual action coordinates."""

    palm_translation_m: float = 0.03
    palm_rotation_rad: float = float(np.deg2rad(15.0))
    joint_range_fraction: float = 0.1


class RobotResidualTransform:
    schema_version = 2

    def __init__(
        self,
        *,
        joint_names: list[str] | tuple[str, ...],
        joint_limits: np.ndarray,
        limits: RobotResidualLimits | None = None,
        palm_offset_from_hand_root_m: float = 0.029,
    ) -> None:
        self.joint_names = tuple(joint_names)
        self.joint_limits = np.asarray(joint_limits, dtype=np.float32).reshape(-1, 2)
        if self.joint_limits.shape[0] != len(self.joint_names):
            raise ValueError("joint limits must match joint names")
        self.limits = RobotResidualLimits() if limits is None else limits
        self.palm_offset_from_hand_root_m = float(palm_offset_from_hand_root_m)

    @property
    def action_size(self) -> int:
        return 6 + len(self.joint_names)

    def contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "action_distribution": "unbounded_diagonal_gaussian",
            "palm_translation_scale_m": float(self.limits.palm_translation_m),
            "palm_rotation_scale_rad": float(self.limits.palm_rotation_rad),
            "joint_range_scale_fraction": float(self.limits.joint_range_fraction),
            "palm_offset_from_hand_root_m": self.palm_offset_from_hand_root_m,
            "joint_names": list(self.joint_names),
            "joint_limits": self.joint_limits.tolist(),
        }

    def apply(self, baseline: RobotHandTarget, action: np.ndarray) -> RobotHandTarget:
        if tuple(baseline.joint_names) != self.joint_names:
            raise ValueError("baseline joint ordering does not match the action contract")
        action = np.asarray(action, dtype=np.float32).reshape(self.action_size)

        world_t_root = _pose_matrix(
            baseline.root_translation,
            baseline.root_orientation,
        )
        root_t_palm = np.eye(4, dtype=np.float32)
        root_t_palm[2, 3] = np.float32(self.palm_offset_from_hand_root_m)
        world_t_palm = world_t_root @ root_t_palm

        translation_delta = action[:3] * np.float32(self.limits.palm_translation_m)
        rotation_delta = action[3:6] * np.float32(self.limits.palm_rotation_rad)
        world_t_corrected_palm = world_t_palm.copy()
        world_t_corrected_palm[:3, 3] += translation_delta
        world_t_corrected_palm[:3, :3] = (
            Rotation.from_rotvec(rotation_delta).as_matrix()
            @ world_t_palm[:3, :3]
        )
        world_t_corrected_root = world_t_corrected_palm @ _invert_rigid(root_t_palm)

        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        joint_scale = (upper - lower) * np.float32(self.limits.joint_range_fraction)
        corrected_joints = np.clip(
            np.asarray(baseline.joints, dtype=np.float32).reshape(-1)
            + action[6:] * joint_scale,
            lower,
            upper,
        )
        return RobotHandTarget(
            root_translation=world_t_corrected_root[:3, 3].astype(np.float32),
            root_orientation=Rotation.from_matrix(
                world_t_corrected_root[:3, :3]
            ).as_rotvec().astype(np.float32),
            joints=corrected_joints.astype(np.float32),
            joint_names=self.joint_names,
        )

    def normalize_joints(self, joints: np.ndarray) -> np.ndarray:
        joints = np.asarray(joints, dtype=np.float32).reshape(-1)
        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        return (2.0 * (joints - lower) / (upper - lower) - 1.0).astype(np.float32)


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
