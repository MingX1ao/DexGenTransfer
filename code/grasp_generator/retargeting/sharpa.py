from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec

_SHARPA_WAVE_RIGHT_CORRECTION_AXIS = np.array([0.56, -0.67, -0.48])
_SHARPA_WAVE_RIGHT_CORRECTION_AXIS /= np.linalg.norm(
    _SHARPA_WAVE_RIGHT_CORRECTION_AXIS
)
SHARPA_WAVE_RIGHT_GRIPPER_ORIENT_CORRECTION = Rotation.from_rotvec(
    np.deg2rad(120.0) * _SHARPA_WAVE_RIGHT_CORRECTION_AXIS
)


def create_sharpa_wave_right_spec(
    *,
    hand_root: Path = Path("data/HandsAndObejects/hands/right_sharpa_wave"),
    urdf_name: str = "right_sharpa_wave_with_wrist.urdf",
) -> RobotHandSpec:
    return RobotHandSpec(
        name="right_sharpa_wave",
        urdf_path=Path(hand_root) / urdf_name,
        landmark_links=_sharpa_wave_right_landmark_links(),
        finger_contact_links={
            "thumb": ("right_thumb_elastomer",),
            "index": ("right_index_elastomer",),
            "middle": ("right_middle_elastomer",),
            "ring": ("right_ring_elastomer",),
            "pinky": ("right_pinky_elastomer",),
        },
        mano_to_joint_seed=sharpa_wave_right_joints_from_mano,
    )


def _sharpa_wave_right_landmark_links() -> dict[str, str]:
    mapping = {
        # MANO "palm" is joints[0] in the current landmark schema, i.e. wrist.
        "palm": "right_hand_wrist",
        "thumb_middle": "right_thumb_PP",
        "thumb_distal": "right_thumb_DP",
        "thumb_tip": "right_thumb_fingertip",
        "index_middle": "right_index_MP",
        "index_distal": "right_index_DP",
        "index_tip": "right_index_fingertip",
        "middle_middle": "right_middle_MP",
        "middle_distal": "right_middle_DP",
        "middle_tip": "right_middle_fingertip",
        "ring_middle": "right_ring_MP",
        "ring_distal": "right_ring_DP",
        "ring_tip": "right_ring_fingertip",
        "pinky_middle": "right_pinky_MP",
        "pinky_distal": "right_pinky_DP",
        "pinky_tip": "right_pinky_fingertip",
    }
    return {name: mapping[name] for name in MANO_LANDMARK_NAMES}


def sharpa_wave_right_joints_from_mano(
    mano_hand_pose: np.ndarray,
    joint_names: list[str],
) -> np.ndarray:
    """Initialize Sharpa joints from MANO local hand pose axis-angles."""
    hand_pose = np.asarray(mano_hand_pose, dtype=np.float32)
    if hand_pose.ndim != 2 or hand_pose.shape[1] != 45:
        raise ValueError(f"mano_hand_pose must have shape (B, 45), got {hand_pose.shape}")
    mano = hand_pose.reshape(hand_pose.shape[0], 15, 3)
    seed = np.zeros((hand_pose.shape[0], len(joint_names)), dtype=np.float32)
    mapping = _sharpa_mano_joint_seed_mapping()
    name_to_index = {name: index for index, name in enumerate(joint_names)}
    for joint_name, (mano_joint_index, scale, fallback_axis) in mapping.items():
        joint_index = name_to_index.get(joint_name)
        if joint_index is None:
            continue
        rotvec = mano[:, mano_joint_index, :]
        value = np.abs(rotvec[:, 2])
        fallback = np.linalg.norm(rotvec, axis=1)
        value = np.where(value > 1e-4, value, fallback_axis * fallback)
        seed[:, joint_index] = scale * value
    return seed.astype(np.float32)


def sharpa_wave_right_global_orient_from_gripper_mano(
    *,
    mano_global_orient_object: np.ndarray,
    gripper_t_object: np.ndarray,
) -> np.ndarray:
    """Initialize Sharpa orientation with its local-frame offset from MANO."""
    orient = np.asarray(mano_global_orient_object, dtype=np.float32)
    if orient.ndim != 1 or orient.shape[0] != 3:
        raise ValueError(
            "mano_global_orient_object must have shape (3,), got "
            f"{orient.shape}"
        )
    gripper_t_object = np.asarray(gripper_t_object, dtype=np.float32).reshape(4, 4)
    object_r_mano = Rotation.from_rotvec(orient)
    object_r_sharpa = object_r_mano * SHARPA_WAVE_RIGHT_GRIPPER_ORIENT_CORRECTION
    return object_r_sharpa.as_rotvec().astype(np.float32)


def _sharpa_mano_joint_seed_mapping() -> dict[str, tuple[int, float, float]]:
    # MANO local joint order after wrist/global orient:
    # index 1-3, middle 1-3, pinky 1-3, ring 1-3, thumb 1-3.
    return {
        "right_thumb_CMC_FE": (12, 0.5, 1.0),
        "right_thumb_MCP_FE": (13, 0.7, 1.0),
        "right_thumb_IP": (14, 0.7, 1.0),
        "right_index_MCP_FE": (0, 0.8, 1.0),
        "right_index_PIP": (1, 0.9, 1.0),
        "right_index_DIP": (2, 0.7, 1.0),
        "right_middle_MCP_FE": (3, 0.8, 1.0),
        "right_middle_PIP": (4, 0.9, 1.0),
        "right_middle_DIP": (5, 0.7, 1.0),
        "right_ring_MCP_FE": (9, 0.8, 1.0),
        "right_ring_PIP": (10, 0.9, 1.0),
        "right_ring_DIP": (11, 0.7, 1.0),
        "right_pinky_MCP_FE": (6, 0.8, 1.0),
        "right_pinky_PIP": (7, 0.9, 1.0),
        "right_pinky_DIP": (8, 0.7, 1.0),
    }
