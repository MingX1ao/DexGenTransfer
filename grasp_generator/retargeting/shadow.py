from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec


_MANO_FINGER_JOINTS = {
    "thumb": (12, 13, 14),
    "index": (0, 1, 2),
    "middle": (3, 4, 5),
    "ring": (9, 10, 11),
    "pinky": (6, 7, 8),
}

# Calibrated once from the canonical MANO and Shadow landmark frames using the
# five finger-middle landmarks. This maps MANO's anatomical root frame into the
# standalone Shadow URDF root frame before the shared landmark fitter runs.
SHADOW_HAND_RIGHT_MANO_ORIENT_CORRECTION = Rotation.from_rotvec(
    np.asarray((1.47247681, -1.13568692, -1.05433145), dtype=np.float64)
)


def create_shadow_hand_right_spec(
    *,
    hand_root: Path = Path("data/HandsAndObejects/hands/shadow_hand"),
    urdf_name: str = "shadow_hand_right.urdf",
) -> RobotHandSpec:
    """Build the initial right Shadow Hand spec for calibration."""
    return RobotHandSpec(
        name="right_shadow_hand",
        urdf_path=Path(hand_root) / urdf_name,
        landmark_links=_shadow_landmark_links(),
        finger_contact_links={
            "thumb": ("thproximal", "thmiddle", "thdistal"),
            "index": ("ffproximal", "ffmiddle", "ffdistal"),
            "middle": ("mfproximal", "mfmiddle", "mfdistal"),
            "ring": ("rfproximal", "rfmiddle", "rfdistal"),
            "pinky": ("lfproximal", "lfmiddle", "lfdistal"),
        },
        mano_to_joint_seed=shadow_hand_right_joints_from_mano,
        mano_to_global_orient_seed=shadow_hand_right_global_orient_from_mano,
    )


def _shadow_landmark_links() -> dict[str, str]:
    mapping = {
        "palm": "palm",
        "thumb_middle": "thmiddle",
        "thumb_distal": "thdistal",
        "thumb_tip": "thtip",
        "index_middle": "ffmiddle",
        "index_distal": "ffdistal",
        "index_tip": "fftip",
        "middle_middle": "mfmiddle",
        "middle_distal": "mfdistal",
        "middle_tip": "mftip",
        "ring_middle": "rfmiddle",
        "ring_distal": "rfdistal",
        "ring_tip": "rftip",
        "pinky_middle": "lfmiddle",
        "pinky_distal": "lfdistal",
        "pinky_tip": "lftip",
    }
    return {name: mapping[name] for name in MANO_LANDMARK_NAMES}


def shadow_hand_right_joints_from_mano(
    mano_hand_pose: np.ndarray,
    joint_names: list[str],
) -> np.ndarray:
    """Seed Shadow flexion joints from MANO bend magnitudes.

    Wrist, abduction, little-finger metacarpal, and thumb opposition joints
    remain neutral so landmark fitting can resolve their Shadow-specific axes.
    """
    hand_pose = np.asarray(mano_hand_pose, dtype=np.float32)
    if hand_pose.ndim != 2 or hand_pose.shape[1] != 45:
        raise ValueError(
            f"mano_hand_pose must have shape (B, 45), got {hand_pose.shape}"
        )
    mano = hand_pose.reshape(hand_pose.shape[0], 15, 3)
    seed = np.zeros((hand_pose.shape[0], len(joint_names)), dtype=np.float32)
    name_to_index = {name: index for index, name in enumerate(joint_names)}

    prefixes = {"index": "FF", "middle": "MF", "ring": "RF", "pinky": "LF"}
    for finger, prefix in prefixes.items():
        bends = np.linalg.norm(mano[:, _MANO_FINGER_JOINTS[finger], :], axis=2)
        for shadow_joint, value in zip((f"{prefix}J3", f"{prefix}J2", f"{prefix}J1"), bends.T):
            index = name_to_index.get(shadow_joint)
            if index is not None:
                seed[:, index] = value

    thumb_bends = np.linalg.norm(
        mano[:, _MANO_FINGER_JOINTS["thumb"], :], axis=2
    )
    for shadow_joint, value in zip(("THJ4", "THJ2", "THJ1"), thumb_bends.T):
        index = name_to_index.get(shadow_joint)
        if index is not None:
            seed[:, index] = value
    return seed


def shadow_hand_right_global_orient_from_mano(
    mano_global_orient: np.ndarray,
) -> np.ndarray:
    """Apply the calibrated local-frame offset from MANO to right Shadow."""
    orient = np.asarray(mano_global_orient, dtype=np.float32)
    squeeze = orient.ndim == 1
    if squeeze:
        orient = orient.reshape(1, 3)
    if orient.ndim != 2 or orient.shape[1] != 3:
        raise ValueError(
            "mano_global_orient must have shape (3,) or (B, 3), got "
            f"{orient.shape}"
        )
    corrected = np.stack(
        [
            (
                Rotation.from_rotvec(value)
                * SHADOW_HAND_RIGHT_MANO_ORIENT_CORRECTION
            ).as_rotvec()
            for value in orient
        ],
        axis=0,
    ).astype(np.float32)
    return corrected[0] if squeeze else corrected
