from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_generator.retargeting.robot_hand_model import RobotHandSpec


_MANO_FINGER_JOINTS = {
    "thumb": (12, 13, 14),
    "index": (0, 1, 2),
    "middle": (3, 4, 5),
    "pinky": (6, 7, 8),
    "ring": (9, 10, 11),
}

LEAP_HAND_RIGHT_MANO_ORIENT_CORRECTION = Rotation.from_rotvec(
    # MANO-to-LEAP frame calibration.  This was obtained by fitting the
    # neutralized LEAP FK landmark directions against the MANO grasp frame and
    # then validating it on execute_generator_grasp_seed0_obj2: the weighted
    # landmark RMSE decreased from 14.1 mm to 10.0 mm at 75 fit steps.
    np.asarray((1.29771318, -2.08850816, -1.74415901), dtype=np.float64)
)


def create_leap_hand_right_spec(
    *,
    hand_root: Path = Path("data/HandsAndObejects/hands/leap_hand"),
    urdf_name: str = "leap_hand_right_glb.urdf",
) -> RobotHandSpec:
    return RobotHandSpec(
        name="right_leap_hand",
        urdf_path=Path(hand_root) / urdf_name,
        landmark_links={
            # ``palm_lower`` is anchored at the index MCP in this URDF.  The
            # actual wrist/mount frame is the fixed root link ``base``.
            "palm": "base",
            # LEAP's four non-thumb chains expose an extra MCP link before
            # ``pip``.  Relative to the fingertip landmark, the MANO middle
            # and distal landmarks therefore map one joint farther distally:
            # DIP, fingertip body, then the auxiliary tip frame.
            "thumb_middle": "thumb_dip",
            "thumb_distal": "thumb_fingertip",
            "thumb_tip": "thumb_tip_head",
            "index_middle": "dip",
            "index_distal": "fingertip",
            "index_tip": "index_tip_head",
            "middle_middle": "dip_2",
            "middle_distal": "fingertip_2",
            "middle_tip": "middle_tip_head",
            "pinky_middle": "dip_3",
            "pinky_distal": "fingertip_3",
            "pinky_tip": "ring_tip_head",
        },
        finger_contact_links={
            "thumb": ("thumb_pip", "thumb_dip", "thumb_fingertip"),
            "index": ("pip", "dip", "fingertip"),
            "middle": ("pip_2", "dip_2", "fingertip_2"),
            "pinky": ("pip_3", "dip_3", "fingertip_3"),
        },
        active_fingers=("thumb", "index", "middle", "pinky"),
        mano_to_joint_seed=leap_hand_right_joints_from_mano,
        mano_to_global_orient_seed=leap_hand_right_global_orient_from_mano,
        # LEAP's fourth chain is anatomically the ring finger.  Keep the
        # historical ``pinky`` runtime label for contact handling, while
        # sourcing its retarget landmarks from MANO's ring finger.
        mano_landmark_name_map={
            "pinky_middle": "ring_middle",
            "pinky_distal": "ring_distal",
            "pinky_tip": "ring_tip",
        },
    )


def leap_hand_right_joints_from_mano(
    mano_hand_pose: np.ndarray,
    joint_names: list[str],
) -> np.ndarray:
    pose = np.asarray(mano_hand_pose, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != 45:
        raise ValueError(f"mano_hand_pose must have shape (B, 45), got {pose.shape}")
    mano = pose.reshape(pose.shape[0], 15, 3)
    seed = np.zeros((pose.shape[0], len(joint_names)), dtype=np.float32)
    name_to_index = {name: index for index, name in enumerate(joint_names)}
    for finger, start in (("index", 0), ("middle", 4), ("ring", 8), ("thumb", 12)):
        bends = np.linalg.norm(mano[:, _MANO_FINGER_JOINTS[finger], :], axis=2)
        values = (np.zeros(pose.shape[0], dtype=np.float32), *bends.T)
        for offset, value in enumerate(values):
            index = name_to_index.get(str(start + offset))
            if index is not None:
                seed[:, index] = value
    return seed


def leap_hand_right_global_orient_from_mano(
    mano_global_orient: np.ndarray,
) -> np.ndarray:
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
            (Rotation.from_rotvec(value) * LEAP_HAND_RIGHT_MANO_ORIENT_CORRECTION).as_rotvec()
            for value in orient
        ],
        axis=0,
    ).astype(np.float32)
    return corrected[0] if squeeze else corrected
