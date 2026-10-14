from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec


_MANO_FINGER_JOINTS = {
    "thumb": (12, 13, 14),
    "index": (0, 1, 2),
    "middle": (3, 4, 5),
    "pinky": (6, 7, 8),
}

# Fixed right-Allegro/MANO palm-frame calibration from the neutral-pose
# landmark direction fit. The landmark optimizer then handles dimensions and
# finger-specific joint differences around this common root orientation.
ALLEGRO_HAND_RIGHT_MANO_ORIENT_CORRECTION = Rotation.from_rotvec(
    # The original calibration was recorded in the opposite (Allegro-to-MANO)
    # direction.  Retargeting needs MANO-to-Allegro, i.e. the inverse offset.
    np.asarray((1.87042202, -0.96641324, -1.04613101), dtype=np.float64)
)


def create_allegro_hand_right_spec(*, urdf_path: Path | None = None) -> RobotHandSpec:
    if urdf_path is None:
        from mani_skill import PACKAGE_ASSET_DIR

        urdf_path = Path(PACKAGE_ASSET_DIR) / "robots" / "allegro" / "allegro_hand_right_glb.urdf"
    links = {
        "palm": "palm",
        "thumb_middle": "link_14.0",
        "thumb_distal": "link_15.0",
        "thumb_tip": "link_15.0_tip",
        "index_middle": "link_2.0",
        "index_distal": "link_3.0",
        "index_tip": "link_3.0_tip",
        "middle_middle": "link_6.0",
        "middle_distal": "link_7.0",
        "middle_tip": "link_7.0_tip",
        "pinky_middle": "link_10.0",
        "pinky_distal": "link_11.0",
        "pinky_tip": "link_11.0_tip",
    }
    return RobotHandSpec(
        name="right_allegro_hand",
        urdf_path=Path(urdf_path),
        landmark_links=links,
        finger_contact_links={
            "thumb": tuple(f"link_{index}.0" for index in (13, 14, 15)) + ("link_15.0_tip",),
            "index": tuple(f"link_{index}.0" for index in (1, 2, 3)) + ("link_3.0_tip",),
            "middle": tuple(f"link_{index}.0" for index in (5, 6, 7)) + ("link_7.0_tip",),
            "pinky": tuple(f"link_{index}.0" for index in (9, 10, 11)) + ("link_11.0_tip",),
        },
        active_fingers=("thumb", "index", "middle", "pinky"),
        mano_to_joint_seed=allegro_hand_right_joints_from_mano,
        mano_to_global_orient_seed=allegro_hand_right_global_orient_from_mano,
        mano_landmark_name_map={
            "pinky_middle": "ring_middle",
            "pinky_distal": "ring_distal",
            "pinky_tip": "ring_tip",
        },
    )


def create_allegro_hand_left_spec(*, urdf_path: Path) -> RobotHandSpec:
    """Build a geometry-only spec for policies trained on the official left hand."""
    return replace(
        create_allegro_hand_right_spec(urdf_path=urdf_path),
        name="left_allegro_hand",
        mano_to_joint_seed=None,
        mano_to_global_orient_seed=None,
    )


def allegro_hand_right_joints_from_mano(
    mano_hand_pose: np.ndarray, joint_names: list[str]
) -> np.ndarray:
    pose = np.asarray(mano_hand_pose, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != 45:
        raise ValueError(f"mano_hand_pose must have shape (B, 45), got {pose.shape}")
    mano = pose.reshape(pose.shape[0], 15, 3)
    seed = np.zeros((pose.shape[0], len(joint_names)), dtype=np.float32)
    indices = {name: index for index, name in enumerate(joint_names)}
    # Allegro blocks are index, middle, physical ring (semantic pinky), thumb.
    # Allegro's third non-thumb chain is anatomically the MANO ring finger;
    # the runtime keeps the historical ``pinky`` semantic label for it.
    blocks = (("index", 0), ("middle", 4), ("pinky", 9), ("thumb", 12))
    for finger, start in blocks:
        bends = np.linalg.norm(mano[:, _MANO_FINGER_JOINTS[finger], :], axis=2)
        for offset, values in enumerate((np.zeros(pose.shape[0], dtype=np.float32), *bends.T)):
            index = indices.get(f"joint_{start + offset}.0")
            if index is not None:
                seed[:, index] = values
    return seed


def allegro_hand_right_global_orient_from_mano(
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
            (Rotation.from_rotvec(value) * ALLEGRO_HAND_RIGHT_MANO_ORIENT_CORRECTION).as_rotvec()
            for value in orient
        ],
        axis=0,
    ).astype(np.float32)
    return corrected[0] if squeeze else corrected
