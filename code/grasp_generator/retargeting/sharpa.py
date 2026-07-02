from __future__ import annotations

from pathlib import Path

from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec


SHARPA_WAVE_RIGHT_JOINT_SEED = {
    "right_thumb_CMC_FE": 0.35,
    "right_thumb_CMC_AA": 0.0,
    "right_thumb_MCP_FE": 0.35,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.35,
    "right_index_MCP_FE": 0.25,
    "right_index_MCP_AA": 0.0,
    "right_index_PIP": 0.35,
    "right_index_DIP": 0.25,
    "right_middle_MCP_FE": 0.25,
    "right_middle_MCP_AA": 0.0,
    "right_middle_PIP": 0.35,
    "right_middle_DIP": 0.25,
    "right_ring_MCP_FE": 0.25,
    "right_ring_MCP_AA": 0.0,
    "right_ring_PIP": 0.35,
    "right_ring_DIP": 0.25,
    "right_pinky_CMC": 0.08,
    "right_pinky_MCP_FE": 0.25,
    "right_pinky_MCP_AA": 0.0,
    "right_pinky_PIP": 0.35,
    "right_pinky_DIP": 0.25,
}


def create_sharpa_wave_right_spec(
    *,
    hand_root: Path = Path("data/HandsAndObejects/hands/right_sharpa_wave"),
    urdf_name: str = "right_sharpa_wave_with_wrist.urdf",
) -> RobotHandSpec:
    return RobotHandSpec(
        name="right_sharpa_wave",
        urdf_path=Path(hand_root) / urdf_name,
        landmark_links=_sharpa_wave_right_landmark_links(),
        joint_seed=SHARPA_WAVE_RIGHT_JOINT_SEED,
    )


def _sharpa_wave_right_landmark_links() -> dict[str, str]:
    mapping = {
        "palm": "right_hand_C_MC",
        "thumb_middle": "right_thumb_PP",
        "thumb_distal": "right_thumb_DP",
        "thumb_tip": "right_thumb_fingertip",
        "index_middle": "right_index_PP",
        "index_distal": "right_index_DP",
        "index_tip": "right_index_fingertip",
        "middle_middle": "right_middle_PP",
        "middle_distal": "right_middle_DP",
        "middle_tip": "right_middle_fingertip",
        "ring_middle": "right_ring_PP",
        "ring_distal": "right_ring_DP",
        "ring_tip": "right_ring_fingertip",
        "pinky_middle": "right_pinky_PP",
        "pinky_distal": "right_pinky_DP",
        "pinky_tip": "right_pinky_fingertip",
    }
    return {name: mapping[name] for name in MANO_LANDMARK_NAMES}
