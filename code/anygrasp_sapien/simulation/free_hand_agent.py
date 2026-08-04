from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


FREE_SHARPA_ROBOT_UID = "anygrasp_sharpa_hand_free"


def register_free_sharpa_agent() -> str:
    """Register the RoboDex Sharpa hand-only URDF as a ManiSkill agent."""
    import sapien

    from mani_skill.agents.controllers import PDJointPosControllerConfig
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent
    from mani_skill.agents.base_agent import Keyframe
    from task.robots.panda_sharpa_hand_right import PandaSharpaHandRight

    if FREE_SHARPA_ROBOT_UID in REGISTERED_AGENTS:
        return FREE_SHARPA_ROBOT_UID

    @register_agent()
    class AnyGraspSharpaHandFree(PandaSharpaHandRight):
        uid = FREE_SHARPA_ROBOT_UID
        urdf_path = str(
            Path(PandaSharpaHandRight.urdf_path).with_name(
                "panda_sharpa_hand_right_handonly.urdf"
            )
        )
        fix_root_link = True
        keyframes = {
            "rest": Keyframe(
                pose=sapien.Pose(),
                qpos=np.zeros(len(PandaSharpaHandRight.hand_joint_names)),
            )
        }

        @property
        def _controller_configs(self):
            hand = PDJointPosControllerConfig(
                self.hand_joint_names,
                lower=None,
                upper=None,
                stiffness=self.hand_stiffness,
                damping=self.hand_damping,
                force_limit=self.hand_force_limit,
                normalize_action=False,
            )
            return {"pd_joint_pos": hand}

        def is_static(self, threshold: float = 0.2):
            return torch.max(torch.abs(self.robot.get_qvel()), dim=1).values <= threshold

        @property
        def _sensor_configs(self):
            # RL perception uses the environment's fixed base and side cameras.
            return []

    return FREE_SHARPA_ROBOT_UID
