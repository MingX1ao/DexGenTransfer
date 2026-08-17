from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch


FREE_SHARPA_ROBOT_UID = "anygrasp_sharpa_hand_free"

_FREE_MOUNT_URDF = """
<mount>
  <link name="free_hand_mount_root" />
  <link name="free_hand_mount_tx"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_tx" type="prismatic"><parent link="free_hand_mount_root"/><child link="free_hand_mount_tx"/><axis xyz="1 0 0"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_ty"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_ty" type="prismatic"><parent link="free_hand_mount_tx"/><child link="free_hand_mount_ty"/><axis xyz="0 1 0"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_tz"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_tz" type="prismatic"><parent link="free_hand_mount_ty"/><child link="free_hand_mount_tz"/><axis xyz="0 0 1"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_rx"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_rx" type="revolute"><parent link="free_hand_mount_tz"/><child link="free_hand_mount_rx"/><axis xyz="1 0 0"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <link name="free_hand_mount_ry"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_ry" type="revolute"><parent link="free_hand_mount_rx"/><child link="free_hand_mount_ry"/><axis xyz="0 1 0"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <link name="free_hand_mount_rz"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_rz" type="revolute"><parent link="free_hand_mount_ry"/><child link="free_hand_mount_rz"/><axis xyz="0 0 1"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <joint name="free_hand_mount_to_wrist" type="fixed"><parent link="free_hand_mount_rz"/><child link="right_hand_wrist"/></joint>
</mount>
"""


def _physical_free_hand_urdf(source: Path) -> str:
    """Generate a hand-only URDF whose root motion is solver-visible."""
    tree = ET.parse(source)
    robot = tree.getroot()
    wrist_index = next(
        index
        for index, element in enumerate(robot)
        if element.tag == "link" and element.get("name") == "right_hand_wrist"
    )
    mount = ET.fromstring(_FREE_MOUNT_URDF)
    for offset, element in enumerate(list(mount)):
        robot.insert(wrist_index + offset, element)

    output = source.with_name("panda_sharpa_hand_right_handonly_physical_root.urdf")
    payload = b"<?xml version='1.0' encoding='utf-8'?>\n" + ET.tostring(
        robot, encoding="utf-8"
    )
    if not output.exists() or output.read_bytes() != payload:
        output.write_bytes(payload)
    return str(output.resolve())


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
        free_root_joint_names = [
            "free_root_tx",
            "free_root_ty",
            "free_root_tz",
            "free_root_rx",
            "free_root_ry",
            "free_root_rz",
        ]
        hand_root_link_name = "right_hand_wrist"
        urdf_path = _physical_free_hand_urdf(
            Path(PandaSharpaHandRight.urdf_path).with_name(
                "panda_sharpa_hand_right_handonly.urdf"
            )
        )
        fix_root_link = True
        keyframes = {
            "rest": Keyframe(
                pose=sapien.Pose(),
                qpos=np.zeros(
                    len(free_root_joint_names)
                    + len(PandaSharpaHandRight.hand_joint_names)
                ),
            )
        }

        @property
        def _controller_configs(self):
            root_stiffness = [1.0e4] * 3 + [5.0e3] * 3
            root_damping = [200.0] * 3 + [100.0] * 3
            root_force_limit = [1000.0] * 3 + [500.0] * 3
            root_and_hand = PDJointPosControllerConfig(
                self.free_root_joint_names + self.hand_joint_names,
                lower=None,
                upper=None,
                stiffness=root_stiffness + self.hand_stiffness,
                damping=root_damping + self.hand_damping,
                force_limit=root_force_limit + self.hand_force_limit,
                normalize_action=False,
            )
            return {"pd_joint_pos": root_and_hand}

        def _after_init(self):
            super()._after_init()
            self.hand_root_link = next(
                link
                for link in self.robot.get_links()
                if link.name == self.hand_root_link_name
            )

        def is_static(self, threshold: float = 0.2):
            return torch.max(torch.abs(self.robot.get_qvel()), dim=1).values <= threshold

        @property
        def _sensor_configs(self):
            # RL perception uses the environment's fixed base and side cameras.
            return []

    return FREE_SHARPA_ROBOT_UID
