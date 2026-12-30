# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
from pathlib import Path

import numpy as np
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import PDEEPoseControllerConfig, PDJointPosControllerConfig, deepcopy_dict
from mani_skill.agents.registration import register_agent

from gripper2dex.task.robots.franka_joint_impedance_controller import (
    FrankaJointImpedanceControllerConfig,
)
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

from gripper2dex.task.robots.hand_controller_gains import (
    SHARPA_HAND_ARMATURE,
    SHARPA_HAND_DAMPING,
    SHARPA_HAND_FORCE_LIMIT,
    SHARPA_HAND_FRICTIONLOSS,
    SHARPA_HAND_KP,
    apply_joint_physics,
    gains_to_list,
)


_URDF_DIR = Path(__file__).resolve().parents[1] / "assets" / "urdf"


@register_agent()
class PandaSharpaHandRight(BaseAgent):
    uid = "panda_sharpa_hand_right"
    urdf_path = str(_URDF_DIR / "panda_sharpa_hand_right.urdf")

    arm_joint_names = [
        "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
        "panda_joint5", "panda_joint6", "panda_joint7",
    ]
    hand_joint_names = [
        "right_thumb_CMC_FE", "right_thumb_CMC_AA",
        "right_thumb_MCP_FE", "right_thumb_MCP_AA",
        "right_thumb_IP",
        "right_index_MCP_FE", "right_index_MCP_AA",
        "right_index_PIP", "right_index_DIP",
        "right_middle_MCP_FE", "right_middle_MCP_AA",
        "right_middle_PIP", "right_middle_DIP",
        "right_ring_MCP_FE", "right_ring_MCP_AA",
        "right_ring_PIP", "right_ring_DIP",
        "right_pinky_CMC", "right_pinky_MCP_FE",
        "right_pinky_MCP_AA", "right_pinky_PIP", "right_pinky_DIP",
    ]

    ee_link_name = "right_hand_C_MC"

    tip_link_name = [
        "right_thumb_fingertip",
        "right_index_fingertip",
        "right_middle_fingertip",
        "right_ring_fingertip",
        "right_pinky_fingertip",
    ]

    # Links that ACTUALLY carry the fingertip collision geometry. The `*_fingertip`
    # frames in `tip_link_name` are collision-LESS reference sites (used for
    # retargeting/IK), so applying the grippy material there did nothing -- the real
    # contact surfaces (the rubber pads `*_elastomer` + the distal phalanges `*_DP`)
    # were left at the URDF default ~0.3 friction, which made the hand slippery and
    # unable to hold small objects. Target the pads/DP so the 2.0/1.0 fingertip
    # material actually bites (this fixes the "object slips out of the grasp" issue
    # across all sharpa tasks).
    grip_link_names = [
        "right_thumb_elastomer", "right_index_elastomer", "right_middle_elastomer",
        "right_ring_elastomer", "right_pinky_elastomer",
        "right_thumb_DP", "right_index_DP", "right_middle_DP",
        "right_ring_DP", "right_pinky_DP",
    ]

    urdf_config = dict(
        _materials=dict(
            fingertip=dict(static_friction=1.2, dynamic_friction=1.2, restitution=0.0)
        ),
        link={
            # patch_radius / min_patch_radius are the PhysX TORSIONAL friction lever
            # arm -- how hard it is to spin an object about the contact normal. The
            # old 0.1 (10 cm) invented an enormous anti-twist moment that welded
            # objects between the fingers. These are real soft-pad contact patch
            # sizes instead: 5 mm pressed, 2 mm on light touch.
            #
            # Friction 1.2/1.2 is the pad baseline shared by all three hands. Every
            # hand's fingertips are silicone-class, so the real pair friction is
            # essentially the same (silicone on a smooth surface, CoF ~1.0), and a
            # shared engine value makes the object friction table hand-independent
            # (mu_obj = 2*mu_real - 1.2; the combine rule was measured as average).
            # Static = dynamic until an inclined-plane measurement separates them.
            # Same value is duplicated in the compliant-pad path below and in
            # bottle_cap_unscrew's elastomer override; dual variants follow.
            name: dict(material="fingertip", patch_radius=0.005, min_patch_radius=0.002)
            for name in grip_link_names
        },
    )

    # Self-collision ON: the fingers can't interpenetrate the object/each other, so
    # recorded grasps are physically valid / real-robot-transferable. The ONLY spurious
    # rest-pose overlap (palm `right_hand_C_MC` <-> thumb metacarpal `right_thumb_MC`,
    # a convex-hull artifact) is filtered out per-pair in _after_init.
    disable_self_collisions = False

    arm_stiffness = 1e3
    arm_damping = 1e2
    arm_force_limit = 100

    @property
    def hand_stiffness(self):
        return gains_to_list(self.hand_joint_names, SHARPA_HAND_KP)

    @property
    def hand_damping(self):
        return gains_to_list(self.hand_joint_names, SHARPA_HAND_DAMPING)

    @property
    def hand_force_limit(self):
        return gains_to_list(self.hand_joint_names, SHARPA_HAND_FORCE_LIMIT)

    keyframes = dict(
        rest=Keyframe(
            qpos=np.concatenate([
                np.array([0.0, 0.0, 0.0, -np.pi * 2 / 3, 0.0, np.pi, np.pi / 4]),
                np.zeros(len(hand_joint_names)),
            ]),
            pose=sapien.Pose(),
        )
    )

    @property
    def _controller_configs(self):
        arm_pd_joint_pos = FrankaJointImpedanceControllerConfig(
            self.arm_joint_names, lower=None, upper=None,
        )
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1, pos_upper=0.1,
            rot_lower=-0.1, rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        hand_pd_joint_pos = PDJointPosControllerConfig(
            self.hand_joint_names,
            lower=None, upper=None,
            stiffness=self.hand_stiffness,
            damping=self.hand_damping,
            force_limit=self.hand_force_limit,
            normalize_action=False,
        )
        return deepcopy_dict(dict(
            pd_joint_pos=dict(
                arm=arm_pd_joint_pos,
                hand=hand_pd_joint_pos,
            ),
            pd_ee_delta_pose=dict(
                arm=arm_pd_ee_delta_pose,
                hand=hand_pd_joint_pos,
            ),
        ))

    # Wrist camera pose in the palm frame.
    wrist_camera_pose = sapien.Pose(
        p=[0.02, -0.06, 0.05],
        q=[0.6424, 0.2955, -0.2955, 0.6424],
    )

    # The palm and thumb collision hulls overlap in the rest pose.
    SELF_COLLISION_IGNORE_PAIRS = [("right_hand_C_MC", "right_thumb_MC")]
    _SELF_COLLISION_IGNORE_BASE_BIT = 28  # group-2 bits 28+ for our per-pair ignore masks

    def _after_init(self):
        links = self.robot.get_links()
        self.palm_link = sapien_utils.get_obj_by_name(links, self.ee_link_name)
        self.tip_links = [
            sapien_utils.get_obj_by_name(links, name) for name in self.tip_link_name
        ]
        self.tcp = self.palm_link

        for _i, (_a, _b) in enumerate(self.SELF_COLLISION_IGNORE_PAIRS):
            _bit = self._SELF_COLLISION_IGNORE_BASE_BIT + _i
            for _n in (_a, _b):
                _lk = sapien_utils.get_obj_by_name(links, _n)
                if _lk is not None:
                    _lk.set_collision_group_bit(group=2, bit_idx=_bit, bit=1)

        apply_joint_physics(self.robot, self.hand_joint_names,
                            frictionloss=SHARPA_HAND_FRICTIONLOSS,
                            armature=SHARPA_HAND_ARMATURE)

    @property
    def _sensor_configs(self):
        return [
            CameraConfig(
                "wrist_camera",
                self.wrist_camera_pose,
                320,
                240,
                np.deg2rad(58),
                0.01,
                100,
                mount=self.palm_link,
            )
        ]

    def is_static(self, threshold: float = 0.2):
        qvel = self.robot.get_qvel()[..., : len(self.arm_joint_names)]
        return torch.max(torch.abs(qvel), 1)[0] <= threshold

    @property
    def tcp_pos(self):
        return self.palm_link.pose.p


@register_agent()
class PandaSharpaHandRightAngled(PandaSharpaHandRight):
    """Sharpa right hand on a 90-degree flange mount."""

    uid = "panda_sharpa_hand_right_angled"
    urdf_path = str(_URDF_DIR / "panda_sharpa_hand_right_angled.urdf")

    # Avoid bit 29, reserved for disabling self-collisions.
    _SELF_COLLISION_IGNORE_BASE_BIT = 24
