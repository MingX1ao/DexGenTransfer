# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
"""Use Franka joint impedance for Panda absolute joint targets."""

from mani_skill.agents.registration import register_agent
from mani_skill.agents.robots.panda.panda import Panda

from gripper2dex.task.robots.franka_joint_impedance_controller import (
    FrankaJointImpedanceControllerConfig,
)

# Per-finger force and speed caps with IsaacLab Franka PD gains.
FRANKA_HAND_FORCE_LIMIT = 70.0
FRANKA_GRIPPER_STIFFNESS = 2000.0
FRANKA_GRIPPER_DAMPING = 100.0
FRANKA_GRIPPER_MAX_VELOCITY = 0.05  # m/s

_GRIPPER_URDF_CONFIG = dict(
    _materials=dict(gripper=dict(static_friction=1.2, dynamic_friction=1.2, restitution=0.0)),
    link=dict(
        panda_leftfinger=dict(material="gripper", patch_radius=0.01, min_patch_radius=0.005),
        panda_rightfinger=dict(material="gripper", patch_radius=0.01, min_patch_radius=0.005),
    ),
)


def _clamp_gripper_to_franka_hand(cfgs):
    """Apply the real-hand force ceiling and the IsaacLab PD gains to every
    control mode's gripper config."""
    for mode_cfg in cfgs.values():
        gripper = mode_cfg.get("gripper") if isinstance(mode_cfg, dict) else None
        if gripper is None:
            continue
        if hasattr(gripper, "force_limit"):
            gripper.force_limit = FRANKA_HAND_FORCE_LIMIT
        if hasattr(gripper, "stiffness"):
            gripper.stiffness = FRANKA_GRIPPER_STIFFNESS
        if hasattr(gripper, "damping"):
            gripper.damping = FRANKA_GRIPPER_DAMPING
    return cfgs


@register_agent(override=True)
class PandaImpedanceDefault(Panda):
    """Repo-default ``panda`` with an impedance pd_joint_pos arm."""

    uid = "panda"
    urdf_config = _GRIPPER_URDF_CONFIG

    @property
    def _controller_configs(self):
        cfgs = super()._controller_configs
        arm_cfg = cfgs["pd_joint_pos"]["arm"]
        cfgs["pd_joint_pos"]["arm"] = FrankaJointImpedanceControllerConfig(
            joint_names=arm_cfg.joint_names,
            lower=None,
            upper=None,
            gravity_compensation=True,
        )
        # BaseAgent.set_control_mode disables link gravity whenever
        # balance_passive_force (default True) is set.
        cfgs["pd_joint_pos"]["balance_passive_force"] = True
        return _clamp_gripper_to_franka_hand(cfgs)

    def _after_init(self):
        super()._after_init()
        for joint in self.robot.get_active_joints():
            if joint.name in ("panda_finger_joint1", "panda_finger_joint2"):
                for drive in joint._objs:
                    drive.set_max_velocity(FRANKA_GRIPPER_MAX_VELOCITY)
