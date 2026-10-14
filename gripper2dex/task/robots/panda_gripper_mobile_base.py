"""Upright Panda + stock Franka gripper on the compact single-arm base."""

from pathlib import Path

from mani_skill.agents.registration import register_agent

from gripper2dex.task.robots.panda_impedance import PandaImpedanceDefault


@register_agent()
class PandaGripperMobileBase(PandaImpedanceDefault):
    """Single stock-gripper Panda with a compact, full-height mobile base.

    This preserves the standard ``panda`` joint names, controller modes,
    gripper mimic action, TCP, and grasp helpers. Only the URDF root assembly
    changes. The mobile-base casters remain fixed and add no action dimensions.
    """

    uid = "panda_gripper_mobile_base"
    _urdf_path = (
        Path(__file__).parent.parent
        / "assets"
        / "urdf"
        / "panda_gripper_mobile_base.urdf"
    )
    urdf_path = str(_urdf_path.resolve())

    # Mirrors the geometry documented in task/assets/README.md; task authors
    # can reference these to position the robot without measuring the URDF.
    mobile_base_horizontal_scale = 0.75
    mobile_base_height = 0.91964257
