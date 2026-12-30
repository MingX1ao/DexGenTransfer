# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
"""Per-joint gains for the optional Sharpa Wave hand."""

import math


def _strip_side(name: str) -> str:
    """Strip a ``left_`` / ``right_`` prefix; pass other names through."""
    for prefix in ("left_", "right_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def gains_to_list(joint_names, gain_dict):
    """Map a list of (possibly side-prefixed) joint names to gain values."""
    return [gain_dict[_strip_side(n)] for n in joint_names]


# Sources:
#   kp / armature: sharpa-robotics/sharpa-urdf-usd-xml right_sharpa_wave.xml
#   damping: MJCF default ``dampratio=0.9``  →  kd = 2 * 0.9 * sqrt(kp * armature)
#   force_limit: per-joint ``<limit effort=...>`` in our
#     ``task/assets/urdf/panda_sharpa_hand_right.urdf``
SHARPA_HAND_KP = {
    "thumb_CMC_FE": 6.95, "thumb_CMC_AA": 13.2,
    "thumb_MCP_FE": 4.76, "thumb_MCP_AA": 6.62, "thumb_IP": 0.9,
    "index_MCP_FE": 4.76, "index_MCP_AA": 6.62, "index_PIP": 0.9, "index_DIP": 0.9,
    "middle_MCP_FE": 4.76, "middle_MCP_AA": 6.62, "middle_PIP": 0.9, "middle_DIP": 0.9,
    "ring_MCP_FE": 4.76, "ring_MCP_AA": 6.62, "ring_PIP": 0.9, "ring_DIP": 0.9,
    "pinky_CMC": 1.38,
    "pinky_MCP_FE": 4.76, "pinky_MCP_AA": 6.62, "pinky_PIP": 0.9, "pinky_DIP": 0.9,
}

SHARPA_HAND_ARMATURE = {
    "thumb_CMC_FE": 0.0032, "thumb_CMC_AA": 0.0032,
    "thumb_MCP_FE": 0.00265, "thumb_MCP_AA": 0.00265, "thumb_IP": 0.0006,
    "index_MCP_FE": 0.00265, "index_MCP_AA": 0.00265,
    "index_PIP": 0.0006, "index_DIP": 0.00042,
    "middle_MCP_FE": 0.00265, "middle_MCP_AA": 0.00265,
    "middle_PIP": 0.0006, "middle_DIP": 0.00042,
    "ring_MCP_FE": 0.00265, "ring_MCP_AA": 0.00265,
    "ring_PIP": 0.0006, "ring_DIP": 0.00042,
    "pinky_CMC": 0.00012,
    "pinky_MCP_FE": 0.00265, "pinky_MCP_AA": 0.00265,
    "pinky_PIP": 0.0006, "pinky_DIP": 0.00042,
}

SHARPA_DAMPRATIO = 0.9
SHARPA_HAND_DAMPING = {
    j: 2 * SHARPA_DAMPRATIO * math.sqrt(SHARPA_HAND_KP[j] * SHARPA_HAND_ARMATURE[j])
    for j in SHARPA_HAND_KP
}

# Joint transmission dry friction (Coulomb, N*m) — the vendor MJCF's per-joint
# ``frictionloss`` (right_sharpa_wave.xml joint classes CMC/PCMC/MCP/PIP/DIP).
# This is REAL gearbox/tendon static friction, dropped in the original gain
# port: without it a SAPIEN finger has nothing resisting backdrive, so light
# contact pushes it open and the sim "needed" the 25x kp hack to grasp. It is a
# frozen physical property (sim2real), applied via joint.set_friction in each
# sharpa agent's _after_init — never a runtime knob. The MJCF also declares a
# tiny viscous joint damping (1e-6..4e-5), 3-4 orders below the actuator kd;
# deliberately not ported.
SHARPA_HAND_FRICTIONLOSS = {
    "thumb_CMC_FE": 0.132, "thumb_CMC_AA": 0.132,
    "thumb_MCP_FE": 0.07456, "thumb_MCP_AA": 0.07456, "thumb_IP": 0.01276,
    "index_MCP_FE": 0.07456, "index_MCP_AA": 0.07456,
    "index_PIP": 0.01276, "index_DIP": 0.00378738,
    "middle_MCP_FE": 0.07456, "middle_MCP_AA": 0.07456,
    "middle_PIP": 0.01276, "middle_DIP": 0.00378738,
    "ring_MCP_FE": 0.07456, "ring_MCP_AA": 0.07456,
    "ring_PIP": 0.01276, "ring_DIP": 0.00378738,
    "pinky_CMC": 0.012,
    "pinky_MCP_FE": 0.07456, "pinky_MCP_AA": 0.07456,
    "pinky_PIP": 0.01276, "pinky_DIP": 0.00378738,
}

SHARPA_HAND_FORCE_LIMIT = {
    "thumb_CMC_FE": 3.3, "thumb_CMC_AA": 3.3,
    "thumb_MCP_FE": 1.864, "thumb_MCP_AA": 1.864, "thumb_IP": 0.638,
    "index_MCP_FE": 1.864, "index_MCP_AA": 1.864,
    "index_PIP": 0.638, "index_DIP": 0.189369,
    "middle_MCP_FE": 1.864, "middle_MCP_AA": 1.864,
    "middle_PIP": 0.638, "middle_DIP": 0.189369,
    "ring_MCP_FE": 1.864, "ring_MCP_AA": 1.864,
    "ring_PIP": 0.638, "ring_DIP": 0.189369,
    "pinky_CMC": 0.5285,
    "pinky_MCP_FE": 1.864, "pinky_MCP_AA": 1.864,
    "pinky_PIP": 0.638, "pinky_DIP": 0.189369,
}



def apply_joint_physics(robot, hand_joint_names, frictionloss=None, armature=None):
    """Set finger joint friction and reflected rotor inertia after reconfiguration."""
    fl = (dict(zip(hand_joint_names, gains_to_list(hand_joint_names, frictionloss)))
          if frictionloss else {})
    ar = (dict(zip(hand_joint_names, gains_to_list(hand_joint_names, armature)))
          if armature else {})
    for j in robot.get_active_joints():
        f = fl.get(j.name)
        if f is not None and hasattr(j, "set_friction"):
            j.set_friction(float(f))
        a = ar.get(j.name)
        if a is not None:
            for pj in getattr(j, "_objs", []):
                if hasattr(pj, "set_armature"):
                    pj.set_armature([float(a)])
