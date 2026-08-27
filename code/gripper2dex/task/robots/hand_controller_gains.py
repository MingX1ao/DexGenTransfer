"""Per-joint PD gain tables for Shadow and Sharpa hands.

See ``docs/hand_controller_parameters.md`` for the upstream sources and the
derivation of each number. Keep this file in sync with that doc.
"""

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


# -----------------------------------------------------------------------------
# Shadow Hand
# -----------------------------------------------------------------------------
# Source: IsaacGymEnvs / IsaacLab Shadow Hand cfg (which inherit OpenAI's MJCF):
#   kp = 1.0 for finger joints, kp = 5.0 for the two wrist joints,
#   damping = 0.1 uniform.
# force_limit comes from the per-joint ``<limit effort=...>`` in our URDF
# ``task/assets/urdf/panda_shadow_hand_right.urdf``.

_SHADOW_FINGER_JOINTS = (
    [f"FFJ{i}" for i in range(1, 5)]
    + [f"MFJ{i}" for i in range(1, 5)]
    + [f"RFJ{i}" for i in range(1, 5)]
    + [f"LFJ{i}" for i in range(1, 6)]
    + [f"THJ{i}" for i in range(1, 6)]
)

SHADOW_HAND_KP = {"WRJ1": 5.0, "WRJ2": 5.0, **{j: 1.0 for j in _SHADOW_FINGER_JOINTS}}
SHADOW_HAND_DAMPING = {j: 0.1 for j in ["WRJ1", "WRJ2", *_SHADOW_FINGER_JOINTS]}
# From the same OpenAI MJCF's global joint default (robot0:asset_class):
# armature=0.001, frictionloss=0.001 for every joint. Real transmission
# properties, applied via apply_joint_physics in the agents' _after_init.
SHADOW_HAND_ARMATURE = {j: 0.001 for j in ["WRJ1", "WRJ2", *_SHADOW_FINGER_JOINTS]}
SHADOW_HAND_FRICTIONLOSS = {j: 0.001 for j in ["WRJ1", "WRJ2", *_SHADOW_FINGER_JOINTS]}
# Aligned to the OpenAI MJCF actuator ``forcerange`` (2026-07-24; user
# decision). The previous values came from our URDF ``<limit effort>`` (FFJ*
# 2.0, WRJ1 30) and sat 2-3x above the OpenAI reference and 4-8x above the
# torque maxima Shadow measured on the C5 hand (2006 spec, Table 2: FFJ2 0.46,
# FFJ3 0.27, WRJ1 flex 26.65 / ext 4.22 N*m) — an inflated grip-force ceiling,
# the exact thing we refuse elsewhere (sim2real). The OpenAI values are the
# de-facto sim2real reference (Dactyl real-robot transfer) and take the
# conservative symmetric bound where the real joint is asymmetric.
# NAMING SHIFT: the OpenAI model 0-indexes every joint (FFJ0..3, THJ0..4,
# WRJ0..1); mapping to Shadow's official 1-indexed names was pinned via joint
# RANGES (e.g. robot0:WRJ0 range -0.698..0.489 == Shadow WRJ1 flex -40..28deg).
SHADOW_HAND_FORCE_LIMIT = {
    "WRJ1": 2.175, "WRJ2": 4.785,
    "FFJ1": 0.7245, "FFJ2": 0.7245, "FFJ3": 0.9, "FFJ4": 0.9,
    "MFJ1": 0.7245, "MFJ2": 0.7245, "MFJ3": 0.9, "MFJ4": 0.9,
    "RFJ1": 0.7245, "RFJ2": 0.7245, "RFJ3": 0.9, "RFJ4": 0.9,
    "LFJ1": 0.7245, "LFJ2": 0.7245, "LFJ3": 0.9, "LFJ4": 0.9, "LFJ5": 0.9,
    "THJ1": 0.81, "THJ2": 0.99, "THJ3": 0.99, "THJ4": 1.45, "THJ5": 2.3722,
}


# -----------------------------------------------------------------------------
# Sharpa Wave
# -----------------------------------------------------------------------------
# Sources:
#   kp / armature: sharpa-robotics/sharpa-urdf-usd-xml right_sharpa_wave.xml
#   damping: MJCF default ``dampratio=0.9``  →  kd = 2 * 0.9 * sqrt(kp * armature)
#   force_limit: per-joint ``<limit effort=...>`` in our
#     ``task/assets/urdf/panda_sharpa_hand_right.urdf``
# Keys are the *unprefixed* joint names (matches the dual wrapper's
# ``single_hand_joint_names`` and works for the right-hand wrapper via the
# ``_strip_side`` helper in ``gains_to_list``).

SHARPA_HAND_KP = {
    "thumb_CMC_FE": 6.95, "thumb_CMC_AA": 13.2,
    "thumb_MCP_FE": 4.76, "thumb_MCP_AA": 6.62, "thumb_IP": 0.9,
    "index_MCP_FE": 4.76, "index_MCP_AA": 6.62, "index_PIP": 0.9, "index_DIP": 0.9,
    "middle_MCP_FE": 4.76, "middle_MCP_AA": 6.62, "middle_PIP": 0.9, "middle_DIP": 0.9,
    "ring_MCP_FE": 4.76, "ring_MCP_AA": 6.62, "ring_PIP": 0.9, "ring_DIP": 0.9,
    "pinky_CMC": 1.38,
    "pinky_MCP_FE": 4.76, "pinky_MCP_AA": 6.62, "pinky_PIP": 0.9, "pinky_DIP": 0.9,
}

_SHARPA_ARMATURE = {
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
    j: 2 * SHARPA_DAMPRATIO * math.sqrt(SHARPA_HAND_KP[j] * _SHARPA_ARMATURE[j])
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


# ----------------------------------------------------------------------------



# Public alias: the sharpa reflected-rotor-inertia table (same dict used to
# derive SHARPA_HAND_DAMPING above). Ported to the sim joints 2026-07-24.
SHARPA_HAND_ARMATURE = _SHARPA_ARMATURE


# -----------------------------------------------------------------------------
# RobotEra XHand1  (2026-08-03, Shadow replacement)
# -----------------------------------------------------------------------------
# 12 fully-decoupled active joints (thumb 3, index 3, mid/ring/pinky 2). Keys
# are the *unprefixed* joint names (post ``_strip_side``): the composite URDF
# names them ``right_hand_<...>``, so ``_strip_side`` yields ``hand_<...>``.
#
# PROVENANCE (see memory xhand1-replaces-shadow + docs/hand_controller_parameters):
#   force_limit : VENDOR-GRADE. Official RobotEra URDF v1.3 ``<limit effort>``,
#     two actuator classes only — strong 1.1 N*m, weak 0.4 N*m. Cross-confirmed
#     by 3 independent ports (tsingqingyun MJCF, RoboVerse Isaac cfg, Genesis)
#     and the product manual (12 N/finger grip). This is the grip-force ceiling
#     and it is NOT invented — anchor on it.
#   kp        : third-party MuJoCo reproduction tsingqingyun/xhand1 (position
#     actuator kp): strong 10, weak 4. Reasonable, NOT vendor-identified —
#     expect a sim tuning pass (same status the sharpa kp had pre-recal).
#   armature / frictionloss : tsingqingyun MJCF conversion defaults
#     (2e-4 / 2e-3). Physically defensible for a QDD *back-drivable* hand (low
#     reflected inertia, low transmission friction) but not hardware-measured.
#   damping   : derived like sharpa — kd = 2*zeta*sqrt(kp*armature) with
#     zeta = 1.0 (the MJCF uses actuator dampratio=1). The MJCF's extra static
#     joint damping (0.02) is small and folded into this critical-damping value.
#
# NOTE: the official URDF's own ``<dynamics damping="1" friction="1">`` are
# generic SolidWorks-export placeholders — deliberately IGNORED here in favour
# of the above.

_XHAND_STRONG = [  # proximal / MCP-flexion + thumb base: effort 1.1, kp 10
    "hand_thumb_bend_joint", "hand_thumb_rota_joint1",
    "hand_index_joint1", "hand_mid_joint1", "hand_ring_joint1", "hand_pinky_joint1",
]
_XHAND_WEAK = [  # distal / PIP-flexion + index abduction + thumb IP: effort 0.4, kp 4
    "hand_thumb_rota_joint2", "hand_index_bend_joint",
    "hand_index_joint2", "hand_mid_joint2", "hand_ring_joint2", "hand_pinky_joint2",
]
_XHAND_JOINTS = _XHAND_STRONG + _XHAND_WEAK

XHAND_HAND_KP = {**{j: 10.0 for j in _XHAND_STRONG}, **{j: 4.0 for j in _XHAND_WEAK}}
XHAND_HAND_FORCE_LIMIT = {**{j: 1.1 for j in _XHAND_STRONG}, **{j: 0.4 for j in _XHAND_WEAK}}
XHAND_HAND_ARMATURE = {j: 2e-4 for j in _XHAND_JOINTS}
XHAND_HAND_FRICTIONLOSS = {j: 2e-3 for j in _XHAND_JOINTS}

XHAND_DAMPRATIO = 1.0  # MJCF position-actuator dampratio
XHAND_HAND_DAMPING = {
    j: 2 * XHAND_DAMPRATIO * math.sqrt(XHAND_HAND_KP[j] * XHAND_HAND_ARMATURE[j])
    for j in XHAND_HAND_KP
}


def apply_joint_physics(robot, hand_joint_names, frictionloss=None, armature=None):
    """Apply vendor-MJCF joint transmission physics to a BUILT articulation:
    Coulomb dry friction (``joint.set_friction``) and reflected rotor inertia
    (``PhysxArticulationJoint.set_armature``). These are frozen REAL physical
    properties (sim2real) — never runtime knobs. Call from the agent's
    ``_after_init`` (re-runs on every reconfigure, so rebuilds keep them).

    Without armature the sim finger carries only the link inertia (often 20-30x
    smaller than the reflected rotor inertia), which both misstates the dynamics
    and breaks the damping-ratio math: the MJCF-derived kd assumes armature, so
    a no-armature joint runs ~4-5x overdamped."""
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
