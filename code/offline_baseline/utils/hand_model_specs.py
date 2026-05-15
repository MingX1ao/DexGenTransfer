from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HandModelSpec:
    urdf_name: str
    palm_link_name: str
    cavity_point_in_palm: tuple[float, float, float]
    contact_link_names: tuple[str, ...]
    contact_point_fractions: dict[str, float]
    joint_seeds: dict[str, dict[str, float]]


SHADOW_HAND_SPEC = HandModelSpec(
    urdf_name="shadow_hand_right.urdf",
    palm_link_name="palm",
    cavity_point_in_palm=(0.01, -0.03, 0.10),
    contact_link_names=(
        "ffmiddle",
        "ffdistal",
        "mfmiddle",
        "mfdistal",
        "rfmiddle",
        "rfdistal",
        "lfmiddle",
        "lfdistal",
        "thdistal",
    ),
    contact_point_fractions={
        "thdistal": 0.35,
    },
    joint_seeds={
        "relaxed-open": {
            "WRJ2": 0.0,
            "WRJ1": 0.0,
            "FFJ4": 0.0,
            "FFJ3": 0.20,
            "FFJ2": 0.20,
            "FFJ1": 0.20,
            "MFJ4": 0.0,
            "MFJ3": 0.20,
            "MFJ2": 0.20,
            "MFJ1": 0.20,
            "RFJ4": 0.0,
            "RFJ3": 0.20,
            "RFJ2": 0.20,
            "RFJ1": 0.20,
            "LFJ5": 0.10,
            "LFJ4": 0.0,
            "LFJ3": 0.20,
            "LFJ2": 0.20,
            "LFJ1": 0.20,
            "THJ5": -0.10,
            "THJ4": 0.20,
            "THJ3": 0.0,
            "THJ2": -0.15,
            "THJ1": 0.20,
        },
        "half-closed": {
            "WRJ2": 0.0,
            "WRJ1": 0.0,
            "FFJ4": 0.05,
            "FFJ3": 0.65,
            "FFJ2": 0.75,
            "FFJ1": 0.70,
            "MFJ4": 0.0,
            "MFJ3": 0.70,
            "MFJ2": 0.80,
            "MFJ1": 0.75,
            "RFJ4": 0.0,
            "RFJ3": 0.65,
            "RFJ2": 0.75,
            "RFJ1": 0.70,
            "LFJ5": 0.18,
            "LFJ4": 0.0,
            "LFJ3": 0.60,
            "LFJ2": 0.70,
            "LFJ1": 0.65,
            "THJ5": -0.20,
            "THJ4": 0.75,
            "THJ3": 0.15,
            "THJ2": -0.25,
            "THJ1": 0.55,
        },
        "pinch-like": {
            "WRJ2": 0.0,
            "WRJ1": 0.0,
            "FFJ4": 0.10,
            "FFJ3": 0.95,
            "FFJ2": 1.05,
            "FFJ1": 0.85,
            "MFJ4": 0.0,
            "MFJ3": 0.85,
            "MFJ2": 0.95,
            "MFJ1": 0.80,
            "RFJ4": 0.0,
            "RFJ3": 0.45,
            "RFJ2": 0.55,
            "RFJ1": 0.45,
            "LFJ5": 0.20,
            "LFJ4": 0.0,
            "LFJ3": 0.35,
            "LFJ2": 0.45,
            "LFJ1": 0.35,
            "THJ5": -0.45,
            "THJ4": 1.00,
            "THJ3": 0.25,
            "THJ2": -0.40,
            "THJ1": 0.80,
        },
    },
)


HAND_MODEL_SPECS = {
    SHADOW_HAND_SPEC.urdf_name: SHADOW_HAND_SPEC,
}


def get_hand_model_spec(urdf_name: str) -> HandModelSpec:
    if urdf_name not in HAND_MODEL_SPECS:
        raise RuntimeError(
            "No hand-model specification is registered for URDF: "
            f"{urdf_name}. Add a hand-specific spec before using this model."
        )
    return HAND_MODEL_SPECS[urdf_name]
