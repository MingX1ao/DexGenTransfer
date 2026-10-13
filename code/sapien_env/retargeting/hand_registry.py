from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from grasp_generator.retargeting.robot_hand_model import RobotHandSpec
from grasp_generator.retargeting.sharpa import (
    create_sharpa_wave_right_spec,
    sharpa_wave_right_global_orient_from_gripper_mano,
)
from grasp_generator.retargeting.shadow import (
    create_shadow_hand_right_spec,
    shadow_hand_right_global_orient_from_mano,
)
from grasp_generator.retargeting.allegro import create_allegro_hand_right_spec
from grasp_generator.retargeting.leap import (
    create_leap_hand_right_spec,
    leap_hand_right_global_orient_from_mano,
)
from grasp_generator.retargeting.wuji_hand2 import (
    create_wuji_hand2_beta1_right_spec,
    wuji_hand2_beta1_right_global_orient_from_mano,
)


RobotHandSpecFactory = Callable[[Path], RobotHandSpec]
RobotOrientSeedFn = Callable[[np.ndarray], np.ndarray | None]


@dataclass(frozen=True)
class HandAdapter:
    hand_type: str
    robodex_robot_uid: str
    robodex_free_hand_uid: str
    default_policy_camera: str
    spec_factory: RobotHandSpecFactory
    orient_seed_from_mano_frame: RobotOrientSeedFn | None = None

    def create_spec(self, hand_assets_root: Path) -> RobotHandSpec:
        return self.spec_factory(Path(hand_assets_root))


def get_hand_adapter(hand_type: str) -> HandAdapter:
    try:
        return _HAND_ADAPTERS[str(hand_type)]
    except KeyError as exc:
        supported = ", ".join(supported_hand_types())
        raise ValueError(f"unsupported hand_type {hand_type!r}; supported: {supported}") from exc


def supported_hand_types() -> tuple[str, ...]:
    return tuple(sorted(_HAND_ADAPTERS))


def _sharpa_spec(hand_assets_root: Path) -> RobotHandSpec:
    return create_sharpa_wave_right_spec(
        hand_root=Path(hand_assets_root) / "right_sharpa_wave",
    )


def _sharpa_orient_seed(mano_orient_frame: np.ndarray) -> np.ndarray:
    identity = np.eye(4, dtype=np.float32)
    return sharpa_wave_right_global_orient_from_gripper_mano(
        mano_global_orient_object=np.asarray(mano_orient_frame, dtype=np.float32).reshape(3),
        gripper_t_object=identity,
    )


def _shadow_spec(hand_assets_root: Path) -> RobotHandSpec:
    return create_shadow_hand_right_spec(
        hand_root=Path(hand_assets_root) / "shadow_hand",
    )


def _shadow_orient_seed(mano_orient_frame: np.ndarray) -> np.ndarray:
    return shadow_hand_right_global_orient_from_mano(mano_orient_frame)


def _allegro_spec(hand_assets_root: Path) -> RobotHandSpec:
    return create_allegro_hand_right_spec(
        urdf_path=Path(hand_assets_root) / "allegro_hand" / "allegro_hand_right_glb.urdf",
    )


def _leap_spec(hand_assets_root: Path) -> RobotHandSpec:
    return create_leap_hand_right_spec(
        hand_root=Path(hand_assets_root) / "leap_hand"
    )


def _leap_orient_seed(mano_orient_frame: np.ndarray) -> np.ndarray:
    return leap_hand_right_global_orient_from_mano(mano_orient_frame)


def _wuji_hand2_beta1_spec(hand_assets_root: Path) -> RobotHandSpec:
    return create_wuji_hand2_beta1_right_spec(
        hand_root=Path(hand_assets_root) / "Wuji_hand2",
    )


def _wuji_hand2_beta1_orient_seed(mano_orient_frame: np.ndarray) -> np.ndarray:
    return wuji_hand2_beta1_right_global_orient_from_mano(mano_orient_frame)


_HAND_ADAPTERS: dict[str, HandAdapter] = {
    "wuji_hand2_beta1_right": HandAdapter(
        hand_type="wuji_hand2_beta1_right",
        robodex_robot_uid="wuji_hand2_beta1_right",
        robodex_free_hand_uid="anygrasp_wuji_hand2_beta1_free",
        default_policy_camera="side_camera",
        spec_factory=_wuji_hand2_beta1_spec,
        orient_seed_from_mano_frame=_wuji_hand2_beta1_orient_seed,
    ),
    "shadow_hand_right": HandAdapter(
        hand_type="shadow_hand_right",
        robodex_robot_uid="panda_shadow_hand_right",
        robodex_free_hand_uid="anygrasp_shadow_hand_free",
        default_policy_camera="side_camera",
        spec_factory=_shadow_spec,
        orient_seed_from_mano_frame=_shadow_orient_seed,
    ),
    "sharpa_wave_right": HandAdapter(
        hand_type="sharpa_wave_right",
        robodex_robot_uid="panda_dual_sharpa_hand_trapezoid_base",
        robodex_free_hand_uid="anygrasp_sharpa_hand_free",
        default_policy_camera="right_wrist_camera",
        spec_factory=_sharpa_spec,
        orient_seed_from_mano_frame=_sharpa_orient_seed,
    ),
    "allegro_hand_right": HandAdapter(
        hand_type="allegro_hand_right",
        robodex_robot_uid="allegro_hand_right",
        robodex_free_hand_uid="anygrasp_allegro_hand_free",
        default_policy_camera="side_camera",
        spec_factory=_allegro_spec,
    ),
    "leap_hand_right": HandAdapter(
        hand_type="leap_hand_right",
        robodex_robot_uid="leap_hand_right",
        robodex_free_hand_uid="anygrasp_leap_hand_free",
        default_policy_camera="side_camera",
        spec_factory=_leap_spec,
        orient_seed_from_mano_frame=_leap_orient_seed,
    ),
}
