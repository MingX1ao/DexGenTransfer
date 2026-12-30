from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from grasp_generator.retargeting.allegro import create_allegro_hand_right_spec
from grasp_generator.retargeting.leap import create_leap_hand_right_spec
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec
from grasp_generator.retargeting.shadow import create_shadow_hand_right_spec
from grasp_generator.retargeting.sharpa import create_sharpa_wave_right_spec
from grasp_generator.retargeting.wuji_hand2 import create_wuji_hand2_beta1_right_spec


@dataclass(frozen=True)
class HandAdapter:
    hand_type: str
    robodex_free_hand_uid: str
    spec_factory: Callable[[Path], RobotHandSpec]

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


_HAND_ADAPTERS = {
    adapter.hand_type: adapter
    for adapter in (
        HandAdapter(
            "allegro_hand_right",
            "anygrasp_allegro_hand_free",
            lambda root: create_allegro_hand_right_spec(
                urdf_path=root / "allegro_hand" / "allegro_hand_right_glb.urdf"
            ),
        ),
        HandAdapter(
            "leap_hand_right",
            "anygrasp_leap_hand_free",
            lambda root: create_leap_hand_right_spec(hand_root=root / "leap_hand"),
        ),
        HandAdapter(
            "shadow_hand_right",
            "anygrasp_shadow_hand_free",
            lambda root: create_shadow_hand_right_spec(hand_root=root / "shadow_hand"),
        ),
        HandAdapter(
            "sharpa_wave_right",
            "anygrasp_sharpa_hand_free",
            lambda root: create_sharpa_wave_right_spec(hand_root=root / "right_sharpa_wave"),
        ),
        HandAdapter(
            "wuji_hand2_beta1_right",
            "anygrasp_wuji_hand2_beta1_free",
            lambda root: create_wuji_hand2_beta1_right_spec(hand_root=root / "Wuji_hand2"),
        ),
    )
}
