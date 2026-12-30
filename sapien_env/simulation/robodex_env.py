"""Construct the two-camera free-hand scene after locating RoboDex."""

from __future__ import annotations

import sys
from pathlib import Path

from sapien_env.simulation.free_hand_agent import DEFAULT_HAND_ASSETS, FREE_HAND_REGISTRATIONS

DEXGRASPNET_ENV_ID = "AnyGraspDexGraspNetPick-v1"
SCENE_CAMERAS = ("base_camera", "side_camera")


def add_robodex_to_path(robodex_root: str | Path) -> Path:
    root = Path(robodex_root).expanduser().resolve()
    if not (root / "task" / "grasping.py").is_file():
        raise FileNotFoundError(f"RoboDex task/grasping.py not found under {root}")
    sys.path.insert(0, str(root))
    return root


def make_grasping_env(
    env_id: str,
    obj_id: int,
    *,
    robot_uids: str,
    max_episode_steps: int,
    hand_assets_root: Path = DEFAULT_HAND_ASSETS,
    dexgraspnet_mesh_root: Path | None = None,
    object_spawn_center_xy: tuple[float, float] = (0.0, 0.0),
    object_support_height_m: float | None = None,
    object_support_half_size_xy_m: tuple[float, float] = (0.12, 0.12),
    camera_width: int = 640,
    camera_height: int = 480,
    **scene_options,
):
    import gymnasium as gym
    import numpy as np
    import task.grasping as grasping
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils

    FREE_HAND_REGISTRATIONS[robot_uids](Path(hand_assets_root))
    if env_id == DEXGRASPNET_ENV_ID:
        from sapien_env.simulation.dexgraspnet_env import register_dexgraspnet_env

        register_dexgraspnet_env()
        if dexgraspnet_mesh_root is not None:
            scene_options["dexgraspnet_mesh_root"] = str(dexgraspnet_mesh_root)
        scene_options.update(
            object_spawn_center_xy=object_spawn_center_xy,
            object_support_height_m=object_support_height_m,
            object_support_half_size_xy_m=object_support_half_size_xy_m,
        )
    else:
        from sapien_env.simulation.ycb_env import configure_ycb_env

        configure_ycb_env(
            grasping.DexPickSingleYCBEnv,
            env_id,
            object_spawn_center_xy,
            object_support_height_m,
            object_support_half_size_xy_m,
        )

    @property
    def _default_sensor_configs(self):
        views = (
            (self.head_camera_eye, self.head_camera_target),
            ((0.30, -0.30, 0.40), (0.0, 0.0, 0.0)),
        )
        return [
            CameraConfig(
                name,
                sapien_utils.look_at(eye=eye, target=target),
                camera_width,
                camera_height,
                np.deg2rad(40),
                0.01,
                100,
            )
            for name, (eye, target) in zip(SCENE_CAMERAS, views)
        ]

    grasping.DexPickSingleYCBEnv._default_sensor_configs = _default_sensor_configs
    options = {"obs_mode": "rgbd", "control_mode": "pd_joint_pos", "render_mode": "rgb_array"}
    options.update(scene_options)
    return gym.make(
        env_id,
        num_envs=1,
        obj_id=obj_id,
        robot_uids=robot_uids,
        max_episode_steps=max_episode_steps,
        **options,
    )
