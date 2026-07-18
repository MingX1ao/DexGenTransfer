from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym


def add_robodex_to_path(robodex_root: str | Path) -> Path:
    root = Path(robodex_root).expanduser().resolve()
    if not (root / "task" / "grasping.py").is_file():
        raise FileNotFoundError(f"RoboDex task/grasping.py not found under {root}")
    sys.path.insert(0, str(root))
    return root


def make_grasping_env(
    env_id: str,
    obj_id: int,
    robot_uids: str = "panda_wristcam",
    dexgraspnet_mesh_root: str | Path | None = None,
    dexgraspnet_mesh_scale: float = 0.1,
    object_spawn_center_xy: tuple[float, float] = (0.0, 0.0),
    head_camera_eye: tuple[float, float, float] | None = None,
    head_camera_target: tuple[float, float, float] | None = None,
    recording_camera_eye: tuple[float, float, float] | None = None,
    recording_camera_target: tuple[float, float, float] | None = None,
    camera_width: int | None = None,
    camera_height: int | None = None,
    dexhand_arm_init_qpos: tuple[float, ...] | None = None,
    dexhand_wrist_camera_p: tuple[float, float, float] | None = None,
    dexhand_wrist_camera_q: tuple[float, float, float, float] | None = None,
    dexhand_wrist_camera_fov_deg: float = 58.0,
    obs_mode: str = "rgbd",
    control_mode: str = "pd_joint_pos",
    render_mode: str = "rgb_array",
    max_episode_steps: int | None = None,
):
    import task.grasping as grasping
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    import numpy as np

    env_kwargs = {}
    if str(env_id) == "AnyGraspDexGraspNetPick-v1":
        from anygrasp_sapien.simulation.dexgraspnet_env import register_dexgraspnet_env

        register_dexgraspnet_env()
        if dexgraspnet_mesh_root is not None:
            env_kwargs["dexgraspnet_mesh_root"] = str(dexgraspnet_mesh_root)
        env_kwargs["dexgraspnet_mesh_scale"] = float(dexgraspnet_mesh_scale)

    if dexhand_arm_init_qpos is not None:
        _override_dexhand_arm_init_qpos(robot_uids, dexhand_arm_init_qpos)
    if dexhand_wrist_camera_p is not None or dexhand_wrist_camera_q is not None:
        _override_dexhand_wrist_camera(
            robot_uids,
            camera_p=dexhand_wrist_camera_p,
            camera_q=dexhand_wrist_camera_q,
            camera_width=camera_width,
            camera_height=camera_height,
            fov_deg=dexhand_wrist_camera_fov_deg,
        )

    if head_camera_eye is not None:
        grasping.DexPickSingleYCBEnv.head_camera_eye = list(head_camera_eye)
    if head_camera_target is not None:
        grasping.DexPickSingleYCBEnv.head_camera_target = list(head_camera_target)
    if camera_width is not None or camera_height is not None:
        width = int(camera_width if camera_width is not None else 320)
        height = int(camera_height if camera_height is not None else 240)

        if robot_uids == "panda_wristcam":
            from mani_skill.agents.robots.panda.panda_wristcam import PandaWristCam
            import sapien

            @property
            def _sensor_configs(self):
                return [
                    CameraConfig(
                        uid="hand_camera",
                        pose=sapien.Pose(p=[0, 0, 0], q=[1, 0, 0, 0]),
                        width=width,
                        height=height,
                        fov=np.pi / 2,
                        near=0.01,
                        far=100,
                        mount=self.robot.links_map["camera_link"],
                    )
                ]

            PandaWristCam._sensor_configs = _sensor_configs

        @property
        def _default_sensor_configs(self):
            base_pose = sapien_utils.look_at(eye=self.head_camera_eye, target=self.head_camera_target)
            side_pose = sapien_utils.look_at(
                eye=[0.00, -0.30, 0.40],
                target=[0.00, 0.00, 0.00],
            )
            external_pose = sapien_utils.look_at(eye=[-0.4, 0.35, 0.7], target=[0.0, 0.0, 0.05])
            configs = [
                CameraConfig("base_camera", base_pose, width, height, np.deg2rad(58), 0.01, 100),
                CameraConfig("side_camera", side_pose, width, height, np.deg2rad(58), 0.01, 100),
                CameraConfig("external_camera", external_pose, width, height, np.deg2rad(58), 0.01, 100),
            ]
            if recording_camera_eye is not None and recording_camera_target is not None:
                recording_pose = sapien_utils.look_at(
                    eye=recording_camera_eye,
                    target=recording_camera_target,
                )
                configs.append(
                    CameraConfig(
                        "recording_camera",
                        recording_pose,
                        width,
                        height,
                        np.deg2rad(58),
                        0.01,
                        100,
                    )
                )
            return configs

        grasping.DexPickSingleYCBEnv._default_sensor_configs = _default_sensor_configs

    make_kwargs = dict(
        num_envs=1,
        obs_mode=obs_mode,
        control_mode=control_mode,
        render_mode=render_mode,
        obj_id=obj_id,
        object_spawn_center_xy=tuple(float(value) for value in object_spawn_center_xy),
        robot_uids=robot_uids,
        **env_kwargs,
    )
    if max_episode_steps is not None:
        make_kwargs["max_episode_steps"] = int(max_episode_steps)
    return gym.make(env_id, **make_kwargs)


def anygrasp_vertical_arm_qpos() -> tuple[float, ...]:
    import numpy as np

    return (0.0, 0.0, 0.0, -np.pi * 2.0 / 3.0, 0.0, np.pi * 2.0 / 3.0, np.pi / 4.0)


def _override_dexhand_arm_init_qpos(
    robot_uids: str,
    arm_qpos: tuple[float, ...],
) -> None:
    import numpy as np

    arm_qpos_array = np.asarray(arm_qpos, dtype=np.float32).reshape(-1)
    if arm_qpos_array.shape != (7,):
        raise ValueError("dexhand_arm_init_qpos must contain exactly 7 arm joints")
    robot_classes = _dexhand_robot_classes()
    robot_class = robot_classes.get(str(robot_uids))
    if robot_class is None:
        return
    rest = robot_class.keyframes["rest"]
    if hasattr(robot_class, "single_arm_joint_reset_pos"):
        robot_class.single_arm_joint_reset_pos = arm_qpos_array.copy()
        # Dual-arm reset order is normalized by get_reset_pos using joint names.
        rest.qpos = np.concatenate(
            [arm_qpos_array, robot_class.single_hand_joint_reset_pos] * 2
        )
    else:
        qpos = np.asarray(rest.qpos, dtype=np.float32).copy()
        if qpos.shape[0] < 7:
            raise ValueError(f"{robot_uids} rest qpos has fewer than 7 joints")
        qpos[:7] = arm_qpos_array
        rest.qpos = qpos


def _dexhand_robot_classes() -> dict[str, object]:
    from task.robots.panda_dual_sharpa_hand_trapezoid_base import (
        PandaDualSharpaHandTrapezoidBase,
    )
    from task.robots.panda_shadow_hand_right import PandaShadowHandRight
    from task.robots.panda_sharpa_hand_right import PandaSharpaHandRight
    from task.robots.panda_soft_hand_right import PandaSoftHandRight
    from task.robots.panda_soft_hand_right_reduced import PandaSoftHandRightReduced
    from task.robots.panda_wuji_hand_right import PandaWujiHandRight

    return {
        "panda_shadow_hand_right": PandaShadowHandRight,
        "panda_soft_hand_right": PandaSoftHandRight,
        "panda_soft_hand_right_reduced": PandaSoftHandRightReduced,
        "panda_sharpa_hand_right": PandaSharpaHandRight,
        "panda_wuji_hand_right": PandaWujiHandRight,
        "panda_dual_sharpa_hand_trapezoid_base": PandaDualSharpaHandTrapezoidBase,
    }


def _override_dexhand_wrist_camera(
    robot_uids: str,
    *,
    camera_p: tuple[float, float, float] | None,
    camera_q: tuple[float, float, float, float] | None,
    camera_width: int | None,
    camera_height: int | None,
    fov_deg: float,
) -> None:
    import numpy as np
    import sapien
    from mani_skill.sensors.camera import CameraConfig

    robot_classes = _dexhand_robot_classes()
    robot_class = robot_classes.get(str(robot_uids))
    if robot_class is None:
        return
    default_pose = robot_class.wrist_camera_pose
    p = np.asarray(
        camera_p if camera_p is not None else default_pose.p,
        dtype=np.float32,
    ).reshape(3)
    q = np.asarray(
        camera_q if camera_q is not None else default_pose.q,
        dtype=np.float32,
    ).reshape(4)
    width = int(camera_width if camera_width is not None else 320)
    height = int(camera_height if camera_height is not None else 240)
    fov = np.deg2rad(float(fov_deg))
    robot_class.wrist_camera_pose = sapien.Pose(p=p.tolist(), q=q.tolist())

    @property
    def _sensor_configs(self):
        if hasattr(self, "right_palm_link"):
            return [
                CameraConfig(
                    "left_wrist_camera",
                    self.wrist_camera_pose,
                    width,
                    height,
                    fov,
                    0.01,
                    100,
                    mount=self.left_palm_link,
                ),
                CameraConfig(
                    "right_wrist_camera",
                    self.wrist_camera_pose,
                    width,
                    height,
                    fov,
                    0.01,
                    100,
                    mount=self.right_palm_link,
                ),
            ]
        return [
            CameraConfig(
                "wrist_camera",
                self.wrist_camera_pose,
                width,
                height,
                fov,
                0.01,
                100,
                mount=self.palm_link,
            )
        ]

    robot_class._sensor_configs = _sensor_configs
