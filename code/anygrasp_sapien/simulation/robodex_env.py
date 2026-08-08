from __future__ import annotations

import inspect
import sys
from pathlib import Path

import gymnasium as gym


_ORIGINAL_AGENT_SENSOR_CONFIGS: dict[type, object] = {}


def ycb_object_spawn_env_kwargs(
    env_class: type,
    center_xy: tuple[float, float] | list[float],
) -> dict[str, object]:
    """Adapt the project-specific YCB spawn offset across RoboDex versions."""
    center = tuple(float(value) for value in center_xy)
    if len(center) != 2:
        raise ValueError("object spawn center must contain exactly two values")
    if "object_spawn_center_xy" in inspect.signature(env_class.__init__).parameters:
        return {"object_spawn_center_xy": center}

    _install_ycb_object_spawn_offset(env_class)
    env_class._anygrasp_object_spawn_center_xy = center
    return {}


def _install_ycb_object_spawn_offset(env_class: type) -> None:
    if hasattr(env_class, "_anygrasp_original_initialize_episode"):
        return

    original_initialize_episode = env_class._initialize_episode
    env_class._anygrasp_original_initialize_episode = original_initialize_episode
    env_class._anygrasp_object_spawn_center_xy = (0.0, 0.0)

    def _initialize_episode(self, env_idx, options):
        original_initialize_episode(self, env_idx, options)
        center = torch.as_tensor(
            self._anygrasp_object_spawn_center_xy,
            dtype=self.obj.pose.p.dtype,
            device=self.device,
        )
        if not bool(torch.any(center != 0.0)):
            return
        position = self.obj.pose.p.clone()
        position[env_idx, :2] += center
        self.obj.set_pose(Pose.create_from_pq(p=position, q=self.obj.pose.q.clone()))

    import torch
    from mani_skill.utils.structs.pose import Pose

    env_class._initialize_episode = _initialize_episode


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
    dexgraspnet_object_code: str | None = None,
    direct_object_mesh_path: str | Path | None = None,
    direct_object_id: str | None = None,
    robot_init_qpos_noise: float | None = None,
    reconfiguration_freq: int | None = None,
    object_spawn_center_xy: tuple[float, float] = (0.0, 0.0),
    object_spawn_half_extent_xy: tuple[float, float] = (0.0, 0.0),
    head_camera_eye: tuple[float, float, float] | None = None,
    head_camera_target: tuple[float, float, float] | None = None,
    side_camera_eye: tuple[float, float, float] = (0.30, -0.30, 0.40),
    side_camera_target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    enabled_scene_cameras: tuple[str, ...] | None = None,
    enable_agent_cameras: bool = True,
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
    sim_backend: str | None = None,
    render_backend: str | None = None,
):
    import task.grasping as grasping
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    import numpy as np

    from anygrasp_sapien.simulation.free_hand_agent import (
        FREE_SHARPA_ROBOT_UID,
        register_free_sharpa_agent,
    )

    if robot_uids == FREE_SHARPA_ROBOT_UID:
        register_free_sharpa_agent()
        if str(env_id) != "AnyGraspDexGraspNetPick-v1":
            _enable_free_hand_ycb_support(grasping, FREE_SHARPA_ROBOT_UID)

    env_kwargs = {}
    if str(env_id) == "AnyGraspDexGraspNetPick-v1":
        from anygrasp_sapien.simulation.dexgraspnet_env import register_dexgraspnet_env

        register_dexgraspnet_env()
        if dexgraspnet_mesh_root is not None:
            env_kwargs["dexgraspnet_mesh_root"] = str(dexgraspnet_mesh_root)
        env_kwargs["dexgraspnet_mesh_scale"] = float(dexgraspnet_mesh_scale)
        env_kwargs["object_spawn_half_extent_xy"] = tuple(
            float(value) for value in object_spawn_half_extent_xy
        )
        env_kwargs["object_spawn_center_xy"] = tuple(
            float(value) for value in object_spawn_center_xy
        )
        if dexgraspnet_object_code is not None:
            env_kwargs["dexgraspnet_object_code"] = str(dexgraspnet_object_code)
        if direct_object_mesh_path is not None:
            env_kwargs["direct_object_mesh_path"] = str(direct_object_mesh_path)
        if direct_object_id is not None:
            env_kwargs["direct_object_id"] = str(direct_object_id)
        if robot_init_qpos_noise is not None:
            env_kwargs["robot_init_qpos_noise"] = float(robot_init_qpos_noise)
        if reconfiguration_freq is not None:
            env_kwargs["reconfiguration_freq"] = int(reconfiguration_freq)
    elif str(env_id) == "AnyGraspYCBPick-v1":
        from anygrasp_sapien.simulation.ycb_env import register_ycb_env

        register_ycb_env()

    if str(env_id) != "AnyGraspDexGraspNetPick-v1":
        env_kwargs.update(
            ycb_object_spawn_env_kwargs(
                grasping.DexPickSingleYCBEnv,
                object_spawn_center_xy,
            )
        )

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
    elif not enable_agent_cameras:
        _disable_agent_cameras(robot_uids)
    else:
        _restore_agent_cameras(robot_uids)

    if head_camera_eye is not None:
        grasping.DexPickSingleYCBEnv.head_camera_eye = list(head_camera_eye)
    if head_camera_target is not None:
        grasping.DexPickSingleYCBEnv.head_camera_target = list(head_camera_target)
    width = int(camera_width if camera_width is not None else 320)
    height = int(camera_height if camera_height is not None else 240)
    enabled_scene_camera_set = (
        {"base_camera", "side_camera"}
        if enabled_scene_cameras is None
        else set(enabled_scene_cameras)
    )
    if (
        enabled_scene_cameras is None
        and recording_camera_eye is not None
        and recording_camera_target is not None
    ):
        enabled_scene_camera_set.add("recording_camera")
    valid_scene_cameras = {
        "base_camera",
        "side_camera",
        "recording_camera",
    }
    unknown_scene_cameras = enabled_scene_camera_set - valid_scene_cameras
    if unknown_scene_cameras:
        raise ValueError(
            f"unknown enabled scene cameras: {sorted(unknown_scene_cameras)}"
        )

    if camera_width is not None or camera_height is not None:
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
        configs = []
        camera_specs = {
            "base_camera": (self.head_camera_eye, self.head_camera_target),
            "side_camera": (side_camera_eye, side_camera_target),
        }
        for name in ("base_camera", "side_camera"):
            if name not in enabled_scene_camera_set:
                continue
            eye, target = camera_specs[name]
            pose = sapien_utils.look_at(eye=eye, target=target)
            configs.append(
                CameraConfig(
                    name, pose, width, height, np.deg2rad(40), 0.01, 100
                )
            )
        if "recording_camera" in enabled_scene_camera_set:
            if recording_camera_eye is None or recording_camera_target is None:
                raise ValueError(
                    "recording_camera requires recording_camera_eye and "
                    "recording_camera_target"
                )
            pose = sapien_utils.look_at(
                eye=recording_camera_eye, target=recording_camera_target
            )
            configs.append(
                CameraConfig(
                    "recording_camera",
                    pose,
                    width,
                    height,
                    np.deg2rad(40),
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
        robot_uids=robot_uids,
        **env_kwargs,
    )
    if max_episode_steps is not None:
        make_kwargs["max_episode_steps"] = int(max_episode_steps)
    if sim_backend is not None:
        make_kwargs["sim_backend"] = str(sim_backend)
    if render_backend is not None:
        make_kwargs["render_backend"] = str(render_backend)
    return gym.make(env_id, **make_kwargs)


def _enable_free_hand_ycb_support(grasping, free_hand_uid: str) -> None:
    import sapien

    env_class = grasping.DexPickSingleYCBEnv
    if getattr(env_class, "_anygrasp_free_hand_supported", False):
        return
    env_class.SUPPORTED_ROBOTS = [
        *env_class.SUPPORTED_ROBOTS,
        free_hand_uid,
    ]
    original_initialize_episode = env_class._initialize_episode

    def _initialize_episode(self, env_idx, options):
        original_uid = self.robot_uids
        self.robot_uids = "panda_sharpa_hand_right"
        try:
            original_initialize_episode(self, env_idx, options)
        finally:
            self.robot_uids = original_uid
        import torch

        batch_size = len(env_idx)
        init_qpos = torch.zeros(
            (batch_size, len(self.agent.hand_joint_names)),
            device=self.device,
        )
        self.agent.reset(init_qpos)
        self.agent.robot.set_root_pose(sapien.Pose([-1.5, 0, 0.5]))

    def _evaluate(self):
        import torch

        obj_to_goal_pos = self.goal_site.pose.p - self.obj.pose.p
        is_obj_placed = (
            torch.linalg.norm(obj_to_goal_pos, axis=1) <= self.goal_thresh
        )
        tip_positions = torch.stack(
            [link.pose.p for link in self.agent.tip_links], dim=1
        )
        tip_distances = torch.linalg.norm(
            tip_positions - self.obj.pose.p[:, None, :], dim=-1
        )
        is_grasped = torch.logical_and(
            (tip_distances < 0.07).sum(dim=1) >= 2,
            tip_distances.mean(dim=1) < 0.09,
        )
        return {
            "is_grasped": is_grasped,
            "obj_to_goal_pos": obj_to_goal_pos,
            "is_obj_placed": is_obj_placed,
            "is_robot_static": self.agent.is_static(0.2),
            "success": torch.logical_and(
                is_obj_placed, self.agent.is_static(0.2)
            ),
        }

    env_class._initialize_episode = _initialize_episode
    env_class.evaluate = _evaluate
    env_class._anygrasp_free_hand_supported = True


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
    from task.robots.panda_dual_shadow_hand_trapezoid_base import (
        PandaDualShadowHandTrapezoidBase,
    )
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
        "panda_dual_shadow_hand_trapezoid_base": PandaDualShadowHandTrapezoidBase,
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
    _remember_agent_camera_config(robot_class)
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


def _disable_agent_cameras(robot_uids: str) -> None:
    robot_class = _dexhand_robot_classes().get(str(robot_uids))
    if robot_class is None:
        return
    _remember_agent_camera_config(robot_class)

    @property
    def _sensor_configs(self):
        return []

    robot_class._sensor_configs = _sensor_configs


def _remember_agent_camera_config(robot_class: type) -> None:
    _ORIGINAL_AGENT_SENSOR_CONFIGS.setdefault(
        robot_class, robot_class.__dict__["_sensor_configs"]
    )


def _restore_agent_cameras(robot_uids: str) -> None:
    robot_class = _dexhand_robot_classes().get(str(robot_uids))
    original = _ORIGINAL_AGENT_SENSOR_CONFIGS.get(robot_class)
    if original is not None:
        robot_class._sensor_configs = original
