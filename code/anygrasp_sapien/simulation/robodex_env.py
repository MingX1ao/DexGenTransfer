from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym


_ORIGINAL_AGENT_SENSOR_CONFIGS: dict[type, object] = {}


def configure_ycb_object_spawn_center(
    env_class: type,
    center_xy: tuple[float, float] | list[float],
) -> None:
    """Install the project-specific spawn center on RoboDex's YCB environment."""
    center = tuple(float(value) for value in center_xy)
    if len(center) != 2:
        raise ValueError("object spawn center must contain exactly two values")
    _install_ycb_object_spawn_offset(env_class)
    env_class._anygrasp_object_spawn_center_xy = center


def configure_ycb_object_support(
    env_class: type,
    *,
    height_m: float | None,
    center_xy: tuple[float, float] = (0.0, 0.0),
    half_size_xy_m: float | tuple[float, float] = 0.12,
    thickness_m: float = 0.01,
) -> None:
    """Configure an invisible support that collides only with the YCB object."""
    if height_m is not None and height_m < 0.0:
        raise ValueError("object support height must be non-negative")
    half_size_xy = _object_support_half_size_xy(half_size_xy_m)
    if thickness_m <= 0.0:
        raise ValueError("object support dimensions must be positive")
    _install_ycb_object_support(env_class)
    env_class._anygrasp_object_support_config = {
        "height_m": None if height_m is None else float(height_m),
        "center_xy": tuple(float(value) for value in center_xy),
        "half_size_xy_m": half_size_xy,
        "thickness_m": float(thickness_m),
    }


def _install_ycb_object_support(env_class: type) -> None:
    if hasattr(env_class, "_anygrasp_original_load_scene_for_support"):
        return

    original_load_scene = env_class._load_scene
    env_class._anygrasp_original_load_scene_for_support = original_load_scene
    env_class._anygrasp_object_support_config = {"height_m": None}

    def _load_scene(self, options):
        original_load_scene(self, options)
        config = self._anygrasp_object_support_config
        height_m = config["height_m"]
        self._anygrasp_object_support = None
        if height_m is None:
            return

        import sapien

        # Collision words 0/1 use a dedicated bit. The object retains its default
        # bit as well, so it still collides normally with the hand and table.
        support_bit = 1 << 30
        builder = self.scene.create_actor_builder()
        builder.set_scene_idxs([0])
        half_x, half_y = config["half_size_xy_m"]
        half_z = config["thickness_m"] / 2.0
        builder.add_box_collision(half_size=[half_x, half_y, half_z])
        builder.collision_groups = [support_bit, support_bit, 0, 0]
        center_xy = config["center_xy"]
        builder.initial_pose = sapien.Pose(
            p=[center_xy[0], center_xy[1], height_m - half_z]
        )
        self._anygrasp_object_support = builder.build_kinematic(
            name="anygrasp_object_support"
        )
        self.obj.set_collision_group_bit(group=0, bit_idx=30, bit=1)
        self.obj.set_collision_group_bit(group=1, bit_idx=30, bit=1)

    env_class._load_scene = _load_scene


def _object_support_half_size_xy(
    value: float | tuple[float, float],
) -> tuple[float, float]:
    if isinstance(value, (int, float)):
        half_size = (float(value), float(value))
    else:
        half_size = tuple(float(item) for item in value)
        if len(half_size) != 2:
            raise ValueError("object support half size must contain two values")
    if any(item <= 0.0 for item in half_size):
        raise ValueError("object support dimensions must be positive")
    return half_size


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
    direct_object_mesh_scale: float = 1.0,
    direct_object_dynamic: bool = False,
    object_static_friction: float = 0.6,
    object_dynamic_friction: float = 0.6,
    object_restitution: float = 0.0,
    object_density: float = 1000.0,
    robot_init_qpos_noise: float | None = None,
    reconfiguration_freq: int | None = None,
    object_spawn_center_xy: tuple[float, float] = (0.0, 0.0),
    object_spawn_half_extent_xy: tuple[float, float] = (0.0, 0.0),
    object_support_height_m: float | None = None,
    object_support_half_size_xy_m: float | tuple[float, float] = 0.12,
    object_support_thickness_m: float = 0.01,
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
        FREE_ALLEGRO_ROBOT_UID,
        FREE_ALLEGRO_LEFT_ROBOT_UID,
        FREE_LEAP_ROBOT_UID,
        FREE_SHARPA_ROBOT_UID,
        FREE_SHADOW_ROBOT_UID,
        FREE_WUJI_ROBOT_UID,
        register_free_allegro_agent,
        register_free_allegro_left_agent,
        register_free_leap_agent,
        register_free_sharpa_agent,
        register_free_shadow_agent,
        register_free_wuji_agent,
    )

    free_hand_registrations = {
        FREE_ALLEGRO_ROBOT_UID: register_free_allegro_agent,
        FREE_ALLEGRO_LEFT_ROBOT_UID: register_free_allegro_left_agent,
        FREE_LEAP_ROBOT_UID: register_free_leap_agent,
        FREE_SHARPA_ROBOT_UID: register_free_sharpa_agent,
        FREE_SHADOW_ROBOT_UID: register_free_shadow_agent,
        FREE_WUJI_ROBOT_UID: register_free_wuji_agent,
    }
    if robot_uids in free_hand_registrations:
        free_hand_registrations[robot_uids]()
        if str(env_id) != "AnyGraspDexGraspNetPick-v1":
            _enable_free_hand_ycb_support(grasping, robot_uids)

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
        env_kwargs["direct_object_mesh_scale"] = float(direct_object_mesh_scale)
        env_kwargs["direct_object_dynamic"] = bool(direct_object_dynamic)
        env_kwargs["object_static_friction"] = float(object_static_friction)
        env_kwargs["object_dynamic_friction"] = float(object_dynamic_friction)
        env_kwargs["object_restitution"] = float(object_restitution)
        env_kwargs["object_density"] = float(object_density)
        env_kwargs["object_support_height_m"] = (
            None if object_support_height_m is None else float(object_support_height_m)
        )
        env_kwargs["object_support_half_size_xy_m"] = object_support_half_size_xy_m
        env_kwargs["object_support_thickness_m"] = float(object_support_thickness_m)
        if robot_init_qpos_noise is not None:
            env_kwargs["robot_init_qpos_noise"] = float(robot_init_qpos_noise)
        if reconfiguration_freq is not None:
            env_kwargs["reconfiguration_freq"] = int(reconfiguration_freq)
    elif str(env_id) == "AnyGraspYCBPick-v1":
        from anygrasp_sapien.simulation.ycb_env import register_ycb_env

        register_ycb_env()

    if str(env_id) != "AnyGraspDexGraspNetPick-v1":
        configure_ycb_object_spawn_center(
            grasping.DexPickSingleYCBEnv,
            object_spawn_center_xy,
        )
        configure_ycb_object_support(
            grasping.DexPickSingleYCBEnv,
            height_m=object_support_height_m,
            center_xy=object_spawn_center_xy,
            half_size_xy_m=object_support_half_size_xy_m,
            thickness_m=object_support_thickness_m,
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
    supported_free_hands = set(
        getattr(env_class, "_anygrasp_supported_free_hand_uids", ())
    )
    if free_hand_uid in supported_free_hands:
        return
    if free_hand_uid not in env_class.SUPPORTED_ROBOTS:
        env_class.SUPPORTED_ROBOTS = [*env_class.SUPPORTED_ROBOTS, free_hand_uid]
    supported_free_hands.add(free_hand_uid)
    env_class._anygrasp_supported_free_hand_uids = tuple(sorted(supported_free_hands))
    if getattr(env_class, "_anygrasp_free_hand_support_installed", False):
        return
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
        init_qpos = torch.as_tensor(
            self.agent.keyframes["rest"].qpos,
            dtype=torch.float32,
            device=self.device,
        ).expand(batch_size, -1).clone()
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
    env_class._anygrasp_free_hand_support_installed = True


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
