from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from contact_adapter.interfaces.policy import (
    CameraModel,
    GraspCandidate,
    GripperCommandWaypoint,
    GripperState,
    PointCloudObservation,
    PolicyObservation,
    PolicyPrediction,
)
from contact_adapter.interfaces.sim_backend import (
    BackendResetConfig,
    CameraTrajectory,
    ContactRecord,
    RenderedObservation,
    RobotStateTrajectory,
    RolloutMetrics,
    RolloutResult,
)
from contact_adapter.policies.vgn_policy import (
    VGN_STATE_METADATA_KEY,
    contact_adapter_pose_to_vgn_matrix,
)

DEFAULT_CAMERA_IDS = ("top", "wrist")
DEFAULT_BACKGROUND_RGB = (70, 105, 130)
DEFAULT_IMAGE_SIZE = (400, 400)
DEFAULT_CAMERA_INTRINSICS = (
    (450.0, 0.0, 200.0),
    (0.0, 450.0, 200.0),
    (0.0, 0.0, 1.0),
)
FULL_ARM_OVERVIEW_CAMERA_ID = "overview"
PREGRASP_APPROACH_OFFSET_M = 0.30
GRIPPER_CLOSE_DURATION_S = 0.5
GRIPPER_CLOSE_FORCE_N = 100.0
PANDA_ARM_JOINT_NAMES = tuple(f"panda_joint{index}" for index in range(1, 8))
PANDA_FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
PANDA_FULL_ARM_JOINT_NAMES = PANDA_ARM_JOINT_NAMES + PANDA_FINGER_JOINT_NAMES
PANDA_SHADOW_HAND_URDF = Path("data/HandsAndObejects/robots/panda_shadow_hand.urdf")
PANDA_SHADOW_VIRTUAL_TCP_T_HAND_TCP_XYZ = (0.0, 0.0, 0.0)
PANDA_SHADOW_VIRTUAL_TCP_T_HAND_TCP_RPY = (0.0, 0.0, 3.14)
SHADOW_HAND_DEFAULT_SLIGHT_CURL = {
    "shadow_WRJ2": 0.0,
    "shadow_WRJ1": 0.0,
    "shadow_FFJ4": 0.0,
    "shadow_FFJ3": 0.30,
    "shadow_FFJ2": 0.30,
    "shadow_FFJ1": 0.30,
    "shadow_MFJ4": 0.0,
    "shadow_MFJ3": 0.30,
    "shadow_MFJ2": 0.30,
    "shadow_MFJ1": 0.30,
    "shadow_RFJ4": 0.0,
    "shadow_RFJ3": 0.30,
    "shadow_RFJ2": 0.30,
    "shadow_RFJ1": 0.30,
    "shadow_LFJ5": 0.0,
    "shadow_LFJ4": 0.0,
    "shadow_LFJ3": 0.30,
    "shadow_LFJ2": 0.30,
    "shadow_LFJ1": 0.30,
    "shadow_THJ5": 0.0,
    "shadow_THJ4": 0.25,
    "shadow_THJ3": 0.0,
    "shadow_THJ2": 0.10,
    "shadow_THJ1": 0.15,
}
SHADOW_PALMAR_CONTACT_FINGER_SUFFIXES = (
    "proximal",
    "middle",
    "distal",
    "tip",
)
SHADOW_PALMAR_CONTACT_LINK_Y_MAX_M = 0.003
SHADOW_PALM_CONTACT_X_BOUNDS_M = (-0.04, 0.05)
SHADOW_PALM_CONTACT_Z_BOUNDS_M = (0.005, 0.095)
SHADOW_PALMAR_CONTACT_RGBA = (0.1, 0.85, 0.25, 1.0)
SHADOW_NON_PALMAR_CONTACT_RGBA = (0.55, 0.55, 0.55, 0.35)
PANDA_FULL_ARM_BASE_POSITION_WORLD = (-0.45, 0.15, 0.0)
VGN_WORKSPACE_CENTER_WORLD = (0.15, 0.15, 0.05)
POST_RESET_SETTLE_TIMEOUT_S = 8.0
POST_RESET_SETTLE_STABLE_S = 0.75
OBJECT_LINEAR_REST_SPEED_M_S = 0.003
OBJECT_ANGULAR_REST_SPEED_RAD_S = 0.03


class VGNPyBulletBackend:
    """SimBackendInterface implementation backed by VGN's PyBullet simulator."""

    def __init__(
        self,
        *,
        vgn_repo: str | Path = "data/githubRepo/vgn",
        scene: str = "pile",
        object_set: str = "blocks",
        object_count: int = 1,
        object_id: str | None = None,
        object_urdf_paths: Sequence[str | Path] | None = None,
        tsdf_view_count: int = 6,
        camera_ids: Sequence[str] = DEFAULT_CAMERA_IDS,
        background_rgb: Sequence[int] = DEFAULT_BACKGROUND_RGB,
        use_full_arm: bool = False,
        robot_model: str | None = None,
        robot_urdf_path: str | Path | None = None,
        sim_gui: bool = False,
    ) -> None:
        self.vgn_repo = Path(vgn_repo).resolve()
        self.scene = scene
        self.object_set = object_set
        self.object_count = int(object_count)
        self.object_id = object_id or f"vgn_{object_set}_{scene}"
        self.object_urdf_paths = (
            tuple(Path(path).resolve() for path in object_urdf_paths)
            if object_urdf_paths is not None
            else None
        )
        self.tsdf_view_count = int(tsdf_view_count)
        self.camera_ids = tuple(camera_ids)
        self.background_rgb = _rgb_tuple(background_rgb)
        self.use_full_arm = bool(use_full_arm)
        self.robot_model = robot_model or ("panda_arm_hand" if self.use_full_arm else "panda_hand")
        self.robot_urdf_path = Path(robot_urdf_path).resolve() if robot_urdf_path is not None else None
        self.sim_gui = sim_gui
        self.sim: Any | None = None
        self.reset_config: BackendResetConfig | None = None
        self.observation: RenderedObservation | None = None
        self.tsdf: Any | None = None
        self.pc: Any | None = None
        self._commanded_world_T_tcp: Any | None = None
        self._object_body_ids: set[int] = set()
        self.contacts: list[ContactRecord] = []
        self.partial_points_world_by_camera: dict[str, np.ndarray] = {}
        self.partial_colors_by_camera: dict[str, np.ndarray] = {}
        self.camera_samples: list[
            tuple[
                float,
                dict[str, np.ndarray],
                dict[str, np.ndarray],
                dict[str, np.ndarray],
            ]
        ] = []
        self.image_only_camera_samples: list[dict[str, np.ndarray]] = []
        self.robot_samples: list[tuple[float, np.ndarray, float, str]] = []
        self.joint_samples: list[tuple[np.ndarray, np.ndarray]] = []
        self._last_camera_time = -np.inf
        self._last_robot_time = -np.inf

    @property
    def backend_id(self) -> str:
        return f"vgn_pybullet:{self.scene}:{self.object_set}"

    def reset(self, config: BackendResetConfig) -> None:
        self.close()
        self.reset_config = config
        self.contacts = []
        self.partial_points_world_by_camera = {}
        self.partial_colors_by_camera = {}
        self.camera_samples = []
        self.image_only_camera_samples = []
        self.robot_samples = []
        self.joint_samples = []
        self._commanded_world_T_tcp = None
        self._last_camera_time = -np.inf
        self._last_robot_time = -np.inf
        with pushd(self.vgn_repo):
            from vgn.simulation import ClutterRemovalSim

            sim_object_set = "blocks" if self.object_urdf_paths else self.object_set
            self.sim = ClutterRemovalSim(
                self.scene,
                sim_object_set,
                gui=self.sim_gui,
                seed=config.seed,
            )
            self._set_camera_intrinsics()
            self.sim.urdf_root = self.vgn_repo / "data" / "urdfs"
            if self.object_urdf_paths is None:
                self.sim.object_urdfs = [
                    path.resolve() for path in self.sim.object_urdfs
                ]
            else:
                self.sim.object_set = self.object_set
                self.sim.object_urdfs = list(self.object_urdf_paths)
                self.sim.global_scaling = 1.0
            self.sim.gripper.urdf_path = self._robot_urdf_for_vgn_gripper()
            if self.robot_model == "panda_arm_hand":
                self.sim.gripper = FullArmPandaGripper(self.sim.world)
                self.sim.gripper.urdf_path = self._robot_urdf_for_vgn_gripper()
            elif self.robot_model == "panda_shadow_hand":
                self.sim.gripper = FullArmShadowHandRobot(self.sim.world)
                self.sim.gripper.urdf_path = self._robot_urdf_for_vgn_gripper()
            self.sim.reset(self.object_count)
            self._object_body_ids = self._current_object_body_ids()
            self._wait_for_scene_to_settle()
            self._set_static_background_color()

    def render_observation(self, *, sample_id: str) -> RenderedObservation:
        sim = self._require_sim()
        tsdf, pc, integration_time_s = sim.acquire_tsdf(n=self.tsdf_view_count)
        self.tsdf = tsdf
        self.pc = pc

        points = np.asarray(pc.points, dtype=np.float32)
        camera_model = self._camera_model("top")
        point_cloud = PointCloudObservation(
            points=points,
            frame_id="vgn_task",
            world_T_frame=np.eye(4, dtype=np.float32),
            camera=camera_model,
            metadata={
                "source": "vgn_high_res_tsdf_cloud",
                "tsdf_view_count": self.tsdf_view_count,
                "integration_time_s": float(integration_time_s),
                "object_urdf_count": (
                    len(self.object_urdf_paths)
                    if self.object_urdf_paths is not None
                    else len(sim.object_urdfs)
                ),
            },
        )
        gripper_state = GripperState(
            gripper_id=self.robot_model,
            world_T_gripper=np.eye(4, dtype=np.float32),
            width_m=float(sim.gripper.max_opening_width),
            max_width_m=float(sim.gripper.max_opening_width),
            phase="pre_policy",
        )
        self.observation = RenderedObservation(
            sample_id=sample_id,
            point_cloud=point_cloud,
            gripper_state=gripper_state,
            object_id=self.object_id,
            timestamp_s=float(sim.world.sim_time),
            metadata={
                "backend_id": self.backend_id,
                "has_vgn_state": True,
                "object_urdf_paths": [
                    path.as_posix()
                    for path in (
                        self.object_urdf_paths
                        if self.object_urdf_paths is not None
                        else sim.object_urdfs
                    )
                ],
            },
        )
        return self.observation

    def build_policy_observation(self) -> PolicyObservation:
        if self.observation is None:
            raise RuntimeError("render_observation must be called before policy observation")
        if self.tsdf is None or self.pc is None:
            raise RuntimeError("VGN state is missing; render_observation must run first")
        return PolicyObservation(
            sample_id=self.observation.sample_id,
            point_cloud=self.observation.point_cloud,
            gripper_state=self.observation.gripper_state,
            object_id=self.observation.object_id,
            timestamp_s=self.observation.timestamp_s,
            metadata={
                **dict(self.observation.metadata),
                VGN_STATE_METADATA_KEY: self._make_vgn_state(self.tsdf, self.pc),
            },
        )

    def execute_gripper_candidate(
        self,
        candidate: GraspCandidate,
        *,
        command_waypoints: Sequence[GripperCommandWaypoint] = (),
    ) -> RolloutMetrics:
        sim = self._require_sim()
        self.contacts = []
        self.partial_points_world_by_camera = {}
        self.partial_colors_by_camera = {}
        self.camera_samples = []
        self.image_only_camera_samples = []
        self.robot_samples = []
        self.joint_samples = []
        self._last_camera_time = -np.inf
        self._last_robot_time = -np.inf

        from vgn.grasp import Label
        from vgn.utils.transform import Transform

        target = Transform.from_matrix(
            contact_adapter_pose_to_vgn_matrix(candidate.world_T_gripper)
        )
        pregrasp = target * Transform.from_list(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -PREGRASP_APPROACH_OFFSET_M]
        )
        retreat = _retreat_pose(target)

        self._commanded_world_T_tcp = _copy_transform(pregrasp)
        sim.gripper.reset(_copy_transform(pregrasp))
        self._sample("pregrasp")
        if _gripper_detect_contact(sim.gripper):
            success = False
            final_width = sim.gripper.max_opening_width
            failure_reason = "pregrasp_collision"
        else:
            self._move_tcp(target, phase="approach", abort_on_contact=True)
            self._sample("approach")
            self._close_gripper(0.0, phase="close")
            self._move_tcp(retreat, phase="lift", abort_on_contact=False)
            self._sample("lift")
            success = bool(_gripper_check_success(sim.gripper))
            final_width = (
                _safe_gripper_width(sim.gripper)
                if success
                else sim.gripper.max_opening_width
            )
            failure_reason = None if success else _failure_reason(final_width, sim.gripper.max_opening_width, self.contacts)

        contact_count = len(self.contacts)
        max_force = max((contact.force_n or 0.0 for contact in self.contacts), default=0.0)
        if hasattr(sim.gripper, "body"):
            sim.world.remove_body(sim.gripper.body)
        self._commanded_world_T_tcp = None
        if success:
            label = Label.SUCCESS
        else:
            label = Label.FAILURE
        return RolloutMetrics(
            success=label == Label.SUCCESS,
            contact_count=contact_count,
            max_contact_force_n=max_force,
            candidate_rank=candidate.rank,
            failure_reason=failure_reason,
            metadata={
                "final_width_m": float(final_width),
                "backend_id": self.backend_id,
                "camera_ids": list(self.camera_ids),
                "robot_model": self.robot_model,
                "vgn_gripper_action_executed": self.robot_model != "panda_shadow_hand",
                "vgn_gripper_width_recorded_as_trigger": self.robot_model == "panda_shadow_hand",
            },
        )

    def collect_contacts(self) -> Sequence[ContactRecord]:
        return tuple(self.contacts)

    def collect_camera_trajectory(self) -> CameraTrajectory | None:
        if not self.camera_samples:
            return None
        timestamps = np.asarray([sample[0] for sample in self.camera_samples], dtype=np.float32)
        rgb_by_camera: dict[str, np.ndarray] = {}
        depth_by_camera: dict[str, np.ndarray] = {}
        world_T_camera_by_camera: dict[str, np.ndarray] = {}
        image_only_rgb_by_camera: dict[str, np.ndarray] = {}
        for camera_id in self.camera_ids:
            if all(camera_id in sample[1] for sample in self.camera_samples):
                rgb_by_camera[camera_id] = np.stack(
                    [sample[1][camera_id] for sample in self.camera_samples],
                    axis=0,
                )
            if all(camera_id in sample[2] for sample in self.camera_samples):
                depth_by_camera[camera_id] = np.stack(
                    [sample[2][camera_id] for sample in self.camera_samples],
                    axis=0,
                )
            if all(camera_id in sample[3] for sample in self.camera_samples):
                world_T_camera_by_camera[camera_id] = np.stack(
                    [sample[3][camera_id] for sample in self.camera_samples],
                    axis=0,
                )
        for camera_id in self._image_only_camera_ids():
            if all(camera_id in sample for sample in self.image_only_camera_samples):
                image_only_rgb_by_camera[camera_id] = np.stack(
                    [sample[camera_id] for sample in self.image_only_camera_samples],
                    axis=0,
                )
        return CameraTrajectory(
            timestamps_s=timestamps,
            rgb_by_camera=rgb_by_camera,
            depth_m_by_camera=depth_by_camera,
            world_T_camera_by_camera=world_T_camera_by_camera,
            partial_points_world_by_camera=self.partial_points_world_by_camera,
            partial_colors_by_camera=self.partial_colors_by_camera,
            image_only_rgb_by_camera=image_only_rgb_by_camera,
            camera_models={
                camera_id: self._camera_model(camera_id)
                for camera_id in self.camera_ids
            },
            metadata={
                "backend_id": self.backend_id,
                "camera_ids": list(self.camera_ids),
                "background_rgb": list(self.background_rgb),
                "wrist_pose_source": "commanded_tcp",
            },
        )

    def collect_robot_trajectory(self) -> RobotStateTrajectory | None:
        if not self.robot_samples:
            return None
        phase_names = tuple(dict.fromkeys(sample[3] for sample in self.robot_samples))
        phase_to_id = {phase: index for index, phase in enumerate(phase_names)}
        return RobotStateTrajectory(
            timestamps_s=np.asarray([sample[0] for sample in self.robot_samples], dtype=np.float32),
            world_T_gripper=np.stack([sample[1] for sample in self.robot_samples], axis=0),
            gripper_width_m=np.asarray([sample[2] for sample in self.robot_samples], dtype=np.float32),
            joint_positions=(
                np.stack([sample[0] for sample in self.joint_samples], axis=0)
                if self.joint_samples
                else None
            ),
            joint_velocities=(
                np.stack([sample[1] for sample in self.joint_samples], axis=0)
                if self.joint_samples
                else None
            ),
            joint_names=(
                _robot_joint_names(self._require_sim().gripper)
                if self.joint_samples
                else ()
            ),
            phase_ids=np.asarray([phase_to_id[sample[3]] for sample in self.robot_samples], dtype=np.int32),
            phase_names=phase_names,
            metadata={
                "backend_id": self.backend_id,
                "robot_model": self.robot_model,
            },
        )

    def build_rollout_result(
        self,
        *,
        policy_prediction: PolicyPrediction,
        selected_candidate: GraspCandidate | None,
        command_waypoints: Sequence[GripperCommandWaypoint],
        metrics: RolloutMetrics,
    ) -> RolloutResult:
        if self.reset_config is None or self.observation is None:
            raise RuntimeError("reset and render_observation must run before export")
        contacts = self.collect_contacts()
        return RolloutResult(
            sample_id=self.observation.sample_id,
            reset_config=self.reset_config,
            observation=self.observation,
            policy_prediction=policy_prediction,
            selected_candidate=selected_candidate,
            command_waypoints=command_waypoints,
            contacts=contacts,
            metrics=metrics,
            camera_trajectory=self.collect_camera_trajectory(),
            robot_trajectory=self.collect_robot_trajectory(),
            metadata={"backend_id": self.backend_id},
        )

    def close(self) -> None:
        if self.sim is not None:
            self.sim.world.close()
            self.sim = None

    def _move_tcp(self, target: Any, *, phase: str, abort_on_contact: bool) -> None:
        sim = self._require_sim()
        tcp = _copy_transform(self._require_commanded_tcp())
        diff = target.translation - tcp.translation
        distance = float(np.linalg.norm(diff))
        if distance <= 1e-9:
            return
        n_steps = max(1, int(distance / 0.002))
        step = diff / n_steps
        for _ in range(n_steps):
            tcp.translation += step
            self._commanded_world_T_tcp = _copy_transform(tcp)
            sim.gripper.update_tcp_constraint(tcp)
            self._step_for_duration(0.002 / 0.10, phase=phase)
            if abort_on_contact and _gripper_detect_contact(sim.gripper):
                return

    def _step_for_duration(self, duration_s: float, *, phase: str) -> None:
        sim = self._require_sim()
        steps = max(1, int(duration_s / sim.world.dt))
        for _ in range(steps):
            sim.world.step()
            self._sample(phase)

    def _close_gripper(self, width_m: float, *, phase: str) -> None:
        sim = self._require_sim()
        start_width = _safe_gripper_width(sim.gripper)
        target_width = float(np.clip(width_m, 0.0, sim.gripper.max_opening_width))
        close_speed = abs(start_width - target_width) / max(GRIPPER_CLOSE_DURATION_S, sim.world.dt)
        _set_gripper_width(
            sim.gripper,
            target_width,
            max_speed_m_s=close_speed,
            force_n=GRIPPER_CLOSE_FORCE_N,
        )
        steps = max(1, int(GRIPPER_CLOSE_DURATION_S / sim.world.dt))
        for _ in range(steps):
            sim.world.step()
            self._sample(phase)

    def _sample(self, phase: str) -> None:
        sim = self._require_sim()
        t = float(sim.world.sim_time)
        recording = self._recording()
        if t - self._last_robot_time >= 1.0 / recording.robot_state_hz:
            if hasattr(sim.gripper, "body"):
                world_T_tcp = _gripper_tcp_pose(sim.gripper)
                self.robot_samples.append(
                    (
                        t,
                        np.asarray(world_T_tcp.as_matrix(), dtype=np.float32),
                        _safe_gripper_width(sim.gripper),
                        phase,
                    )
                )
                joint_state = _robot_joint_state(sim.gripper)
                if joint_state is not None:
                    self.joint_samples.append(joint_state)
                self._last_robot_time = t
        if t - self._last_camera_time >= 1.0 / recording.camera_fps_hz:
            rgb_by_camera: dict[str, np.ndarray] = {}
            depth_by_camera: dict[str, np.ndarray] = {}
            pose_by_camera: dict[str, np.ndarray] = {}
            image_only_rgb_by_camera: dict[str, np.ndarray] = {}
            for camera_id in self.camera_ids:
                rgb, depth, world_T_camera, segmentation = (
                    self._render_camera_with_pose(camera_id)
                )
                rgb_by_camera[camera_id] = rgb
                depth_by_camera[camera_id] = depth
                pose_by_camera[camera_id] = world_T_camera
                if camera_id not in self.partial_points_world_by_camera:
                    points, colors = self._visible_object_points_from_depth(
                        rgb=rgb,
                        depth=depth,
                        world_T_camera=world_T_camera,
                        segmentation=segmentation,
                    )
                    self.partial_points_world_by_camera[camera_id] = points
                    self.partial_colors_by_camera[camera_id] = colors
            for camera_id in self._image_only_camera_ids():
                rgb, _, _, _ = self._render_camera_with_pose(camera_id)
                image_only_rgb_by_camera[camera_id] = rgb
            self.camera_samples.append((t, rgb_by_camera, depth_by_camera, pose_by_camera))
            self.image_only_camera_samples.append(image_only_rgb_by_camera)
            self._last_camera_time = t
        if recording.record_contacts and hasattr(sim.gripper, "body"):
            self.contacts.extend(self._current_contacts(phase))

    def _current_contacts(self, phase: str) -> list[ContactRecord]:
        sim = self._require_sim()
        if hasattr(sim.gripper, "contact_records"):
            return sim.gripper.contact_records(phase, float(sim.world.sim_time))
        records: list[ContactRecord] = []
        for contact in sim.world.get_contacts(sim.gripper.body):
            if hasattr(sim.gripper, "is_object_hand_contact") and not sim.gripper.is_object_hand_contact(contact):
                continue
            records.append(
                ContactRecord(
                    time_s=float(sim.world.sim_time),
                    object_point_world=np.asarray(contact.point, dtype=np.float32),
                    gripper_point_world=np.asarray(contact.point, dtype=np.float32),
                    normal_world=np.asarray(contact.normal, dtype=np.float32),
                    force_n=float(contact.force),
                    object_link_name=getattr(contact.bodyB, "name", None),
                    gripper_link_name=getattr(contact.bodyA, "name", None),
                    phase=phase,
                    metadata={"depth": float(contact.depth)},
                )
            )
        return records

    def _render_camera_with_pose(
        self,
        camera_id: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sim = self._require_sim()
        extrinsic = self._camera_extrinsic(camera_id)
        rgb, depth, segmentation = self._render_rgb_depth_segmentation(extrinsic)
        rgb = self._apply_background_color(rgb, depth)
        world_T_camera = extrinsic.inverse().as_matrix()
        return (
            np.asarray(rgb, dtype=np.uint8),
            np.asarray(depth, dtype=np.float32),
            np.asarray(world_T_camera, dtype=np.float32),
            np.asarray(segmentation, dtype=np.int32),
        )

    def _render_rgb_depth_segmentation(
        self,
        extrinsic: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sim = self._require_sim()
        import pybullet

        height = int(sim.camera.intrinsic.height)
        width = int(sim.camera.intrinsic.width)
        gl_view_matrix = np.asarray(extrinsic.as_matrix(), dtype=np.float64).copy()
        gl_view_matrix[2, :] *= -1.0
        gl_view_matrix = gl_view_matrix.flatten(order="F")
        gl_proj_matrix = np.asarray(sim.camera.proj_matrix, dtype=np.float64).flatten(
            order="F"
        )
        result = sim.world.p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=gl_view_matrix,
            projectionMatrix=gl_proj_matrix,
            renderer=pybullet.ER_TINY_RENDERER,
        )
        rgba = np.asarray(result[2], dtype=np.uint8).reshape(height, width, 4)
        z_buffer = np.asarray(result[3], dtype=np.float64).reshape(height, width)
        segmentation = np.asarray(result[4], dtype=np.int32).reshape(height, width)
        depth = (
            float(sim.camera.far)
            * float(sim.camera.near)
            / (
                float(sim.camera.far)
                - (float(sim.camera.far) - float(sim.camera.near)) * z_buffer
            )
        )
        return rgba[:, :, :3], depth, segmentation

    def _visible_object_points_from_depth(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        world_T_camera: np.ndarray,
        segmentation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        sim = self._require_sim()
        intrinsics = np.asarray(sim.camera.intrinsic.K, dtype=np.float64)
        depth = np.asarray(depth, dtype=np.float64)
        rgb = np.asarray(rgb, dtype=np.uint8)
        segmentation = np.asarray(segmentation, dtype=np.int64)
        height, width = depth.shape
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        valid = np.isfinite(depth)
        valid &= depth > float(sim.camera.near)
        valid &= depth < 0.99 * float(sim.camera.far)
        valid &= self._object_segmentation_mask(segmentation)

        z = depth[valid]
        x = (u[valid].astype(np.float64) - intrinsics[0, 2]) * z / intrinsics[0, 0]
        y = (v[valid].astype(np.float64) - intrinsics[1, 2]) * z / intrinsics[1, 1]
        points_camera = np.stack([x, y, z], axis=1)
        points_world = points_camera @ np.asarray(world_T_camera, dtype=np.float64)[:3, :3].T
        points_world += np.asarray(world_T_camera, dtype=np.float64)[:3, 3]

        colors = rgb[valid][:, :3]
        return points_world.astype(np.float32), colors.astype(np.uint8)

    def _object_segmentation_mask(self, segmentation: np.ndarray) -> np.ndarray:
        if not self._object_body_ids:
            return np.zeros_like(segmentation, dtype=bool)
        object_ids = np.asarray(sorted(self._object_body_ids), dtype=np.int64)
        segmentation = np.asarray(segmentation, dtype=np.int64)
        foreground = segmentation >= 0
        decoded_body_ids = segmentation & ((1 << 24) - 1)
        return foreground & (
            np.isin(segmentation, object_ids)
            | np.isin(decoded_body_ids, object_ids)
        )

    def _current_object_body_ids(self) -> set[int]:
        sim = self._require_sim()
        setup_names = {"plane", "box"}
        return {
            int(uid)
            for uid, body in sim.world.bodies.items()
            if getattr(body, "name", "") not in setup_names
        }

    def _wait_for_scene_to_settle(self) -> None:
        sim = self._require_sim()
        if not self._object_body_ids:
            return
        stable_steps_required = max(
            1,
            int(np.ceil(POST_RESET_SETTLE_STABLE_S / sim.world.dt)),
        )
        max_steps = max(1, int(np.ceil(POST_RESET_SETTLE_TIMEOUT_S / sim.world.dt)))
        stable_steps = 0
        last_linear = np.inf
        last_angular = np.inf
        for _ in range(max_steps):
            sim.world.step()
            last_linear, last_angular = self._object_motion_stats()
            if (
                last_linear <= OBJECT_LINEAR_REST_SPEED_M_S
                and last_angular <= OBJECT_ANGULAR_REST_SPEED_RAD_S
            ):
                stable_steps += 1
                if stable_steps >= stable_steps_required:
                    return
            else:
                stable_steps = 0
        raise RuntimeError(
            "objects did not settle before rollout start: "
            f"max_linear_speed_m_s={last_linear:.6f}, "
            f"max_angular_speed_rad_s={last_angular:.6f}"
        )

    def _object_motion_stats(self) -> tuple[float, float]:
        sim = self._require_sim()
        max_linear = 0.0
        max_angular = 0.0
        for uid in self._object_body_ids:
            body = sim.world.bodies.get(uid)
            if body is None:
                continue
            linear, angular = body.get_velocity()
            max_linear = max(max_linear, float(np.linalg.norm(linear)))
            max_angular = max(max_angular, float(np.linalg.norm(angular)))
        return max_linear, max_angular

    def _camera_extrinsic(self, camera_id: str) -> Any:
        sim = self._require_sim()
        from vgn.perception import camera_on_sphere
        from vgn.utils.transform import Rotation, Transform

        if camera_id == "top":
            if self.use_full_arm:
                eye = np.asarray([0.25, 0.95, 0.32], dtype=np.float64)
                target = np.asarray([0.15, 0.15, 0.08], dtype=np.float64)
                up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                return Transform.look_at(eye, target, up)
            origin = Transform(
                Rotation.identity(),
                np.r_[sim.size / 2, sim.size / 2, 0.0],
            )
            return camera_on_sphere(origin, 2.0 * sim.size, np.pi / 6.0, np.pi / 4.0)
        if camera_id == "wrist":
            return self._wrist_camera_extrinsic_from_matrix(
                self._require_commanded_tcp().as_matrix()
            )
        if camera_id == FULL_ARM_OVERVIEW_CAMERA_ID and self.use_full_arm:
            eye = np.asarray([0.65, -0.85, 1.10], dtype=np.float64)
            target = np.asarray([0.05, 0.05, 0.08], dtype=np.float64)
            up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            return Transform.look_at(eye, target, up)
        raise ValueError(f"unknown VGN camera id: {camera_id}")

    def _apply_background_color(self, rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
        rgb = np.asarray(rgb, dtype=np.uint8).copy()
        depth = np.asarray(depth, dtype=np.float32)
        sim = self._require_sim()
        background = np.asarray(self.background_rgb, dtype=np.uint8)
        far_mask = depth >= 0.99 * float(sim.camera.far)
        if np.any(far_mask):
            rgb[far_mask] = background
        return rgb

    def _set_static_background_color(self) -> None:
        sim = self._require_sim()
        for body in sim.world.bodies.values():
            if body.name == "plane":
                sim.world.p.changeVisualShape(
                    body.uid,
                    -1,
                    rgbaColor=[
                        self.background_rgb[0] / 255.0,
                        self.background_rgb[1] / 255.0,
                        self.background_rgb[2] / 255.0,
                        1.0,
                    ],
                )

    def _set_camera_intrinsics(self) -> None:
        sim = self._require_sim()
        from vgn.perception import CameraIntrinsic

        height, width = DEFAULT_IMAGE_SIZE
        intrinsics = DEFAULT_CAMERA_INTRINSICS
        sim.camera = sim.world.add_camera(
            CameraIntrinsic(
                width=width,
                height=height,
                fx=intrinsics[0][0],
                fy=intrinsics[1][1],
                cx=intrinsics[0][2],
                cy=intrinsics[1][2],
            ),
            near=sim.camera.near,
            far=sim.camera.far,
        )

    def _wrist_camera_extrinsic_from_matrix(self, world_T_tcp: np.ndarray) -> Any:
        from vgn.utils.transform import Transform

        tcp_T_camera = _tcp_T_wrist_camera()
        world_T_camera = np.asarray(world_T_tcp, dtype=np.float64) @ tcp_T_camera
        return Transform.from_matrix(world_T_camera).inverse()

    def _camera_model(self, camera_id: str) -> CameraModel:
        sim = self._require_sim()
        if camera_id == "top":
            world_T_camera = self._camera_extrinsic(camera_id).inverse().as_matrix()
        elif camera_id == "wrist":
            world_T_camera = np.eye(4, dtype=np.float32)
            pose_source = "commanded_tcp_per_frame"
        else:
            raise ValueError(f"unknown VGN camera id: {camera_id}")
        if camera_id == "top":
            pose_source = "static"
        return CameraModel(
            camera_id=camera_id,
            world_T_camera=np.asarray(world_T_camera, dtype=np.float32),
            intrinsics=np.asarray(sim.camera.intrinsic.K, dtype=np.float32),
            image_size=(int(sim.camera.intrinsic.height), int(sim.camera.intrinsic.width)),
            metadata={
                "frame_id": "vgn_task",
                "mount": camera_id,
                "pose_source": pose_source,
            },
        )

    def _make_vgn_state(self, tsdf: Any, pc: Any) -> Any:
        from vgn.experiments.clutter_removal import State

        return State(tsdf, pc)

    def _recording(self) -> Any:
        if self.reset_config is None:
            raise RuntimeError("backend has not been reset")
        return self.reset_config.recording

    def _require_sim(self) -> Any:
        if self.sim is None:
            raise RuntimeError("backend has not been reset")
        return self.sim

    def _require_commanded_tcp(self) -> Any:
        if self._commanded_world_T_tcp is None:
            raise RuntimeError("wrist camera requested before a commanded TCP exists")
        return self._commanded_world_T_tcp

    def _image_only_camera_ids(self) -> tuple[str, ...]:
        if self.use_full_arm:
            return (FULL_ARM_OVERVIEW_CAMERA_ID,)
        return ()

    def _robot_urdf_for_vgn_gripper(self) -> Path:
        if self.robot_urdf_path is not None:
            return self.robot_urdf_path
        if self.robot_model == "panda_arm_hand":
            return (self.vgn_repo / "data/urdfs/panda/arm_hand.urdf").resolve()
        if self.robot_model == "panda_shadow_hand":
            return PANDA_SHADOW_HAND_URDF.resolve()
        return (self.vgn_repo / "data/urdfs/panda/hand.urdf").resolve()


class FullArmPandaGripper:
    """Panda arm+hand wrapper matching VGN's minimal Gripper API."""

    def __init__(self, world: Any) -> None:
        self.world = world
        self.urdf_path = Path("data/urdfs/panda/arm_hand.urdf")
        self.max_opening_width = 0.08
        self.finger_depth = 0.05
        self.T_body_tcp = _identity_transform()
        self.T_tcp_body = _identity_transform()
        self.body: Any | None = None
        self.arm_joint_names = PANDA_ARM_JOINT_NAMES
        self.finger_joint_names = PANDA_FINGER_JOINT_NAMES
        self.control_joint_names = PANDA_FULL_ARM_JOINT_NAMES
        self.tcp_link_name = "panda_tcp"
        self._tcp_link_index = -1
        self.hand_link_names = ("panda_hand", "panda_leftfinger", "panda_rightfinger")
        self._hand_link_indices: set[int] = set()

    def reset(self, T_world_tcp: Any) -> None:
        base_pose = _panda_full_arm_base_pose()
        self.body = _load_fixed_base_urdf(self.world, self.urdf_path, base_pose)
        self._tcp_link_index = self.body.links[self.tcp_link_name].link_index
        self._hand_link_indices = {
            self.body.links[name].link_index
            for name in self.hand_link_names
            if name in self.body.links
        }
        self._disable_base_collisions()
        self._set_default_arm_pose()
        self._set_finger_width(self.max_opening_width, kinematics=True)
        self.update_tcp_constraint(T_world_tcp, kinematics=True)

        import pybullet

        self.world.add_constraint(
            self.body,
            self.body.links["panda_leftfinger"],
            self.body,
            self.body.links["panda_rightfinger"],
            pybullet.JOINT_GEAR,
            [1.0, 0.0, 0.0],
            _identity_transform(),
            _identity_transform(),
        ).change(gearRatio=-1, erp=0.1, maxForce=50)
        self.joint1 = self.body.joints["panda_finger_joint1"]
        self.joint2 = self.body.joints["panda_finger_joint2"]

    def update_tcp_constraint(self, T_world_tcp: Any, *, kinematics: bool = False) -> None:
        positions = self._ik(T_world_tcp)
        self._set_arm_positions(positions, kinematics=kinematics)

    def detect_contact(self, threshold: float = 5.0) -> bool:
        return bool(self._hand_contact_points())

    def check_success(self) -> bool:
        return bool(
            self._hand_contact_points()
            and self.read() > 0.1 * self.max_opening_width
        )

    def read(self) -> float:
        return float(
            self.body.joints["panda_finger_joint1"].get_position()
            + self.body.joints["panda_finger_joint2"].get_position()
        )

    def get_tcp_pose(self) -> Any:
        from vgn.utils.transform import Rotation, Transform

        link_state = self.world.p.getLinkState(self.body.uid, self._tcp_link_index)
        return Transform(
            Rotation.from_quat(link_state[1]),
            np.asarray(link_state[0], dtype=np.float64),
        )

    def get_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        positions = []
        velocities = []
        for name in self.control_joint_names:
            joint = self.body.joints[name]
            state = self.world.p.getJointState(joint.body_uid, joint.joint_index)
            positions.append(float(state[0]))
            velocities.append(float(state[1]))
        return (
            np.asarray(positions, dtype=np.float32),
            np.asarray(velocities, dtype=np.float32),
        )

    def _ik(self, T_world_tcp: Any) -> np.ndarray:
        lower = np.asarray(
            [self.body.joints[name].lower_limit for name in self.arm_joint_names],
            dtype=np.float64,
        )
        upper = np.asarray(
            [self.body.joints[name].upper_limit for name in self.arm_joint_names],
            dtype=np.float64,
        )
        current = np.asarray(
            [self.body.joints[name].get_position() for name in self.arm_joint_names],
            dtype=np.float64,
        )
        ranges = upper - lower
        result = self.world.p.calculateInverseKinematics(
            self.body.uid,
            self._tcp_link_index,
            targetPosition=np.asarray(T_world_tcp.translation, dtype=np.float64),
            targetOrientation=T_world_tcp.rotation.as_quat(),
            lowerLimits=lower.tolist(),
            upperLimits=upper.tolist(),
            jointRanges=ranges.tolist(),
            restPoses=current.tolist(),
            maxNumIterations=80,
            residualThreshold=1e-4,
        )
        return np.asarray(result[: len(self.arm_joint_names)], dtype=np.float64)

    def _set_default_arm_pose(self) -> None:
        defaults = {
            "panda_joint1": 0.0,
            "panda_joint2": -0.785,
            "panda_joint3": 0.0,
            "panda_joint4": -2.356,
            "panda_joint5": 0.0,
            "panda_joint6": 1.571,
            "panda_joint7": 0.785,
        }
        self._set_arm_positions(
            np.asarray([defaults[name] for name in self.arm_joint_names], dtype=np.float64),
            kinematics=True,
        )

    def _set_arm_positions(self, positions: np.ndarray, *, kinematics: bool) -> None:
        for name, position in zip(self.arm_joint_names, positions):
            self.body.joints[name].set_position(float(position), kinematics=kinematics)

    def _set_finger_width(
        self,
        width: float,
        *,
        kinematics: bool,
        max_speed_m_s: float | None = None,
        force_n: float | None = None,
    ) -> None:
        width = float(np.clip(width, 0.0, self.max_opening_width))
        for name in self.finger_joint_names:
            joint = self.body.joints[name]
            if kinematics or max_speed_m_s is None:
                joint.set_position(0.5 * width, kinematics=kinematics)
            else:
                self.world.p.setJointMotorControl2(
                    joint.body_uid,
                    joint.joint_index,
                    _position_control_type(),
                    targetPosition=0.5 * width,
                    force=joint.effort if force_n is None else 0.5 * float(force_n),
                    maxVelocity=max(1e-6, 0.5 * float(max_speed_m_s)),
                )

    def _disable_base_collisions(self) -> None:
        for body in self.world.bodies.values():
            if body is self.body:
                continue
            self.world.p.setCollisionFilterPair(self.body.uid, body.uid, -1, -1, 0)

    def is_object_hand_contact(self, contact: Any) -> bool:
        names = {
            getattr(contact.bodyA, "name", ""),
            getattr(contact.bodyB, "name", ""),
        }
        return self.body.name in names and not (names & {"plane", "box"})

    def contact_records(self, phase: str, time_s: float) -> list[ContactRecord]:
        records: list[ContactRecord] = []
        for point in self._hand_contact_points():
            robot_is_a = int(point[1]) == self.body.uid
            object_uid = int(point[2] if robot_is_a else point[1])
            object_body = self.world.bodies.get(object_uid)
            robot_link_index = int(point[3] if robot_is_a else point[4])
            object_link_index = int(point[4] if robot_is_a else point[3])
            object_point = np.asarray(point[6] if robot_is_a else point[5], dtype=np.float32)
            gripper_point = np.asarray(point[5] if robot_is_a else point[6], dtype=np.float32)
            normal = np.asarray(point[7], dtype=np.float32)
            if not robot_is_a:
                normal = -normal
            records.append(
                ContactRecord(
                    time_s=float(time_s),
                    object_point_world=object_point,
                    gripper_point_world=gripper_point,
                    normal_world=normal,
                    force_n=float(point[9]),
                    object_link_name=(
                        getattr(object_body, "name", None)
                        if object_link_index < 0
                        else _link_name(object_body, object_link_index)
                    ),
                    gripper_link_name=_link_name(self.body, robot_link_index),
                    phase=phase,
                    metadata={"depth": float(point[8])},
                )
            )
        return records

    def _hand_contact_points(self) -> list[Any]:
        setup_names = {"plane", "box"}
        points: list[Any] = []
        for point in self.world.p.getContactPoints(bodyA=self.body.uid):
            robot_is_a = int(point[1]) == self.body.uid
            robot_link_index = int(point[3] if robot_is_a else point[4])
            other_uid = int(point[2] if robot_is_a else point[1])
            other_body = self.world.bodies.get(other_uid)
            if other_body is None or other_body is self.body:
                continue
            if getattr(other_body, "name", "") in setup_names:
                continue
            if robot_link_index not in self._hand_link_indices:
                continue
            points.append(point)
        return points


class FullArmShadowHandRobot:
    """Panda arm + Shadow Hand wrapper using VGN grasp poses as arm targets.

    VGN still proposes parallel-jaw gripper actions. This wrapper does not
    execute finger closing; it only records the virtual gripper width so the
    width drop can be used as a downstream hand-controller trigger.
    """

    def __init__(self, world: Any) -> None:
        self.world = world
        self.urdf_path = PANDA_SHADOW_HAND_URDF
        self.max_opening_width = 0.08
        self.finger_depth = 0.05
        self.T_body_tcp = _identity_transform()
        self.T_tcp_body = _identity_transform()
        self.body: Any | None = None
        self.arm_joint_names = PANDA_ARM_JOINT_NAMES
        self.control_joint_names: tuple[str, ...] = PANDA_ARM_JOINT_NAMES
        self.tcp_link_name = "panda_shadow_tcp"
        self._tcp_link_index = -1
        self._virtual_width = self.max_opening_width
        self._hand_link_indices: set[int] = set()
        self.virtual_tcp_T_hand_tcp = _transform_from_xyz_rpy(
            PANDA_SHADOW_VIRTUAL_TCP_T_HAND_TCP_XYZ,
            PANDA_SHADOW_VIRTUAL_TCP_T_HAND_TCP_RPY,
        )

    def reset(self, T_world_tcp: Any) -> None:
        base_pose = _panda_full_arm_base_pose()
        self.body = _load_fixed_base_urdf(self.world, self.urdf_path, base_pose)
        self._tcp_link_index = self.body.links[self.tcp_link_name].link_index
        self.control_joint_names = self._control_joint_names()
        self._hand_link_indices = {
            link.link_index
            for name, link in self.body.links.items()
            if str(name).startswith("shadow_")
        }
        self._disable_base_collisions()
        self._set_default_arm_pose()
        self._set_default_hand_pose()
        self._color_contact_regions()
        self._set_finger_width(self.max_opening_width, kinematics=True)
        self.update_tcp_constraint(T_world_tcp, kinematics=True)

    def update_tcp_constraint(self, T_world_tcp: Any, *, kinematics: bool = False) -> None:
        positions = self._ik(T_world_tcp * self.virtual_tcp_T_hand_tcp)
        self._set_arm_positions(positions, kinematics=kinematics)

    def detect_contact(self, threshold: float = 5.0) -> bool:
        return bool(self._hand_contact_points())

    def check_success(self) -> bool:
        return False

    def read(self) -> float:
        return float(self._virtual_width)

    def get_tcp_pose(self) -> Any:
        from vgn.utils.transform import Rotation, Transform

        link_state = self.world.p.getLinkState(self.body.uid, self._tcp_link_index)
        return Transform(
            Rotation.from_quat(link_state[1]),
            np.asarray(link_state[0], dtype=np.float64),
        )

    def get_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        positions = []
        velocities = []
        for name in self.control_joint_names:
            joint = self.body.joints[name]
            state = self.world.p.getJointState(joint.body_uid, joint.joint_index)
            positions.append(float(state[0]))
            velocities.append(float(state[1]))
        return (
            np.asarray(positions, dtype=np.float32),
            np.asarray(velocities, dtype=np.float32),
        )

    def _control_joint_names(self) -> tuple[str, ...]:
        names = []
        for name, joint in self.body.joints.items():
            if name in self.arm_joint_names or str(name).startswith("shadow_"):
                if int(getattr(joint, "joint_type", -1)) != 4:
                    names.append(str(name))
        return tuple(names)

    def _ik(self, T_world_tcp: Any) -> np.ndarray:
        current = np.asarray(
            [self.body.joints[name].get_position() for name in self.arm_joint_names],
            dtype=np.float64,
        )
        lower = np.asarray(
            [self.body.joints[name].lower_limit for name in self.arm_joint_names],
            dtype=np.float64,
        )
        upper = np.asarray(
            [self.body.joints[name].upper_limit for name in self.arm_joint_names],
            dtype=np.float64,
        )
        lower = np.where(np.isfinite(lower), lower, -np.pi)
        upper = np.where(np.isfinite(upper), upper, np.pi)
        ranges = np.maximum(upper - lower, 1e-3)
        result = self.world.p.calculateInverseKinematics(
            self.body.uid,
            self._tcp_link_index,
            targetPosition=np.asarray(T_world_tcp.translation, dtype=np.float64),
            targetOrientation=T_world_tcp.rotation.as_quat(),
            lowerLimits=lower.tolist(),
            upperLimits=upper.tolist(),
            jointRanges=ranges.tolist(),
            restPoses=current.tolist(),
            maxNumIterations=120,
            residualThreshold=1e-4,
        )
        return np.asarray(result[: len(self.arm_joint_names)], dtype=np.float64)

    def _set_default_arm_pose(self) -> None:
        defaults = {
            "panda_joint1": 0.0,
            "panda_joint2": -0.785,
            "panda_joint3": 0.0,
            "panda_joint4": -2.356,
            "panda_joint5": 0.0,
            "panda_joint6": 1.571,
            "panda_joint7": 0.785,
        }
        self._set_arm_positions(
            np.asarray([defaults[name] for name in self.arm_joint_names], dtype=np.float64),
            kinematics=True,
        )

    def _set_default_hand_pose(self) -> None:
        for name, joint in self.body.joints.items():
            if not str(name).startswith("shadow_"):
                continue
            if int(getattr(joint, "joint_type", -1)) == 4:
                continue
            lower = float(joint.lower_limit)
            upper = float(joint.upper_limit)
            position = float(SHADOW_HAND_DEFAULT_SLIGHT_CURL.get(str(name), 0.0))
            if np.isfinite(lower) and np.isfinite(upper):
                position = float(np.clip(position, lower, upper))
            joint.set_position(position, kinematics=True)

    def shadow_joint_names(self) -> tuple[str, ...]:
        return tuple(
            str(name)
            for name, joint in self.body.joints.items()
            if str(name).startswith("shadow_")
            and int(getattr(joint, "joint_type", -1)) != 4
        )

    def shadow_joint_positions(self) -> np.ndarray:
        return np.asarray(
            [self.body.joints[name].get_position() for name in self.shadow_joint_names()],
            dtype=np.float32,
        )

    def set_shadow_joint_positions(
        self,
        joint_names: Sequence[str],
        positions: np.ndarray,
        *,
        kinematics: bool,
    ) -> None:
        for name, position in zip(joint_names, np.asarray(positions).reshape(-1)):
            if name not in self.body.joints:
                continue
            self.body.joints[str(name)].set_position(float(position), kinematics=kinematics)

    def _set_arm_positions(self, positions: np.ndarray, *, kinematics: bool) -> None:
        for name, position in zip(self.arm_joint_names, positions):
            self.body.joints[name].set_position(float(position), kinematics=kinematics)

    def _set_finger_width(
        self,
        width: float,
        *,
        kinematics: bool,
        max_speed_m_s: float | None = None,
        force_n: float | None = None,
    ) -> None:
        self._virtual_width = float(np.clip(width, 0.0, self.max_opening_width))

    def _disable_base_collisions(self) -> None:
        for body in self.world.bodies.values():
            if body is self.body:
                continue
            self.world.p.setCollisionFilterPair(self.body.uid, body.uid, -1, -1, 0)

    def _color_contact_regions(self) -> None:
        for name, link in self.body.links.items():
            link_name = str(name)
            if not link_name.startswith("shadow_"):
                continue
            rgba = (
                SHADOW_PALMAR_CONTACT_RGBA
                if link_name == "shadow_palm" or _is_shadow_palmar_finger_link(link_name)
                else SHADOW_NON_PALMAR_CONTACT_RGBA
            )
            self.world.p.changeVisualShape(
                self.body.uid,
                int(link.link_index),
                rgbaColor=rgba,
            )

    def is_object_hand_contact(self, contact: Any) -> bool:
        if getattr(contact.bodyA, "uid", None) == self.body.uid:
            robot_link_index = int(contact.linkA.link_index)
            point_world = np.asarray(contact.point, dtype=np.float64)
            other_name = getattr(contact.bodyB, "name", "")
        elif getattr(contact.bodyB, "uid", None) == self.body.uid:
            robot_link_index = int(contact.linkB.link_index)
            point_world = np.asarray(contact.point, dtype=np.float64)
            other_name = getattr(contact.bodyA, "name", "")
        else:
            return False
        if other_name in {"plane", "box"}:
            return False
        if robot_link_index not in self._hand_link_indices:
            return False
        return self._is_palmar_contact(robot_link_index, point_world)

    def contact_records(self, phase: str, time_s: float) -> list[ContactRecord]:
        records: list[ContactRecord] = []
        for point in self._hand_contact_points():
            robot_is_a = int(point[1]) == self.body.uid
            object_uid = int(point[2] if robot_is_a else point[1])
            object_body = self.world.bodies.get(object_uid)
            robot_link_index = int(point[3] if robot_is_a else point[4])
            object_link_index = int(point[4] if robot_is_a else point[3])
            object_point = np.asarray(point[6] if robot_is_a else point[5], dtype=np.float32)
            hand_point = np.asarray(point[5] if robot_is_a else point[6], dtype=np.float32)
            normal = np.asarray(point[7], dtype=np.float32)
            if not robot_is_a:
                normal = -normal
            records.append(
                ContactRecord(
                    time_s=float(time_s),
                    object_point_world=object_point,
                    gripper_point_world=hand_point,
                    normal_world=normal,
                    force_n=float(point[9]),
                    object_link_name=(
                        getattr(object_body, "name", None)
                        if object_link_index < 0
                        else _link_name(object_body, object_link_index)
                    ),
                    gripper_link_name=_link_name(self.body, robot_link_index),
                    phase=phase,
                    metadata={"depth": float(point[8])},
                )
            )
        return records

    def _hand_contact_points(self) -> list[Any]:
        setup_names = {"plane", "box"}
        points: list[Any] = []
        for point in self.world.p.getContactPoints(bodyA=self.body.uid):
            robot_is_a = int(point[1]) == self.body.uid
            robot_link_index = int(point[3] if robot_is_a else point[4])
            other_uid = int(point[2] if robot_is_a else point[1])
            other_body = self.world.bodies.get(other_uid)
            hand_point = np.asarray(point[5] if robot_is_a else point[6], dtype=np.float64)
            if other_body is None or other_body is self.body:
                continue
            if getattr(other_body, "name", "") in setup_names:
                continue
            if robot_link_index not in self._hand_link_indices:
                continue
            if not self._is_palmar_contact(robot_link_index, hand_point):
                continue
            points.append(point)
        return points

    def _is_palmar_contact(self, link_index: int, point_world: np.ndarray) -> bool:
        link_name = _link_name(self.body, link_index)
        if link_name is None:
            return False
        local = _point_in_body_link_frame(self.world.p, self.body.uid, link_index, point_world)
        if link_name == "shadow_palm":
            x_min, x_max = SHADOW_PALM_CONTACT_X_BOUNDS_M
            z_min, z_max = SHADOW_PALM_CONTACT_Z_BOUNDS_M
            return (
                x_min <= float(local[0]) <= x_max
                and float(local[1]) <= SHADOW_PALMAR_CONTACT_LINK_Y_MAX_M
                and z_min <= float(local[2]) <= z_max
            )
        if not _is_shadow_palmar_finger_link(link_name):
            return False
        return float(local[1]) <= SHADOW_PALMAR_CONTACT_LINK_Y_MAX_M


def _retreat_pose(target: Any) -> Any:
    from vgn.utils.transform import Rotation, Transform

    approach = target.rotation.as_matrix()[:, 2]
    angle = np.arccos(np.clip(np.dot(approach, np.r_[0.0, 0.0, -1.0]), -1.0, 1.0))
    if angle > np.pi / 3.0:
        return Transform(Rotation.identity(), [0.0, 0.0, 0.1]) * target
    return target * Transform(Rotation.identity(), [0.0, 0.0, -0.1])


def _failure_reason(final_width: float, max_width: float, contacts: Sequence[ContactRecord]) -> str:
    if not contacts:
        return "no_contact"
    if final_width <= 0.1 * max_width:
        return "fully_closed_empty"
    return "slip_after_lift"


def _copy_transform(transform: Any) -> Any:
    return transform.__class__.from_matrix(transform.as_matrix())


def _identity_transform() -> Any:
    from vgn.utils.transform import Transform

    return Transform.identity()


def _transform_from_xyz_rpy(
    xyz: Sequence[float],
    rpy: Sequence[float],
) -> Any:
    from vgn.utils.transform import Rotation, Transform

    roll, pitch, yaw = [float(value) for value in rpy]
    return Transform(
        Rotation.from_euler("xyz", [roll, pitch, yaw]),
        np.asarray([float(value) for value in xyz], dtype=np.float64),
    )


def _panda_full_arm_base_pose() -> Any:
    from vgn.utils.transform import Rotation, Transform

    position = np.asarray(PANDA_FULL_ARM_BASE_POSITION_WORLD, dtype=np.float64)
    target = np.asarray(VGN_WORKSPACE_CENTER_WORLD, dtype=np.float64)
    direction = target[:2] - position[:2]
    yaw = 0.0 if np.linalg.norm(direction) <= 1e-9 else float(np.arctan2(direction[1], direction[0]))
    return Transform(
        Rotation.from_rotvec(yaw * np.asarray([0.0, 0.0, 1.0], dtype=np.float64)),
        position,
    )


def _load_fixed_base_urdf(world: Any, urdf_path: Path, pose: Any) -> Any:
    from vgn.utils.btsim import Body

    body_uid = world.p.loadURDF(
        str(urdf_path),
        pose.translation,
        pose.rotation.as_quat(),
        useFixedBase=True,
    )
    body = Body(world.p, body_uid)
    world.bodies[body.uid] = body
    return body


def _link_name(body: Any | None, link_index: int) -> str | None:
    if body is None:
        return None
    if link_index < 0:
        return getattr(body, "name", None)
    for name, link in getattr(body, "links", {}).items():
        if int(link.link_index) == int(link_index):
            return str(name)
    return None


def _point_in_body_link_frame(
    pybullet_client: Any,
    body_uid: int,
    link_index: int,
    point_world: np.ndarray,
) -> np.ndarray:
    point = np.asarray(point_world, dtype=np.float64)
    if int(link_index) < 0:
        position, orientation = pybullet_client.getBasePositionAndOrientation(body_uid)
    else:
        state = pybullet_client.getLinkState(body_uid, int(link_index))
        position, orientation = (state[4], state[5]) if len(state) >= 6 else (state[0], state[1])
    inv_position, inv_orientation = pybullet_client.invertTransform(position, orientation)
    local, _ = pybullet_client.multiplyTransforms(
        inv_position,
        inv_orientation,
        point.tolist(),
        [0.0, 0.0, 0.0, 1.0],
    )
    return np.asarray(local, dtype=np.float64)


def _is_shadow_palmar_finger_link(link_name: str) -> bool:
    if not str(link_name).startswith("shadow_"):
        return False
    if any(token in link_name for token in ("knuckle", "metacarpal", "base", "hub")):
        return False
    return str(link_name).endswith(SHADOW_PALMAR_CONTACT_FINGER_SUFFIXES)


def _robot_joint_state(gripper: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if hasattr(gripper, "get_joint_state"):
        return gripper.get_joint_state()
    return None


def _robot_joint_names(gripper: Any) -> tuple[str, ...]:
    names = getattr(gripper, "control_joint_names", None)
    if names:
        return tuple(str(name) for name in names)
    if hasattr(gripper, "joint1") and hasattr(gripper, "joint2"):
        return ("panda_finger_joint1", "panda_finger_joint2")
    return ()


def _gripper_tcp_pose(gripper: Any) -> Any:
    if hasattr(gripper, "get_tcp_pose"):
        return gripper.get_tcp_pose()
    return gripper.body.get_pose() * gripper.T_body_tcp


def _gripper_detect_contact(gripper: Any) -> bool:
    if hasattr(gripper, "detect_contact"):
        return bool(gripper.detect_contact())
    return False


def _gripper_check_success(gripper: Any) -> bool:
    if hasattr(gripper, "check_success"):
        return bool(gripper.check_success())
    contacts = gripper.world.get_contacts(gripper.body)
    return bool(contacts and _safe_gripper_width(gripper) > 0.1 * gripper.max_opening_width)


def _safe_gripper_width(gripper: Any) -> float:
    max_width = float(getattr(gripper, "max_opening_width", 0.08))
    try:
        width = float(gripper.read())
    except Exception:
        return max_width
    if not np.isfinite(width):
        return max_width
    return float(np.clip(width, 0.0, max_width))


def _set_gripper_width(
    gripper: Any,
    width_m: float,
    *,
    kinematics: bool = False,
    max_speed_m_s: float | None = None,
    force_n: float | None = None,
) -> None:
    if hasattr(gripper, "_set_finger_width"):
        gripper._set_finger_width(
            width_m,
            kinematics=kinematics,
            max_speed_m_s=max_speed_m_s,
            force_n=force_n,
        )
        return
    if kinematics or max_speed_m_s is None:
        gripper.joint1.set_position(0.5 * width_m, kinematics=kinematics)
        gripper.joint2.set_position(0.5 * width_m, kinematics=kinematics)
        return
    for joint in (gripper.joint1, gripper.joint2):
        gripper.world.p.setJointMotorControl2(
            joint.body_uid,
            joint.joint_index,
            _position_control_type(),
            targetPosition=0.5 * width_m,
            force=joint.effort if force_n is None else 0.5 * float(force_n),
            maxVelocity=max(1e-6, 0.5 * float(max_speed_m_s)),
        )


def _position_control_type() -> int:
    import pybullet

    return int(pybullet.POSITION_CONTROL)


def _tcp_T_wrist_camera() -> np.ndarray:
    # Default hand-eye guess until replaced by real wrist-camera calibration.
    # The virtual camera is offset from the TCP and looks toward the grasp region.
    eye_tcp = np.asarray([-0.14, 0.0, -0.12], dtype=np.float64)
    target_tcp = np.asarray([-0.02, 0.0, 0.08], dtype=np.float64)
    z_axis = target_tcp - eye_tcp
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    tcp_T_camera = np.eye(4, dtype=np.float64)
    tcp_T_camera[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    tcp_T_camera[:3, 3] = eye_tcp
    return tcp_T_camera


def _rgb_tuple(values: Sequence[int]) -> tuple[int, int, int]:
    if len(values) != 3:
        raise ValueError(f"background_rgb must have three channels, got {values}")
    rgb = tuple(int(value) for value in values)
    if any(value < 0 or value > 255 for value in rgb):
        raise ValueError(f"background_rgb values must be in [0, 255], got {values}")
    return rgb


@contextmanager
def pushd(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)
