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


class VGNPyBulletBackend:
    """SimBackendInterface implementation backed by VGN's PyBullet simulator."""

    def __init__(
        self,
        *,
        vgn_repo: str | Path = "data/githubRepo/vgn",
        scene: str = "pile",
        object_set: str = "blocks",
        object_count: int = 1,
        tsdf_view_count: int = 6,
        camera_ids: Sequence[str] = DEFAULT_CAMERA_IDS,
        background_rgb: Sequence[int] = DEFAULT_BACKGROUND_RGB,
        sim_gui: bool = False,
    ) -> None:
        self.vgn_repo = Path(vgn_repo).resolve()
        self.scene = scene
        self.object_set = object_set
        self.object_count = int(object_count)
        self.tsdf_view_count = int(tsdf_view_count)
        self.camera_ids = tuple(camera_ids)
        self.background_rgb = _rgb_tuple(background_rgb)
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
        self.robot_samples: list[tuple[float, np.ndarray, float, str]] = []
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
        self.robot_samples = []
        self._commanded_world_T_tcp = None
        self._last_camera_time = -np.inf
        self._last_robot_time = -np.inf
        with pushd(self.vgn_repo):
            from vgn.simulation import ClutterRemovalSim

            self.sim = ClutterRemovalSim(
                self.scene,
                self.object_set,
                gui=self.sim_gui,
                seed=config.seed,
            )
            self._set_camera_intrinsics()
            self.sim.urdf_root = self.vgn_repo / "data" / "urdfs"
            self.sim.object_urdfs = [path.resolve() for path in self.sim.object_urdfs]
            self.sim.gripper.urdf_path = (
                self.vgn_repo / self.sim.gripper.urdf_path
            ).resolve()
            self.sim.reset(self.object_count)
            self._object_body_ids = self._current_object_body_ids()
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
            },
        )
        gripper_state = GripperState(
            gripper_id="vgn_panda_hand",
            world_T_gripper=np.eye(4, dtype=np.float32),
            width_m=float(sim.gripper.max_opening_width),
            max_width_m=float(sim.gripper.max_opening_width),
            phase="pre_policy",
        )
        self.observation = RenderedObservation(
            sample_id=sample_id,
            point_cloud=point_cloud,
            gripper_state=gripper_state,
            object_id=f"{self.object_set}:{self.scene}",
            timestamp_s=float(sim.world.sim_time),
            metadata={
                "backend_id": self.backend_id,
                "has_vgn_state": True,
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
        self.robot_samples = []
        self._last_camera_time = -np.inf
        self._last_robot_time = -np.inf

        from vgn.grasp import Label
        from vgn.utils.transform import Transform

        target = Transform.from_matrix(
            contact_adapter_pose_to_vgn_matrix(candidate.world_T_gripper)
        )
        pregrasp = target * Transform.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.05])
        retreat = _retreat_pose(target)

        self._commanded_world_T_tcp = _copy_transform(pregrasp)
        sim.gripper.reset(_copy_transform(pregrasp))
        self._sample("pregrasp")
        if sim.gripper.detect_contact():
            success = False
            final_width = sim.gripper.max_opening_width
            failure_reason = "pregrasp_collision"
        else:
            self._move_tcp(target, phase="approach", abort_on_contact=True)
            self._sample("approach")
            self._close_gripper(0.0, phase="close")
            self._move_tcp(retreat, phase="lift", abort_on_contact=False)
            self._sample("lift")
            success = bool(sim.check_success(sim.gripper))
            final_width = float(sim.gripper.read()) if success else sim.gripper.max_opening_width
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
        return CameraTrajectory(
            timestamps_s=timestamps,
            rgb_by_camera=rgb_by_camera,
            depth_m_by_camera=depth_by_camera,
            world_T_camera_by_camera=world_T_camera_by_camera,
            partial_points_world_by_camera=self.partial_points_world_by_camera,
            partial_colors_by_camera=self.partial_colors_by_camera,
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
            phase_ids=np.asarray([phase_to_id[sample[3]] for sample in self.robot_samples], dtype=np.int32),
            phase_names=phase_names,
            metadata={"backend_id": self.backend_id},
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
            if abort_on_contact and sim.gripper.detect_contact():
                return

    def _step_for_duration(self, duration_s: float, *, phase: str) -> None:
        sim = self._require_sim()
        steps = max(1, int(duration_s / sim.world.dt))
        for _ in range(steps):
            sim.world.step()
            self._sample(phase)

    def _close_gripper(self, width_m: float, *, phase: str) -> None:
        sim = self._require_sim()
        sim.gripper.joint1.set_position(0.5 * width_m)
        sim.gripper.joint2.set_position(0.5 * width_m)
        self._step_for_duration(0.5, phase=phase)

    def _sample(self, phase: str) -> None:
        sim = self._require_sim()
        t = float(sim.world.sim_time)
        recording = self._recording()
        if t - self._last_robot_time >= 1.0 / recording.robot_state_hz:
            if hasattr(sim.gripper, "body"):
                world_T_tcp = sim.gripper.body.get_pose() * sim.gripper.T_body_tcp
                self.robot_samples.append(
                    (
                        t,
                        np.asarray(world_T_tcp.as_matrix(), dtype=np.float32),
                        float(sim.gripper.read()),
                        phase,
                    )
                )
                self._last_robot_time = t
        if t - self._last_camera_time >= 1.0 / recording.camera_fps_hz:
            rgb_by_camera: dict[str, np.ndarray] = {}
            depth_by_camera: dict[str, np.ndarray] = {}
            pose_by_camera: dict[str, np.ndarray] = {}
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
            self.camera_samples.append((t, rgb_by_camera, depth_by_camera, pose_by_camera))
            self._last_camera_time = t
        if recording.record_contacts and hasattr(sim.gripper, "body"):
            self.contacts.extend(self._current_contacts(phase))

    def _current_contacts(self, phase: str) -> list[ContactRecord]:
        sim = self._require_sim()
        records: list[ContactRecord] = []
        for contact in sim.world.get_contacts(sim.gripper.body):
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

    def _camera_extrinsic(self, camera_id: str) -> Any:
        sim = self._require_sim()
        from vgn.perception import camera_on_sphere
        from vgn.utils.transform import Rotation, Transform

        if camera_id == "top":
            origin = Transform(
                Rotation.identity(),
                np.r_[sim.size / 2, sim.size / 2, 0.0],
            )
            return camera_on_sphere(origin, 2.0 * sim.size, np.pi / 6.0, np.pi / 4.0)
        if camera_id == "wrist":
            return self._wrist_camera_extrinsic_from_matrix(
                self._require_commanded_tcp().as_matrix()
            )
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
