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
        sim_gui: bool = False,
    ) -> None:
        self.vgn_repo = Path(vgn_repo).resolve()
        self.scene = scene
        self.object_set = object_set
        self.object_count = int(object_count)
        self.tsdf_view_count = int(tsdf_view_count)
        self.sim_gui = sim_gui
        self.sim: Any | None = None
        self.reset_config: BackendResetConfig | None = None
        self.observation: RenderedObservation | None = None
        self.tsdf: Any | None = None
        self.pc: Any | None = None
        self.contacts: list[ContactRecord] = []
        self.camera_samples: list[tuple[float, np.ndarray, np.ndarray]] = []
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
        self.camera_samples = []
        self.robot_samples = []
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
            self.sim.urdf_root = self.vgn_repo / "data" / "urdfs"
            self.sim.object_urdfs = [path.resolve() for path in self.sim.object_urdfs]
            self.sim.gripper.urdf_path = (
                self.vgn_repo / self.sim.gripper.urdf_path
            ).resolve()
            self.sim.reset(self.object_count)

    def render_observation(self, *, sample_id: str) -> RenderedObservation:
        sim = self._require_sim()
        tsdf, pc, integration_time_s = sim.acquire_tsdf(n=self.tsdf_view_count)
        self.tsdf = tsdf
        self.pc = pc

        points = np.asarray(pc.points, dtype=np.float32)
        camera_model = self._camera_model()
        rgb, depth = self._render_fixed_camera()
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
            rgb=rgb,
            depth_m=depth,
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

        sim.gripper.reset(pregrasp)
        self._sample("pregrasp")
        if sim.gripper.detect_contact():
            success = False
            final_width = sim.gripper.max_opening_width
            failure_reason = "pregrasp_collision"
        else:
            self._move_tcp(target, phase="approach", abort_on_contact=True)
            self._sample("approach")
            sim.gripper.move(0.0)
            self._step_for_duration(0.5, phase="close")
            self._move_tcp(retreat, phase="lift", abort_on_contact=False)
            self._sample("lift")
            success = bool(sim.check_success(sim.gripper))
            final_width = float(sim.gripper.read()) if success else sim.gripper.max_opening_width
            failure_reason = None if success else _failure_reason(final_width, sim.gripper.max_opening_width, self.contacts)

        contact_count = len(self.contacts)
        max_force = max((contact.force_n or 0.0 for contact in self.contacts), default=0.0)
        if hasattr(sim.gripper, "body"):
            sim.world.remove_body(sim.gripper.body)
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
            },
        )

    def collect_contacts(self) -> Sequence[ContactRecord]:
        return tuple(self.contacts)

    def collect_camera_trajectory(self) -> CameraTrajectory | None:
        if not self.camera_samples:
            return None
        timestamps = np.asarray([sample[0] for sample in self.camera_samples], dtype=np.float32)
        rgb = np.stack([sample[1] for sample in self.camera_samples], axis=0)
        depth = np.stack([sample[2] for sample in self.camera_samples], axis=0)
        return CameraTrajectory(
            timestamps_s=timestamps,
            rgb=rgb,
            depth_m=depth,
            camera=self._camera_model(),
            metadata={"backend_id": self.backend_id},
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
        return RolloutResult(
            sample_id=self.observation.sample_id,
            reset_config=self.reset_config,
            observation=self.observation,
            policy_prediction=policy_prediction,
            selected_candidate=selected_candidate,
            command_waypoints=command_waypoints,
            contacts=self.collect_contacts(),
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
        tcp = sim.gripper.body.get_pose() * sim.gripper.T_body_tcp
        diff = target.translation - tcp.translation
        distance = float(np.linalg.norm(diff))
        if distance <= 1e-9:
            return
        n_steps = max(1, int(distance / 0.002))
        step = diff / n_steps
        for _ in range(n_steps):
            tcp.translation += step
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

    def _sample(self, phase: str) -> None:
        sim = self._require_sim()
        t = float(sim.world.sim_time)
        recording = self._recording()
        if t - self._last_robot_time >= 1.0 / recording.robot_state_hz:
            if hasattr(sim.gripper, "body"):
                world_T_tcp = sim.gripper.body.get_pose() * sim.gripper.T_body_tcp
                self.robot_samples.append(
                    (t, np.asarray(world_T_tcp.as_matrix(), dtype=np.float32), float(sim.gripper.read()), phase)
                )
                self._last_robot_time = t
        if t - self._last_camera_time >= 1.0 / recording.camera_fps_hz:
            rgb, depth = self._render_fixed_camera()
            self.camera_samples.append((t, rgb, depth))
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

    def _render_fixed_camera(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self._require_sim()
        from vgn.perception import camera_on_sphere
        from vgn.utils.transform import Rotation, Transform

        origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, 0.0])
        extrinsic = camera_on_sphere(origin, 2.0 * sim.size, np.pi / 6.0, np.pi / 4.0)
        rgb, depth = sim.camera.render(extrinsic)
        return np.asarray(rgb, dtype=np.uint8), np.asarray(depth, dtype=np.float32)

    def _camera_model(self) -> CameraModel:
        sim = self._require_sim()
        return CameraModel(
            camera_id="vgn_fixed_debug_camera",
            world_T_camera=np.eye(4, dtype=np.float32),
            intrinsics=np.asarray(sim.camera.intrinsic.K, dtype=np.float32),
            image_size=(int(sim.camera.intrinsic.height), int(sim.camera.intrinsic.width)),
            metadata={"frame_id": "vgn_task"},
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


@contextmanager
def pushd(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)
