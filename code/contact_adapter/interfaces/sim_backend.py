from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from contact_adapter.interfaces.policy import (
    CameraModel,
    FloatArray,
    GraspCandidate,
    GripperCommandWaypoint,
    GripperState,
    PointCloudObservation,
    PolicyObservation,
    PolicyPrediction,
    _array_to_list,
    _validate_points,
    _validate_transform,
    invert_transform,
    transform_points,
)


@dataclass(frozen=True)
class ObjectAsset:
    """Simulation object asset resolved from the prepared sim_assets manifest."""

    object_id: str
    asset_dir: Path
    urdf_path: Path
    canonical_mesh_path: Path | None = None
    scale: float = 1.0
    mass_kg: float | None = None
    static_friction: float | None = None
    dynamic_friction: float | None = None
    split: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scale <= 0.0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.mass_kg is not None and self.mass_kg <= 0.0:
            raise ValueError(f"mass_kg must be positive, got {self.mass_kg}")
        for name, value in (
            ("static_friction", self.static_friction),
            ("dynamic_friction", self.dynamic_friction),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "asset_dir": self.asset_dir.as_posix(),
            "urdf_path": self.urdf_path.as_posix(),
            "canonical_mesh_path": (
                self.canonical_mesh_path.as_posix()
                if self.canonical_mesh_path is not None
                else None
            ),
            "scale": float(self.scale),
            "mass_kg": self.mass_kg,
            "static_friction": self.static_friction,
            "dynamic_friction": self.dynamic_friction,
            "split": self.split,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class GripperAsset:
    """Parallel-jaw gripper asset and control metadata for Policy_A rollouts."""

    gripper_id: str
    urdf_path: Path
    wrist_link_name: str
    left_finger_link_names: tuple[str, ...] = field(default_factory=tuple)
    right_finger_link_names: tuple[str, ...] = field(default_factory=tuple)
    open_width_m: float = 0.08
    closed_width_m: float = 0.0
    max_width_m: float | None = None
    frame_convention: str = "x_forward_y_left_z_up"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.open_width_m < 0.0:
            raise ValueError(f"open_width_m must be non-negative, got {self.open_width_m}")
        if self.closed_width_m < 0.0:
            raise ValueError(
                f"closed_width_m must be non-negative, got {self.closed_width_m}"
            )
        if self.max_width_m is not None and self.max_width_m < 0.0:
            raise ValueError(f"max_width_m must be non-negative, got {self.max_width_m}")
        if self.max_width_m is not None and self.open_width_m > self.max_width_m:
            raise ValueError(
                "open_width_m cannot exceed max_width_m, "
                f"got {self.open_width_m} > {self.max_width_m}"
            )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "gripper_id": self.gripper_id,
            "urdf_path": self.urdf_path.as_posix(),
            "wrist_link_name": self.wrist_link_name,
            "left_finger_link_names": list(self.left_finger_link_names),
            "right_finger_link_names": list(self.right_finger_link_names),
            "open_width_m": float(self.open_width_m),
            "closed_width_m": float(self.closed_width_m),
            "max_width_m": self.max_width_m,
            "frame_convention": self.frame_convention,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CameraConfig:
    """Camera configuration used by a backend reset or render call."""

    camera_id: str
    world_T_camera: FloatArray
    intrinsics: FloatArray
    image_size: tuple[int, int]
    near_m: float = 0.01
    far_m: float = 2.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_transform(self.world_T_camera, "world_T_camera")
        intrinsics = np.asarray(self.intrinsics)
        if intrinsics.shape != (3, 3):
            raise ValueError(f"intrinsics must have shape (3, 3), got {intrinsics.shape}")
        height, width = self.image_size
        if height <= 0 or width <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}")
        if self.near_m <= 0.0 or self.far_m <= self.near_m:
            raise ValueError(
                f"expected 0 < near_m < far_m, got near={self.near_m}, far={self.far_m}"
            )

    def to_camera_model(self) -> CameraModel:
        return CameraModel(
            camera_id=self.camera_id,
            world_T_camera=self.world_T_camera,
            intrinsics=self.intrinsics,
            image_size=self.image_size,
            metadata=self.metadata,
        )

    def to_metadata(self) -> dict[str, Any]:
        metadata = self.to_camera_model().to_metadata()
        metadata.update({"near_m": float(self.near_m), "far_m": float(self.far_m)})
        return metadata


@dataclass(frozen=True)
class RolloutRecordingConfig:
    """What the simulator should record during one rollout."""

    camera_fps_hz: float = 5.0
    robot_state_hz: float = 20.0
    record_rgb: bool = True
    record_depth: bool = True
    record_segmentation: bool = False
    record_contacts: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.camera_fps_hz <= 0.0:
            raise ValueError(f"camera_fps_hz must be positive, got {self.camera_fps_hz}")
        if self.robot_state_hz <= 0.0:
            raise ValueError(f"robot_state_hz must be positive, got {self.robot_state_hz}")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "camera_fps_hz": float(self.camera_fps_hz),
            "robot_state_hz": float(self.robot_state_hz),
            "record_rgb": bool(self.record_rgb),
            "record_depth": bool(self.record_depth),
            "record_segmentation": bool(self.record_segmentation),
            "record_contacts": bool(self.record_contacts),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BackendResetConfig:
    """Complete reset request for one simulation rollout."""

    object_asset: ObjectAsset
    gripper_asset: GripperAsset
    camera: CameraConfig
    seed: int
    recording: RolloutRecordingConfig = field(default_factory=RolloutRecordingConfig)
    world_T_object: FloatArray | None = None
    world_T_gripper_initial: FloatArray | None = None
    table_height_m: float | None = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.world_T_object is not None:
            _validate_transform(self.world_T_object, "world_T_object")
        if self.world_T_gripper_initial is not None:
            _validate_transform(self.world_T_gripper_initial, "world_T_gripper_initial")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "object_asset": self.object_asset.to_metadata(),
            "gripper_asset": self.gripper_asset.to_metadata(),
            "camera": self.camera.to_metadata(),
            "seed": int(self.seed),
            "recording": self.recording.to_metadata(),
            "world_T_object": _array_to_list(self.world_T_object),
            "world_T_gripper_initial": _array_to_list(self.world_T_gripper_initial),
            "table_height_m": self.table_height_m,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RenderedObservation:
    """Pre-contact observation rendered by the simulator backend."""

    sample_id: str
    point_cloud: PointCloudObservation
    gripper_state: GripperState
    object_id: str
    world_T_object: FloatArray | None = None
    rgb: np.ndarray | None = None
    depth_m: FloatArray | None = None
    segmentation: np.ndarray | None = None
    timestamp_s: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.world_T_object is not None:
            _validate_transform(self.world_T_object, "world_T_object")
        if self.depth_m is not None:
            depth = np.asarray(self.depth_m)
            if depth.ndim != 2:
                raise ValueError(f"depth_m must be 2-D, got {depth.shape}")
            if not np.all(np.isfinite(depth)):
                raise ValueError("depth_m contains non-finite values")
        if self.rgb is not None:
            rgb = np.asarray(self.rgb)
            if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
                raise ValueError(f"rgb must have shape (H, W, 3/4), got {rgb.shape}")
        if self.segmentation is not None:
            segmentation = np.asarray(self.segmentation)
            if segmentation.ndim != 2:
                raise ValueError(f"segmentation must be 2-D, got {segmentation.shape}")

    def to_policy_observation(self) -> PolicyObservation:
        return PolicyObservation(
            sample_id=self.sample_id,
            point_cloud=self.point_cloud,
            gripper_state=self.gripper_state,
            object_id=self.object_id,
            timestamp_s=self.timestamp_s,
            metadata=self.metadata,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "object_id": self.object_id,
            "world_T_object": _array_to_list(self.world_T_object),
            "point_cloud": self.point_cloud.to_metadata(),
            "gripper_state": self.gripper_state.to_metadata(),
            "has_rgb": self.rgb is not None,
            "has_depth_m": self.depth_m is not None,
            "has_segmentation": self.segmentation is not None,
            "timestamp_s": self.timestamp_s,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CameraTrajectory:
    """Low-rate camera frames recorded during a rollout."""

    timestamps_s: FloatArray
    rgb: np.ndarray | None = None
    depth_m: FloatArray | None = None
    segmentation: np.ndarray | None = None
    camera: CameraModel | None = None
    rgb_by_camera: Mapping[str, np.ndarray] = field(default_factory=dict)
    depth_m_by_camera: Mapping[str, FloatArray] = field(default_factory=dict)
    segmentation_by_camera: Mapping[str, np.ndarray] = field(default_factory=dict)
    world_T_camera_by_camera: Mapping[str, FloatArray] = field(default_factory=dict)
    camera_models: Mapping[str, CameraModel] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timestamps = _validate_timestamps(self.timestamps_s, "timestamps_s")
        num_frames = timestamps.shape[0]
        if self.rgb is not None:
            rgb = np.asarray(self.rgb)
            if rgb.ndim != 4 or rgb.shape[0] != num_frames or rgb.shape[-1] not in (3, 4):
                raise ValueError(
                    "rgb must have shape (T, H, W, 3/4), "
                    f"got {rgb.shape} for T={num_frames}"
                )
        if self.depth_m is not None:
            depth = np.asarray(self.depth_m)
            if depth.ndim != 3 or depth.shape[0] != num_frames:
                raise ValueError(
                    f"depth_m must have shape (T, H, W), got {depth.shape}"
                )
            if not np.all(np.isfinite(depth)):
                raise ValueError("depth_m contains non-finite values")
        if self.segmentation is not None:
            segmentation = np.asarray(self.segmentation)
            if segmentation.ndim != 3 or segmentation.shape[0] != num_frames:
                raise ValueError(
                    "segmentation must have shape (T, H, W), "
                    f"got {segmentation.shape}"
                )
        for camera_id, rgb in self.rgb_by_camera.items():
            _validate_camera_id(camera_id)
            rgb_array = np.asarray(rgb)
            if (
                rgb_array.ndim != 4
                or rgb_array.shape[0] != num_frames
                or rgb_array.shape[-1] not in (3, 4)
            ):
                raise ValueError(
                    f"rgb_by_camera[{camera_id}] must have shape (T, H, W, 3/4), "
                    f"got {rgb_array.shape} for T={num_frames}"
                )
        for camera_id, depth in self.depth_m_by_camera.items():
            _validate_camera_id(camera_id)
            depth_array = np.asarray(depth)
            if depth_array.ndim != 3 or depth_array.shape[0] != num_frames:
                raise ValueError(
                    f"depth_m_by_camera[{camera_id}] must have shape (T, H, W), "
                    f"got {depth_array.shape}"
                )
            if not np.all(np.isfinite(depth_array)):
                raise ValueError(f"depth_m_by_camera[{camera_id}] contains non-finite values")
        for camera_id, segmentation in self.segmentation_by_camera.items():
            _validate_camera_id(camera_id)
            segmentation_array = np.asarray(segmentation)
            if segmentation_array.ndim != 3 or segmentation_array.shape[0] != num_frames:
                raise ValueError(
                    f"segmentation_by_camera[{camera_id}] must have shape (T, H, W), "
                    f"got {segmentation_array.shape}"
                )
        for camera_id, poses in self.world_T_camera_by_camera.items():
            _validate_camera_id(camera_id)
            pose_array = np.asarray(poses)
            if pose_array.shape != (num_frames, 4, 4):
                raise ValueError(
                    f"world_T_camera_by_camera[{camera_id}] must have shape (T, 4, 4), "
                    f"got {pose_array.shape} for T={num_frames}"
                )
            for index, pose in enumerate(pose_array):
                _validate_transform(pose, f"world_T_camera_by_camera[{camera_id}][{index}]")

    def to_array_payload(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {
            "camera_timestamp_s": np.asarray(self.timestamps_s, dtype=np.float32),
        }
        if self.rgb is not None:
            arrays["camera_rgb"] = np.asarray(self.rgb, dtype=np.uint8)
        if self.depth_m is not None:
            arrays["camera_depth_m"] = np.asarray(self.depth_m, dtype=np.float32)
        if self.segmentation is not None:
            arrays["camera_segmentation"] = np.asarray(self.segmentation)
        for camera_id, rgb in self.rgb_by_camera.items():
            safe_id = _validate_camera_id(camera_id)
            arrays[f"camera_{safe_id}_rgb"] = np.asarray(rgb, dtype=np.uint8)
        for camera_id, depth in self.depth_m_by_camera.items():
            safe_id = _validate_camera_id(camera_id)
            arrays[f"camera_{safe_id}_depth_m"] = np.asarray(depth, dtype=np.float32)
        for camera_id, segmentation in self.segmentation_by_camera.items():
            safe_id = _validate_camera_id(camera_id)
            arrays[f"camera_{safe_id}_segmentation"] = np.asarray(segmentation)
        for camera_id, poses in self.world_T_camera_by_camera.items():
            safe_id = _validate_camera_id(camera_id)
            arrays[f"camera_{safe_id}_world_T_camera"] = np.asarray(poses, dtype=np.float32)
        return arrays

    def to_metadata(self) -> dict[str, Any]:
        timestamps = np.asarray(self.timestamps_s)
        camera_models = {
            camera_id: camera.to_metadata()
            for camera_id, camera in self.camera_models.items()
        }
        return {
            "num_frames": int(timestamps.shape[0]),
            "has_rgb": self.rgb is not None,
            "has_depth_m": self.depth_m is not None,
            "has_segmentation": self.segmentation is not None,
            "camera": self.camera.to_metadata() if self.camera is not None else None,
            "camera_ids": sorted(
                set(self.rgb_by_camera)
                | set(self.depth_m_by_camera)
                | set(self.segmentation_by_camera)
                | set(self.world_T_camera_by_camera)
            ),
            "cameras": camera_models,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RobotStateTrajectory:
    """Low-rate robot/gripper state recorded during a rollout."""

    timestamps_s: FloatArray
    world_T_gripper: FloatArray
    gripper_width_m: FloatArray
    joint_positions: FloatArray | None = None
    joint_velocities: FloatArray | None = None
    phase_ids: np.ndarray | None = None
    phase_names: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timestamps = _validate_timestamps(self.timestamps_s, "timestamps_s")
        num_states = timestamps.shape[0]
        poses = np.asarray(self.world_T_gripper)
        if poses.shape != (num_states, 4, 4):
            raise ValueError(
                "world_T_gripper must have shape (R, 4, 4), "
                f"got {poses.shape} for R={num_states}"
            )
        for index, pose in enumerate(poses):
            _validate_transform(pose, f"world_T_gripper[{index}]")
        widths = np.asarray(self.gripper_width_m)
        if widths.shape != (num_states,):
            raise ValueError(
                f"gripper_width_m must have shape ({num_states},), got {widths.shape}"
            )
        if not np.all(np.isfinite(widths)) or np.any(widths < 0.0):
            raise ValueError("gripper_width_m must be finite and non-negative")
        if self.joint_positions is not None:
            _validate_state_matrix(self.joint_positions, "joint_positions", num_states)
        if self.joint_velocities is not None:
            _validate_state_matrix(self.joint_velocities, "joint_velocities", num_states)
        if self.phase_ids is not None:
            phase_ids = np.asarray(self.phase_ids)
            if phase_ids.shape != (num_states,):
                raise ValueError(
                    f"phase_ids must have shape ({num_states},), got {phase_ids.shape}"
                )
            if np.any(phase_ids < -1):
                raise ValueError("phase_ids must be -1 for unknown or non-negative")
            if self.phase_names and np.any(phase_ids >= len(self.phase_names)):
                raise ValueError("phase_ids refer to missing phase_names entries")

    def to_array_payload(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {
            "robot_timestamp_s": np.asarray(self.timestamps_s, dtype=np.float32),
            "robot_world_T_gripper": np.asarray(self.world_T_gripper, dtype=np.float32),
            "robot_gripper_width_m": np.asarray(self.gripper_width_m, dtype=np.float32),
        }
        if self.joint_positions is not None:
            arrays["robot_joint_positions"] = np.asarray(
                self.joint_positions,
                dtype=np.float32,
            )
        if self.joint_velocities is not None:
            arrays["robot_joint_velocities"] = np.asarray(
                self.joint_velocities,
                dtype=np.float32,
            )
        if self.phase_ids is not None:
            arrays["robot_phase_id"] = np.asarray(self.phase_ids, dtype=np.int32)
        return arrays

    def to_metadata(self) -> dict[str, Any]:
        timestamps = np.asarray(self.timestamps_s)
        return {
            "num_states": int(timestamps.shape[0]),
            "has_joint_positions": self.joint_positions is not None,
            "has_joint_velocities": self.joint_velocities is not None,
            "has_phase_ids": self.phase_ids is not None,
            "phase_names": list(self.phase_names),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ContactRecord:
    """One simulator contact sample between gripper and object."""

    time_s: float
    object_point_world: FloatArray
    gripper_point_world: FloatArray | None = None
    normal_world: FloatArray | None = None
    force_n: float | None = None
    object_link_name: str | None = None
    gripper_link_name: str | None = None
    phase: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.time_s < 0.0:
            raise ValueError(f"time_s must be non-negative, got {self.time_s}")
        _validate_vector3(self.object_point_world, "object_point_world")
        if self.gripper_point_world is not None:
            _validate_vector3(self.gripper_point_world, "gripper_point_world")
        if self.normal_world is not None:
            _validate_vector3(self.normal_world, "normal_world")
        if self.force_n is not None and self.force_n < 0.0:
            raise ValueError(f"force_n must be non-negative, got {self.force_n}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": float(self.time_s),
            "object_point_world": _array_to_list(self.object_point_world),
            "gripper_point_world": _array_to_list(self.gripper_point_world),
            "normal_world": _array_to_list(self.normal_world),
            "force_n": self.force_n,
            "object_link_name": self.object_link_name,
            "gripper_link_name": self.gripper_link_name,
            "phase": self.phase,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ContactProjection:
    """Object-side contacts projected onto the saved partial point cloud."""

    contact_heatmap_partial: FloatArray
    contact_binary_partial: np.ndarray
    contact_force_partial: FloatArray | None = None
    nearest_point_indices: np.ndarray | None = None
    projection_threshold_m: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        heatmap = np.asarray(self.contact_heatmap_partial)
        if heatmap.ndim != 1:
            raise ValueError(
                "contact_heatmap_partial must be 1-D, "
                f"got {heatmap.shape}"
            )
        binary = np.asarray(self.contact_binary_partial)
        if binary.shape != heatmap.shape:
            raise ValueError(
                "contact_binary_partial must match contact_heatmap_partial, "
                f"got {binary.shape} vs {heatmap.shape}"
            )
        if self.contact_force_partial is not None:
            force = np.asarray(self.contact_force_partial)
            if force.shape != heatmap.shape:
                raise ValueError(
                    "contact_force_partial must match contact_heatmap_partial, "
                    f"got {force.shape} vs {heatmap.shape}"
                )
        if self.nearest_point_indices is not None:
            indices = np.asarray(self.nearest_point_indices)
            if indices.ndim != 1:
                raise ValueError(f"nearest_point_indices must be 1-D, got {indices.shape}")
        if self.projection_threshold_m is not None and self.projection_threshold_m < 0.0:
            raise ValueError(
                "projection_threshold_m must be non-negative, "
                f"got {self.projection_threshold_m}"
            )

    def to_array_payload(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {
            "gripper_contact_heatmap_partial": np.asarray(
                self.contact_heatmap_partial, dtype=np.float32
            ),
            "gripper_contact_binary_partial": np.asarray(
                self.contact_binary_partial, dtype=bool
            ),
        }
        if self.contact_force_partial is not None:
            arrays["gripper_contact_force_partial"] = np.asarray(
                self.contact_force_partial, dtype=np.float32
            )
        if self.nearest_point_indices is not None:
            arrays["contact_nearest_point_indices"] = np.asarray(
                self.nearest_point_indices, dtype=np.int64
            )
        return arrays

    def to_metadata(self) -> dict[str, Any]:
        return {
            "num_partial_points": int(np.asarray(self.contact_heatmap_partial).shape[0]),
            "num_contact_points": int(np.asarray(self.contact_binary_partial).sum()),
            "projection_threshold_m": self.projection_threshold_m,
            "has_force": self.contact_force_partial is not None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RolloutMetrics:
    """Backend-independent metrics from one executed gripper candidate."""

    success: bool
    lift_height_m: float | None = None
    object_displacement_m: float | None = None
    contact_count: int = 0
    max_contact_force_n: float | None = None
    candidate_rank: int | None = None
    failure_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("lift_height_m", self.lift_height_m),
            ("object_displacement_m", self.object_displacement_m),
            ("max_contact_force_n", self.max_contact_force_n),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if self.contact_count < 0:
            raise ValueError(f"contact_count must be non-negative, got {self.contact_count}")
        if self.candidate_rank is not None and self.candidate_rank < 0:
            raise ValueError(f"candidate_rank must be non-negative, got {self.candidate_rank}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "lift_height_m": self.lift_height_m,
            "object_displacement_m": self.object_displacement_m,
            "contact_count": int(self.contact_count),
            "max_contact_force_n": self.max_contact_force_n,
            "candidate_rank": self.candidate_rank,
            "failure_reason": self.failure_reason,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RolloutResult:
    """Result of executing one selected gripper candidate in simulation."""

    sample_id: str
    reset_config: BackendResetConfig
    observation: RenderedObservation
    policy_prediction: PolicyPrediction
    selected_candidate: GraspCandidate | None
    command_waypoints: Sequence[GripperCommandWaypoint]
    contacts: Sequence[ContactRecord]
    metrics: RolloutMetrics
    camera_trajectory: CameraTrajectory | None = None
    robot_trajectory: RobotStateTrajectory | None = None
    contact_projection: ContactProjection | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.selected_candidate is None and self.policy_prediction.selected_candidate is not None:
            raise ValueError(
                "selected_candidate is None but policy_prediction has a selected candidate"
            )

    def to_episode_metadata(self) -> dict[str, Any]:
        selected = (
            self.selected_candidate.to_action_dict()
            if self.selected_candidate is not None
            else None
        )
        return {
            "sample_id": self.sample_id,
            "success": bool(self.metrics.success),
            "object_id": self.observation.object_id,
            "object_asset": self.reset_config.object_asset.to_metadata(),
            "policy_A_id": self.policy_prediction.policy_id,
            "selected_candidate_rank": (
                self.selected_candidate.rank if self.selected_candidate is not None else None
            ),
            "selected_candidate": selected,
            "observation": self.observation.to_metadata(),
            "policy_prediction": self.policy_prediction.to_metadata(),
            "command_waypoints": [
                waypoint.to_dict() for waypoint in self.command_waypoints
            ],
            "contacts": _contact_summary(self.contacts),
            "metrics": self.metrics.to_dict(),
            "camera_trajectory": (
                self.camera_trajectory.to_metadata()
                if self.camera_trajectory is not None
                else None
            ),
            "robot_trajectory": (
                self.robot_trajectory.to_metadata()
                if self.robot_trajectory is not None
                else None
            ),
            "contact_projection": (
                self.contact_projection.to_metadata()
                if self.contact_projection is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }


class SimBackendInterface(Protocol):
    """Simulator contract used by automated Policy_A data collection."""

    @property
    def backend_id(self) -> str:
        """Stable backend identifier including simulator and wrapper version."""

    def reset(self, config: BackendResetConfig) -> None:
        """Reset the simulator for one rollout."""

    def render_observation(self, *, sample_id: str) -> RenderedObservation:
        """Render the pre-contact observation consumed by Policy_A."""

    def execute_gripper_candidate(
        self,
        candidate: GraspCandidate,
        *,
        command_waypoints: Sequence[GripperCommandWaypoint] = (),
    ) -> RolloutMetrics:
        """Execute a candidate and return backend-independent metrics."""

    def collect_contacts(self) -> Sequence[ContactRecord]:
        """Return object-side gripper contacts from the most recent execution."""

    def collect_camera_trajectory(self) -> CameraTrajectory | None:
        """Return low-rate camera frames from the most recent execution."""

    def collect_robot_trajectory(self) -> RobotStateTrajectory | None:
        """Return robot/gripper states from the most recent execution."""

    def close(self) -> None:
        """Release simulator resources. Lightweight backends may no-op."""


def build_policy_observation(rendered: RenderedObservation) -> PolicyObservation:
    return rendered.to_policy_observation()


def crop_points_around_gripper(
    point_cloud: PointCloudObservation,
    *,
    world_T_gripper: FloatArray,
    crop_radius_m: float,
) -> PointCloudObservation:
    """Crop a world-frame point cloud and express it in the gripper frame."""

    if crop_radius_m <= 0.0:
        raise ValueError(f"crop_radius_m must be positive, got {crop_radius_m}")
    _validate_transform(world_T_gripper, "world_T_gripper")

    points_world = point_cloud.points_world
    gripper_origin_world = np.asarray(world_T_gripper, dtype=np.float64)[:3, 3]
    distances = np.linalg.norm(points_world - gripper_origin_world[None, :], axis=1)
    mask = distances <= float(crop_radius_m)
    world_T_gripper_inv = invert_transform(world_T_gripper)
    points_gripper = transform_points(world_T_gripper_inv, points_world[mask])

    colors = None if point_cloud.colors is None else np.asarray(point_cloud.colors)[mask]
    normals = None
    if point_cloud.normals is not None:
        source_R_world = np.asarray(point_cloud.world_T_frame, dtype=np.float64)[:3, :3]
        world_R_gripper = np.asarray(world_T_gripper_inv, dtype=np.float64)[:3, :3]
        normals_world = np.asarray(point_cloud.normals, dtype=np.float64)[mask] @ source_R_world.T
        normals = normals_world @ world_R_gripper.T
    segmentation = (
        None
        if point_cloud.segmentation is None
        else np.asarray(point_cloud.segmentation)[mask]
    )

    return PointCloudObservation(
        points=points_gripper.astype(np.float32),
        frame_id="gripper",
        world_T_frame=world_T_gripper,
        colors=None if colors is None else np.asarray(colors),
        normals=None if normals is None else np.asarray(normals, dtype=np.float32),
        segmentation=segmentation,
        camera=point_cloud.camera,
        metadata={
            **dict(point_cloud.metadata),
            "crop_radius_m": float(crop_radius_m),
            "source_frame_id": point_cloud.frame_id,
            "source_num_points": int(np.asarray(point_cloud.points).shape[0]),
        },
    )


def project_contacts_to_partial_points(
    *,
    partial_points_world: FloatArray,
    contacts: Sequence[ContactRecord],
    projection_threshold_m: float,
    force_scale_n: float | None = None,
) -> ContactProjection:
    """Project simulator object-side contacts onto visible partial points."""

    _validate_points(partial_points_world, "partial_points_world")
    if projection_threshold_m < 0.0:
        raise ValueError(
            f"projection_threshold_m must be non-negative, got {projection_threshold_m}"
        )
    if force_scale_n is not None and force_scale_n <= 0.0:
        raise ValueError(f"force_scale_n must be positive, got {force_scale_n}")

    points = np.asarray(partial_points_world, dtype=np.float64)
    heatmap = np.zeros((points.shape[0],), dtype=np.float32)
    binary = np.zeros((points.shape[0],), dtype=bool)
    force = np.zeros((points.shape[0],), dtype=np.float32)
    nearest_indices: list[int] = []

    for contact in contacts:
        query = np.asarray(contact.object_point_world, dtype=np.float64)
        distances = np.linalg.norm(points - query[None, :], axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > projection_threshold_m:
            continue
        nearest_indices.append(nearest)
        binary[nearest] = True
        if contact.force_n is not None and force_scale_n is not None:
            value = min(float(contact.force_n) / force_scale_n, 1.0)
        else:
            value = 1.0
        heatmap[nearest] = max(float(heatmap[nearest]), value)
        if contact.force_n is not None:
            force[nearest] = max(float(force[nearest]), float(contact.force_n))

    return ContactProjection(
        contact_heatmap_partial=heatmap,
        contact_binary_partial=binary,
        contact_force_partial=force if any(c.force_n is not None for c in contacts) else None,
        nearest_point_indices=np.asarray(nearest_indices, dtype=np.int64),
        projection_threshold_m=float(projection_threshold_m),
        metadata={"num_input_contacts": len(contacts)},
    )


def _validate_vector3(vector: FloatArray, name: str) -> None:
    array = np.asarray(vector)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def _validate_timestamps(timestamps: FloatArray, name: str) -> np.ndarray:
    array = np.asarray(timestamps)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    if array.shape[0] > 1 and np.any(np.diff(array) < 0.0):
        raise ValueError(f"{name} must be non-decreasing")
    return array


def _validate_camera_id(camera_id: str) -> str:
    if not camera_id:
        raise ValueError("camera_id cannot be empty")
    if not camera_id.replace("_", "").isalnum():
        raise ValueError(
            f"camera_id must contain only letters, numbers, or underscores, got {camera_id}"
        )
    return camera_id


def _validate_state_matrix(array: FloatArray, name: str, num_states: int) -> None:
    value = np.asarray(array)
    if value.ndim != 2 or value.shape[0] != num_states:
        raise ValueError(
            f"{name} must have shape ({num_states}, J), got {value.shape}"
        )
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values")


def _contact_summary(contacts: Sequence[ContactRecord]) -> dict[str, Any]:
    phases = sorted({contact.phase for contact in contacts if contact.phase})
    forces = [float(contact.force_n) for contact in contacts if contact.force_n is not None]
    timestamps = [float(contact.time_s) for contact in contacts]
    return {
        "num_contacts": len(contacts),
        "phases": phases,
        "has_force": bool(forces),
        "max_force_n": max(forces) if forces else None,
        "first_timestamp_s": min(timestamps) if timestamps else None,
        "last_timestamp_s": max(timestamps) if timestamps else None,
        "storage": "arrays.npz",
    }
