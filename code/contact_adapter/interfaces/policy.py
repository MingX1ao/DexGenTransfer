from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class CameraModel:
    """Camera metadata used to interpret a partial point cloud."""

    camera_id: str
    world_T_camera: FloatArray
    intrinsics: FloatArray | None = None
    image_size: tuple[int, int] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_transform(self.world_T_camera, "world_T_camera")
        if self.intrinsics is not None:
            intrinsics = np.asarray(self.intrinsics)
            if intrinsics.shape != (3, 3):
                raise ValueError(f"intrinsics must have shape (3, 3), got {intrinsics.shape}")
        if self.image_size is not None:
            height, width = self.image_size
            if height <= 0 or width <= 0:
                raise ValueError(f"image_size must be positive, got {self.image_size}")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "world_T_camera": _array_to_list(self.world_T_camera),
            "intrinsics": _array_to_list(self.intrinsics),
            "image_size": list(self.image_size) if self.image_size is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PointCloudObservation:
    """Partial object/scene cloud observed before executing Policy_A.

    Frame convention:
    - `points` are expressed in `frame_id`.
    - `world_T_frame` maps points from `frame_id` into world coordinates.
    - Downstream rollout code should convert saved crops with
      `p_gripper = inv(world_T_gripper) @ p_world`.
    """

    points: FloatArray
    frame_id: str
    world_T_frame: FloatArray
    colors: FloatArray | None = None
    normals: FloatArray | None = None
    segmentation: NDArray[np.integer[Any]] | None = None
    camera: CameraModel | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_points(self.points, "points")
        _validate_transform(self.world_T_frame, "world_T_frame")
        n_points = int(np.asarray(self.points).shape[0])
        if self.colors is not None:
            _validate_point_features(self.colors, "colors", n_points, feature_dim=3)
        if self.normals is not None:
            _validate_point_features(self.normals, "normals", n_points, feature_dim=3)
        if self.segmentation is not None:
            segmentation = np.asarray(self.segmentation)
            if segmentation.shape != (n_points,):
                raise ValueError(
                    f"segmentation must have shape ({n_points},), got {segmentation.shape}"
                )

    @property
    def points_world(self) -> FloatArray:
        return transform_points(self.world_T_frame, self.points)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "world_T_frame": _array_to_list(self.world_T_frame),
            "num_points": int(np.asarray(self.points).shape[0]),
            "has_colors": self.colors is not None,
            "has_normals": self.normals is not None,
            "has_segmentation": self.segmentation is not None,
            "camera": self.camera.to_metadata() if self.camera is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class GripperState:
    """State/action context available before Policy_A proposes grasps."""

    gripper_id: str
    world_T_gripper: FloatArray | None = None
    width_m: float | None = None
    max_width_m: float | None = None
    joint_positions: FloatArray | None = None
    phase: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.world_T_gripper is not None:
            _validate_transform(self.world_T_gripper, "world_T_gripper")
        for name, value in (
            ("width_m", self.width_m),
            ("max_width_m", self.max_width_m),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if self.joint_positions is not None:
            joints = np.asarray(self.joint_positions)
            if joints.ndim != 1:
                raise ValueError(f"joint_positions must be 1-D, got {joints.shape}")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "gripper_id": self.gripper_id,
            "world_T_gripper": _array_to_list(self.world_T_gripper),
            "width_m": self.width_m,
            "max_width_m": self.max_width_m,
            "joint_positions": _array_to_list(self.joint_positions),
            "phase": self.phase,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PolicyObservation:
    """Input consumed by a gripper baseline such as AnyGrasp."""

    sample_id: str
    point_cloud: PointCloudObservation
    gripper_state: GripperState | None = None
    object_id: str | None = None
    scene_id: str | None = None
    timestamp_s: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "object_id": self.object_id,
            "scene_id": self.scene_id,
            "timestamp_s": self.timestamp_s,
            "point_cloud": self.point_cloud.to_metadata(),
            "gripper_state": (
                self.gripper_state.to_metadata() if self.gripper_state is not None else None
            ),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class GraspCandidate:
    """One gripper grasp proposed by Policy_A.

    `world_T_gripper` is the commanded gripper wrist pose at grasp time. The
    local gripper frame convention must be fixed by `gripper_frame_convention`.
    For the first AnyGrasp adapter, store the native AnyGrasp fields in
    `metadata` as well as this normalized representation.
    """

    world_T_gripper: FloatArray
    width_m: float
    score: float
    rank: int | None = None
    gripper_frame_convention: str = "x_forward_y_left_z_up"
    pregrasp_approach_m: float | None = None
    grasp_depth_m: float | None = None
    gripper_height_m: float | None = None
    source_frame_id: str | None = None
    source_T_gripper: FloatArray | None = None
    object_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_transform(self.world_T_gripper, "world_T_gripper")
        if self.source_T_gripper is not None:
            _validate_transform(self.source_T_gripper, "source_T_gripper")
        if self.width_m < 0.0:
            raise ValueError(f"width_m must be non-negative, got {self.width_m}")
        if self.rank is not None and self.rank < 0:
            raise ValueError(f"rank must be non-negative, got {self.rank}")
        for name, value in (
            ("pregrasp_approach_m", self.pregrasp_approach_m),
            ("grasp_depth_m", self.grasp_depth_m),
            ("gripper_height_m", self.gripper_height_m),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    @property
    def approach_axis_world(self) -> FloatArray:
        return np.asarray(self.world_T_gripper, dtype=np.float64)[:3, 0]

    @property
    def closing_axis_world(self) -> FloatArray:
        return np.asarray(self.world_T_gripper, dtype=np.float64)[:3, 1]

    def to_action_dict(self) -> dict[str, Any]:
        """Compact action fields suitable for LeRobot episode metadata."""

        return {
            "world_T_gripper": _array_to_list(self.world_T_gripper),
            "width_m": float(self.width_m),
            "score": float(self.score),
            "rank": self.rank,
            "gripper_frame_convention": self.gripper_frame_convention,
            "pregrasp_approach_m": self.pregrasp_approach_m,
            "grasp_depth_m": self.grasp_depth_m,
            "gripper_height_m": self.gripper_height_m,
            "source_frame_id": self.source_frame_id,
            "source_T_gripper": _array_to_list(self.source_T_gripper),
            "object_id": self.object_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class GripperCommandWaypoint:
    """Execution waypoint generated from a selected grasp candidate."""

    time_s: float
    world_T_gripper: FloatArray
    width_m: float
    phase: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.time_s < 0.0:
            raise ValueError(f"time_s must be non-negative, got {self.time_s}")
        _validate_transform(self.world_T_gripper, "world_T_gripper")
        if self.width_m < 0.0:
            raise ValueError(f"width_m must be non-negative, got {self.width_m}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": float(self.time_s),
            "world_T_gripper": _array_to_list(self.world_T_gripper),
            "width_m": float(self.width_m),
            "phase": self.phase,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PolicyPrediction:
    """Output returned by a Policy_A implementation."""

    policy_id: str
    candidates: Sequence[GraspCandidate]
    selected_index: int | None = None
    command_waypoints: Sequence[GripperCommandWaypoint] = field(default_factory=tuple)
    inference_time_s: float | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.selected_index is not None:
            if self.selected_index < 0 or self.selected_index >= len(self.candidates):
                raise ValueError(
                    "selected_index must refer to an existing candidate, "
                    f"got {self.selected_index} for {len(self.candidates)} candidates"
                )
        if self.inference_time_s is not None and self.inference_time_s < 0.0:
            raise ValueError(
                f"inference_time_s must be non-negative, got {self.inference_time_s}"
            )

    @property
    def selected_candidate(self) -> GraspCandidate | None:
        if self.selected_index is None:
            return None
        return self.candidates[self.selected_index]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "selected_index": self.selected_index,
            "num_candidates": len(self.candidates),
            "candidates": [candidate.to_action_dict() for candidate in self.candidates],
            "command_waypoints": [
                waypoint.to_dict() for waypoint in self.command_waypoints
            ],
            "inference_time_s": self.inference_time_s,
            "diagnostics": dict(self.diagnostics),
        }


class PolicyInterface(Protocol):
    """Minimal interface for gripper Policy_A baselines.

    Implementations may wrap AnyGrasp, VGN, a simulator oracle, or another
    baseline. The simulator/export pipeline should depend only on this protocol.
    """

    @property
    def policy_id(self) -> str:
        """Stable identifier including model/checkpoint/config version."""

    def reset(self, *, seed: int | None = None) -> None:
        """Reset per-episode state. Stateless policies may no-op."""

    def predict(
        self,
        observation: PolicyObservation,
        *,
        num_candidates: int = 16,
    ) -> PolicyPrediction:
        """Return ranked gripper candidates and optional execution waypoints."""


def make_pregrasp_waypoints(
    candidate: GraspCandidate,
    *,
    open_width_m: float,
    closed_width_m: float,
    approach_distance_m: float | None = None,
    approach_time_s: float = 1.0,
    close_time_s: float = 1.5,
    lift_distance_m: float = 0.10,
    lift_time_s: float = 2.5,
) -> tuple[GripperCommandWaypoint, ...]:
    """Build a simple approach-close-lift trajectory for simulation rollout."""

    if open_width_m < 0.0 or closed_width_m < 0.0:
        raise ValueError("open_width_m and closed_width_m must be non-negative")
    if approach_time_s < 0.0 or close_time_s < 0.0 or lift_time_s < 0.0:
        raise ValueError("waypoint times must be non-negative")
    if lift_distance_m < 0.0:
        raise ValueError(f"lift_distance_m must be non-negative, got {lift_distance_m}")

    distance = (
        candidate.pregrasp_approach_m
        if approach_distance_m is None
        else approach_distance_m
    )
    distance = 0.08 if distance is None else distance
    if distance < 0.0:
        raise ValueError(f"approach_distance_m must be non-negative, got {distance}")

    grasp_pose = np.asarray(candidate.world_T_gripper, dtype=np.float64)
    approach_axis = candidate.approach_axis_world
    pregrasp_pose = grasp_pose.copy()
    pregrasp_pose[:3, 3] = pregrasp_pose[:3, 3] - approach_axis * float(distance)

    lift_pose = grasp_pose.copy()
    lift_pose[2, 3] = lift_pose[2, 3] + float(lift_distance_m)

    return (
        GripperCommandWaypoint(
            time_s=0.0,
            world_T_gripper=pregrasp_pose,
            width_m=open_width_m,
            phase="pregrasp",
        ),
        GripperCommandWaypoint(
            time_s=approach_time_s,
            world_T_gripper=grasp_pose,
            width_m=open_width_m,
            phase="approach",
        ),
        GripperCommandWaypoint(
            time_s=close_time_s,
            world_T_gripper=grasp_pose,
            width_m=closed_width_m,
            phase="close",
        ),
        GripperCommandWaypoint(
            time_s=lift_time_s,
            world_T_gripper=lift_pose,
            width_m=closed_width_m,
            phase="lift",
        ),
    )


def transform_points(transform: FloatArray, points: FloatArray) -> FloatArray:
    _validate_transform(transform, "transform")
    _validate_points(points, "points")
    transform64 = np.asarray(transform, dtype=np.float64)
    points64 = np.asarray(points, dtype=np.float64)
    return points64 @ transform64[:3, :3].T + transform64[:3, 3]


def invert_transform(transform: FloatArray) -> FloatArray:
    _validate_transform(transform, "transform")
    transform64 = np.asarray(transform, dtype=np.float64)
    inverse = np.eye(4, dtype=np.float64)
    rotation = transform64[:3, :3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ transform64[:3, 3]
    return inverse


def _validate_transform(transform: FloatArray, name: str) -> None:
    array = np.asarray(transform)
    if array.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if not np.allclose(array[3], np.array([0.0, 0.0, 0.0, 1.0])):
        raise ValueError(f"{name} must be a homogeneous transform with last row [0,0,0,1]")


def _validate_points(points: FloatArray, name: str) -> None:
    array = np.asarray(points)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def _validate_point_features(
    features: FloatArray,
    name: str,
    n_points: int,
    *,
    feature_dim: int,
) -> None:
    array = np.asarray(features)
    expected = (n_points, feature_dim)
    if array.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def _array_to_list(array: FloatArray | None) -> list[Any] | None:
    if array is None:
        return None
    return np.asarray(array).tolist()
