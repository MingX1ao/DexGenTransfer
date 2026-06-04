from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from contact_adapter.interfaces.policy import (
    FloatArray,
    GraspCandidate,
    GripperCommandWaypoint,
    _array_to_list,
    invert_transform,
    transform_points,
)
from contact_adapter.interfaces.sim_backend import ContactRecord, RolloutResult


SCHEMA_VERSION = "contact_adapter_rollout_v0"


@dataclass(frozen=True)
class DatasetExportConfig:
    """Filesystem layout and defaults for rollout dataset export."""

    dataset_root: Path
    dataset_id: str = "contact_adapter_policy_a_rollouts"
    sidecar_dir_name: str = "sidecars"
    manifest_name: str = "episodes.jsonl"
    schema_version: str = SCHEMA_VERSION
    sidecar_format: str = "npz"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sidecar_format != "npz":
            raise ValueError(f"only npz sidecars are supported, got {self.sidecar_format}")

    @property
    def sidecar_dir(self) -> Path:
        return self.dataset_root / self.sidecar_dir_name

    @property
    def manifest_path(self) -> Path:
        return self.dataset_root / self.manifest_name

    def sidecar_path_for(self, sample_id: str) -> Path:
        safe_sample_id = sample_id.replace("/", "_")
        return self.sidecar_dir / f"{safe_sample_id}.npz"

    def to_metadata(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_root": self.dataset_root.as_posix(),
            "sidecar_dir_name": self.sidecar_dir_name,
            "manifest_name": self.manifest_name,
            "schema_version": self.schema_version,
            "sidecar_format": self.sidecar_format,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SidecarPayload:
    """Heavy arrays saved outside the LeRobot-compatible row metadata."""

    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, array in self.arrays.items():
            value = np.asarray(array)
            if value.dtype == object:
                raise ValueError(f"sidecar array {name} cannot have object dtype")

    def write_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: np.asarray(value) for name, value in self.arrays.items()}
        metadata_json = np.asarray(json.dumps(dict(self.metadata), sort_keys=True))
        np.savez_compressed(path, **arrays, metadata_json=metadata_json)


@dataclass(frozen=True)
class EpisodeRow:
    """LeRobot-compatible single-step rollout row plus references to sidecars."""

    episode_index: int
    frame_index: int
    timestamp: float
    observation_state: FloatArray
    action: FloatArray
    success: bool
    sample_id: str
    object_id: str
    object_asset: str
    policy_A_id: str
    selected_candidate_rank: int | None
    world_T_gripper: FloatArray | None
    gripper_width_m: float | None
    sidecar_path: Path
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        state = np.asarray(self.observation_state)
        if state.ndim != 1:
            raise ValueError(f"observation_state must be 1-D, got {state.shape}")
        action = np.asarray(self.action)
        if action.ndim != 1:
            raise ValueError(f"action must be 1-D, got {action.shape}")
        if self.world_T_gripper is not None:
            world_T_gripper = np.asarray(self.world_T_gripper)
            if world_T_gripper.shape != (4, 4):
                raise ValueError(
                    f"world_T_gripper must have shape (4, 4), got {world_T_gripper.shape}"
                )
        if self.episode_index < 0 or self.frame_index < 0:
            raise ValueError("episode_index and frame_index must be non-negative")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "episode_index": int(self.episode_index),
            "frame_index": int(self.frame_index),
            "timestamp": float(self.timestamp),
            "observation.state": _array_to_list(self.observation_state),
            "action": _array_to_list(self.action),
            "success": bool(self.success),
            "sample_id": self.sample_id,
            "object_id": self.object_id,
            "object_asset": self.object_asset,
            "policy_A_id": self.policy_A_id,
            "selected_candidate_rank": self.selected_candidate_rank,
            "world_T_gripper": _array_to_list(self.world_T_gripper),
            "gripper_width_m": self.gripper_width_m,
            "sidecar_path": self.sidecar_path.as_posix(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class EpisodeExport:
    """Prepared row and sidecar payload for one rollout sample."""

    row: EpisodeRow
    sidecar: SidecarPayload

    def write(self, config: DatasetExportConfig, *, append_manifest: bool = True) -> None:
        config.dataset_root.mkdir(parents=True, exist_ok=True)
        self.sidecar.write_npz(config.dataset_root / self.row.sidecar_path)
        if append_manifest:
            append_jsonl(config.manifest_path, self.row.to_json_dict())


def build_episode_export(
    result: RolloutResult,
    *,
    config: DatasetExportConfig,
    episode_index: int,
    frame_index: int = 0,
    timestamp: float | None = None,
) -> EpisodeExport:
    sidecar_rel_path = Path(config.sidecar_dir_name) / config.sidecar_path_for(
        result.sample_id
    ).name
    sidecar = build_sidecar_payload(result)
    selected = result.selected_candidate
    row = EpisodeRow(
        episode_index=episode_index,
        frame_index=frame_index,
        timestamp=_resolve_timestamp(result, timestamp),
        observation_state=build_observation_state(result),
        action=build_action_vector(selected, result.command_waypoints),
        success=result.metrics.success,
        sample_id=result.sample_id,
        object_id=result.observation.object_id,
        object_asset=result.reset_config.object_asset.urdf_path.as_posix(),
        policy_A_id=result.policy_prediction.policy_id,
        selected_candidate_rank=selected.rank if selected is not None else None,
        world_T_gripper=selected.world_T_gripper if selected is not None else None,
        gripper_width_m=selected.width_m if selected is not None else None,
        sidecar_path=sidecar_rel_path,
        metadata={
            "schema_version": config.schema_version,
            "dataset_id": config.dataset_id,
            "reset": result.reset_config.to_metadata(),
            "rollout": result.to_episode_metadata(),
            "export_config": config.to_metadata(),
        },
    )
    return EpisodeExport(row=row, sidecar=sidecar)


def write_episode_export(
    result: RolloutResult,
    *,
    config: DatasetExportConfig,
    episode_index: int,
    frame_index: int = 0,
    timestamp: float | None = None,
    append_manifest: bool = True,
) -> EpisodeExport:
    export = build_episode_export(
        result,
        config=config,
        episode_index=episode_index,
        frame_index=frame_index,
        timestamp=timestamp,
    )
    export.write(config, append_manifest=append_manifest)
    return export


def build_sidecar_payload(result: RolloutResult) -> SidecarPayload:
    observation = result.observation
    point_cloud = observation.point_cloud
    partial_points_world = point_cloud.points_world.astype(np.float32)
    arrays: dict[str, np.ndarray] = {
        "partial_points_world": partial_points_world,
        "partial_points_gripper": _points_in_selected_gripper_frame(result),
        "candidate_world_T_gripper": _candidate_transforms(result.policy_prediction.candidates),
        "candidate_width_m": _candidate_widths(result.policy_prediction.candidates),
        "candidate_score": _candidate_scores(result.policy_prediction.candidates),
        "gripper_object_contact_points_world": _contact_points(result.contacts),
    }
    if point_cloud.colors is not None:
        arrays["partial_colors"] = np.asarray(point_cloud.colors)
    if point_cloud.normals is not None:
        arrays["partial_normals"] = np.asarray(point_cloud.normals)
    if observation.depth_m is not None:
        arrays["depth_m"] = np.asarray(observation.depth_m, dtype=np.float32)
    if observation.rgb is not None:
        arrays["rgb"] = np.asarray(observation.rgb)
    if observation.segmentation is not None:
        arrays["segmentation"] = np.asarray(observation.segmentation)
    arrays.update(_contact_event_arrays(result))
    if result.camera_trajectory is not None:
        arrays.update(result.camera_trajectory.to_sidecar_arrays())
    if result.robot_trajectory is not None:
        arrays.update(result.robot_trajectory.to_sidecar_arrays())
    if result.contact_projection is not None:
        arrays.update(result.contact_projection.to_sidecar_arrays())

    return SidecarPayload(
        arrays=arrays,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "sample_id": result.sample_id,
            "object_id": observation.object_id,
            "policy_A_id": result.policy_prediction.policy_id,
            "metrics": result.metrics.to_dict(),
            "num_contacts": len(result.contacts),
            "num_candidates": len(result.policy_prediction.candidates),
            "camera_trajectory": (
                result.camera_trajectory.to_metadata()
                if result.camera_trajectory is not None
                else None
            ),
            "robot_trajectory": (
                result.robot_trajectory.to_metadata()
                if result.robot_trajectory is not None
                else None
            ),
            "contact_fields": [
                "contact_timestamp_s",
                "contact_object_points_world",
                "contact_gripper_points_world",
                "contact_normal_world",
                "contact_force_n",
                "contact_phase_id",
            ],
        },
    )


def build_observation_state(result: RolloutResult) -> FloatArray:
    """Compact state vector for the LeRobot row.

    Heavy geometry remains in sidecars. The row state keeps scalar/context values
    that are useful for filtering and lightweight readers.
    """

    gripper_state = result.observation.gripper_state
    width = -1.0 if gripper_state.width_m is None else float(gripper_state.width_m)
    max_width = (
        -1.0 if gripper_state.max_width_m is None else float(gripper_state.max_width_m)
    )
    pose = (
        np.eye(4, dtype=np.float32)
        if gripper_state.world_T_gripper is None
        else np.asarray(gripper_state.world_T_gripper, dtype=np.float32)
    )
    return np.concatenate(
        [
            pose.reshape(-1),
            np.asarray([width, max_width], dtype=np.float32),
        ]
    ).astype(np.float32)


def build_action_vector(
    selected_candidate: GraspCandidate | None,
    command_waypoints: Sequence[GripperCommandWaypoint],
) -> FloatArray:
    """Compact action vector for the LeRobot row.

    Layout:
    - selected `world_T_gripper` flattened, or identity if no candidate.
    - selected width, score, rank.
    - number of command waypoints.
    """

    if selected_candidate is None:
        pose = np.eye(4, dtype=np.float32)
        width = score = rank = -1.0
    else:
        pose = np.asarray(selected_candidate.world_T_gripper, dtype=np.float32)
        width = float(selected_candidate.width_m)
        score = float(selected_candidate.score)
        rank = -1.0 if selected_candidate.rank is None else float(selected_candidate.rank)
    return np.concatenate(
        [
            pose.reshape(-1),
            np.asarray(
                [width, score, rank, float(len(command_waypoints))],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _points_in_selected_gripper_frame(result: RolloutResult) -> np.ndarray:
    selected = result.selected_candidate
    points_world = result.observation.point_cloud.points_world
    if selected is None:
        return np.full(points_world.shape, np.nan, dtype=np.float32)
    gripper_T_world = invert_transform(selected.world_T_gripper)
    return transform_points(gripper_T_world, points_world).astype(np.float32)


def _candidate_transforms(candidates: Sequence[GraspCandidate]) -> np.ndarray:
    if len(candidates) == 0:
        return np.empty((0, 4, 4), dtype=np.float32)
    return np.stack(
        [np.asarray(candidate.world_T_gripper, dtype=np.float32) for candidate in candidates],
        axis=0,
    )


def _candidate_widths(candidates: Sequence[GraspCandidate]) -> np.ndarray:
    return np.asarray([candidate.width_m for candidate in candidates], dtype=np.float32)


def _candidate_scores(candidates: Sequence[GraspCandidate]) -> np.ndarray:
    return np.asarray([candidate.score for candidate in candidates], dtype=np.float32)


def _contact_points(contacts: Sequence[ContactRecord]) -> np.ndarray:
    if len(contacts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return np.stack(
        [np.asarray(contact.object_point_world, dtype=np.float32) for contact in contacts],
        axis=0,
    )


def _contact_event_arrays(result: RolloutResult) -> dict[str, np.ndarray]:
    contacts = result.contacts
    phase_names = tuple(sorted({contact.phase for contact in contacts if contact.phase}))
    phase_to_id = {phase: index for index, phase in enumerate(phase_names)}
    if len(contacts) == 0:
        return {
            "contact_timestamp_s": np.empty((0,), dtype=np.float32),
            "contact_object_points_world": np.empty((0, 3), dtype=np.float32),
            "contact_object_points_gripper": np.empty((0, 3), dtype=np.float32),
            "contact_gripper_points_world": np.empty((0, 3), dtype=np.float32),
            "contact_gripper_points_gripper": np.empty((0, 3), dtype=np.float32),
            "contact_normal_world": np.empty((0, 3), dtype=np.float32),
            "contact_force_n": np.empty((0,), dtype=np.float32),
            "contact_phase_id": np.empty((0,), dtype=np.int32),
        }

    nan_points = np.full((len(contacts), 3), np.nan, dtype=np.float32)
    gripper_points = nan_points.copy()
    normals = nan_points.copy()
    forces = np.full((len(contacts),), np.nan, dtype=np.float32)
    phase_ids = np.full((len(contacts),), -1, dtype=np.int32)

    for index, contact in enumerate(contacts):
        if contact.gripper_point_world is not None:
            gripper_points[index] = np.asarray(contact.gripper_point_world, dtype=np.float32)
        if contact.normal_world is not None:
            normals[index] = np.asarray(contact.normal_world, dtype=np.float32)
        if contact.force_n is not None:
            forces[index] = float(contact.force_n)
        if contact.phase is not None:
            phase_ids[index] = phase_to_id[contact.phase]

    return {
        "contact_timestamp_s": np.asarray(
            [contact.time_s for contact in contacts],
            dtype=np.float32,
        ),
        "contact_object_points_world": _contact_points(contacts),
        "contact_object_points_gripper": _contacts_in_selected_gripper_frame(
            result,
            kind="object",
        ),
        "contact_gripper_points_world": gripper_points,
        "contact_gripper_points_gripper": _contacts_in_selected_gripper_frame(
            result,
            kind="gripper",
        ),
        "contact_normal_world": normals,
        "contact_force_n": forces,
        "contact_phase_id": phase_ids,
        "contact_phase_name": np.asarray(phase_names),
    }


def _contacts_in_selected_gripper_frame(
    result: RolloutResult,
    *,
    kind: str,
) -> np.ndarray:
    contacts = result.contacts
    if len(contacts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    selected = result.selected_candidate
    if selected is None:
        return np.full((len(contacts), 3), np.nan, dtype=np.float32)

    points_world = np.full((len(contacts), 3), np.nan, dtype=np.float64)
    for index, contact in enumerate(contacts):
        if kind == "object":
            point = contact.object_point_world
        elif kind == "gripper":
            point = contact.gripper_point_world
        else:
            raise ValueError(f"unknown contact point kind: {kind}")
        if point is not None:
            points_world[index] = np.asarray(point, dtype=np.float64)

    valid = np.all(np.isfinite(points_world), axis=1)
    points_gripper = np.full((len(contacts), 3), np.nan, dtype=np.float32)
    if np.any(valid):
        gripper_T_world = invert_transform(selected.world_T_gripper)
        points_gripper[valid] = transform_points(
            gripper_T_world,
            points_world[valid],
        ).astype(np.float32)
    return points_gripper


def _resolve_timestamp(result: RolloutResult, timestamp: float | None) -> float:
    if timestamp is not None:
        return float(timestamp)
    if result.observation.timestamp_s is not None:
        return float(result.observation.timestamp_s)
    return 0.0
