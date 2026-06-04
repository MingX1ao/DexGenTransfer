from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from contact_adapter.interfaces.policy import (
    FloatArray,
    GraspCandidate,
    GripperCommandWaypoint,
    _array_to_list,
    invert_transform,
    transform_points,
)
from contact_adapter.interfaces.sim_backend import ContactRecord, RolloutResult


SCHEMA_VERSION = "contact_adapter_rollout_v1"


@dataclass(frozen=True)
class DatasetExportConfig:
    """Filesystem layout for episode-directory rollout collections."""

    output_root: Path
    collection_id: str = "contact_adapter_policy_a_rollouts"
    episode_dir_format: str = "episode_{episode_index:06d}"
    manifest_name: str = "episodes.jsonl"
    collection_metadata_name: str = "collection.json"
    episode_metadata_name: str = "episode.json"
    arrays_name: str = "arrays.npz"
    image_dir_name: str = "images"
    camera_rgb_dir_name: str = "top"
    preview_name: str = "preview.png"
    schema_version: str = SCHEMA_VERSION
    array_format: str = "npz"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.array_format != "npz":
            raise ValueError(f"only npz arrays are supported, got {self.array_format}")
        if not self.collection_id:
            raise ValueError("collection_id cannot be empty")
        if "/" in self.collection_id or "\\" in self.collection_id:
            raise ValueError(f"collection_id cannot contain path separators: {self.collection_id}")

    @property
    def collection_root(self) -> Path:
        return self.output_root / self.collection_id

    @property
    def manifest_path(self) -> Path:
        return self.collection_root / self.manifest_name

    @property
    def collection_metadata_path(self) -> Path:
        return self.collection_root / self.collection_metadata_name

    def episode_dir_name(self, episode_index: int) -> str:
        if episode_index < 0:
            raise ValueError(f"episode_index must be non-negative, got {episode_index}")
        return self.episode_dir_format.format(episode_index=episode_index)

    def episode_dir(self, episode_index: int) -> Path:
        return self.collection_root / self.episode_dir_name(episode_index)

    def episode_metadata_path(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.episode_metadata_name

    def arrays_path(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.arrays_name

    def camera_rgb_dir(self, episode_index: int) -> Path:
        return self.camera_image_dir(episode_index, self.camera_rgb_dir_name)

    def camera_image_dir(self, episode_index: int, camera_id: str) -> Path:
        return (
            self.episode_dir(episode_index)
            / self.image_dir_name
            / camera_id
        )

    def preview_path(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.preview_name

    def next_episode_index(self) -> int:
        if not self.collection_root.exists():
            return 0
        indices: list[int] = []
        prefix, suffix = self._episode_format_parts()
        for path in self.collection_root.iterdir():
            if not path.is_dir():
                continue
            name = path.name
            if not name.startswith(prefix) or not name.endswith(suffix):
                continue
            number = name[len(prefix) : len(name) - len(suffix) if suffix else None]
            if number.isdigit():
                indices.append(int(number))
        return max(indices, default=-1) + 1

    def to_metadata(self) -> dict[str, Any]:
        return {
            "collection_id": self.collection_id,
            "output_root": self.output_root.as_posix(),
            "collection_root": self.collection_root.as_posix(),
            "episode_dir_format": self.episode_dir_format,
            "manifest_name": self.manifest_name,
            "collection_metadata_name": self.collection_metadata_name,
            "episode_metadata_name": self.episode_metadata_name,
            "arrays_name": self.arrays_name,
            "image_dir_name": self.image_dir_name,
            "camera_rgb_dir_name": self.camera_rgb_dir_name,
            "preview_name": self.preview_name,
            "schema_version": self.schema_version,
            "array_format": self.array_format,
            "metadata": dict(self.metadata),
        }

    def _episode_format_parts(self) -> tuple[str, str]:
        marker = "{episode_index:06d}"
        if marker not in self.episode_dir_format:
            raise ValueError(
                "episode_dir_format must contain the literal '{episode_index:06d}'"
            )
        prefix, suffix = self.episode_dir_format.split(marker, maxsplit=1)
        return prefix, suffix


@dataclass(frozen=True)
class EpisodeArrayPayload:
    """Heavy arrays saved inside one episode directory."""

    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, array in self.arrays.items():
            value = np.asarray(array)
            if value.dtype == object:
                raise ValueError(f"episode array {name} cannot have object dtype")

    def write_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: np.asarray(value) for name, value in self.arrays.items()}
        metadata_json = np.asarray(json.dumps(dict(self.metadata), sort_keys=True))
        np.savez_compressed(path, **arrays, metadata_json=metadata_json)


@dataclass(frozen=True)
class EpisodeRow:
    """Lightweight episode metadata with LeRobot-style observation/action keys."""

    collection_id: str
    episode_id: str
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
    episode_path: Path
    arrays_path: Path
    camera_rgb_path: Path | None = None
    camera_rgb_paths: Mapping[str, Path] = field(default_factory=dict)
    preview_path: Path | None = None
    num_camera_frames: int = 0
    num_robot_states: int = 0
    num_contacts: int = 0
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
            "collection_id": self.collection_id,
            "episode_id": self.episode_id,
            "episode_index": int(self.episode_index),
            "frame_index": int(self.frame_index),
            "timestamp": float(self.timestamp),
            "observation.state": _array_to_list(self.observation_state),
            "action": _array_to_list(self.action),
            "next.success": bool(self.success),
            "success": bool(self.success),
            "sample_id": self.sample_id,
            "object_id": self.object_id,
            "object_asset": self.object_asset,
            "policy_A_id": self.policy_A_id,
            "selected_candidate_rank": self.selected_candidate_rank,
            "world_T_gripper": _array_to_list(self.world_T_gripper),
            "gripper_width_m": self.gripper_width_m,
            "episode_path": self.episode_path.as_posix(),
            "arrays_path": self.arrays_path.as_posix(),
            "observation.images.camera": (
                self.camera_rgb_path.as_posix()
                if self.camera_rgb_path is not None
                else None
            ),
            "observation.images": {
                camera_id: path.as_posix()
                for camera_id, path in self.camera_rgb_paths.items()
            },
            "preview_path": (
                self.preview_path.as_posix() if self.preview_path is not None else None
            ),
            "num_camera_frames": int(self.num_camera_frames),
            "num_robot_states": int(self.num_robot_states),
            "num_contacts": int(self.num_contacts),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class EpisodeExport:
    """Prepared metadata row and array payload for one rollout episode."""

    row: EpisodeRow
    arrays: EpisodeArrayPayload

    def write(self, config: DatasetExportConfig, *, append_manifest: bool = True) -> None:
        config.collection_root.mkdir(parents=True, exist_ok=True)
        _write_collection_metadata(config)
        episode_dir = config.episode_dir(self.row.episode_index)
        if episode_dir.exists():
            raise FileExistsError(f"episode directory already exists: {episode_dir}")
        episode_dir.mkdir(parents=True)
        self.arrays.write_npz(episode_dir / config.arrays_name)
        _write_camera_rgb_images(config, self.row.episode_index, self.arrays.arrays)
        write_json(config.episode_metadata_path(self.row.episode_index), self.row.to_json_dict())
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
    arrays = build_episode_array_payload(result)
    selected = result.selected_candidate
    episode_dir = Path(config.episode_dir_name(episode_index))
    arrays_path = episode_dir / config.arrays_name
    camera_rgb_paths = _camera_rgb_paths(config, episode_dir, arrays.arrays)
    camera_rgb_path = camera_rgb_paths.get(config.camera_rgb_dir_name)
    if camera_rgb_path is None and camera_rgb_paths:
        camera_rgb_path = next(iter(camera_rgb_paths.values()))
    preview_path = (
        episode_dir / config.preview_name if camera_rgb_paths else None
    )
    row = EpisodeRow(
        collection_id=config.collection_id,
        episode_id=config.episode_dir_name(episode_index),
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
        episode_path=episode_dir,
        arrays_path=arrays_path,
        camera_rgb_path=camera_rgb_path,
        camera_rgb_paths=camera_rgb_paths,
        preview_path=preview_path,
        num_camera_frames=_first_camera_frame_count(arrays.arrays),
        num_robot_states=_array_length(arrays.arrays, "robot_world_T_gripper"),
        num_contacts=_array_length(arrays.arrays, "contact_object_points_world"),
        metadata={
            "schema_version": config.schema_version,
            "collection_id": config.collection_id,
            "reset": result.reset_config.to_metadata(),
            "rollout": result.to_episode_metadata(),
            "export_config": config.to_metadata(),
        },
    )
    return EpisodeExport(row=row, arrays=arrays)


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


def build_episode_array_payload(result: RolloutResult) -> EpisodeArrayPayload:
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
        arrays.update(result.camera_trajectory.to_array_payload())
    if result.robot_trajectory is not None:
        arrays.update(result.robot_trajectory.to_array_payload())
    if result.contact_projection is not None:
        arrays.update(result.contact_projection.to_array_payload())

    return EpisodeArrayPayload(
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

    Heavy geometry remains in per-episode arrays. The row state keeps scalar/context values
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


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_collection_metadata(config: DatasetExportConfig) -> None:
    if config.collection_metadata_path.exists():
        return
    write_json(
        config.collection_metadata_path,
        {
            "schema_version": config.schema_version,
            "collection_id": config.collection_id,
            "layout": "collection_episode_directories",
            "sampling": {
                "success_only": bool(config.metadata.get("success_only", False)),
            },
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [18],
                    "description": "pre-policy gripper pose flattened plus width and max_width",
                },
                "action": {
                    "dtype": "float32",
                    "shape": [20],
                    "description": "selected grasp pose flattened plus width, score, rank, num_waypoints",
                },
                "next.success": {
                    "dtype": "bool",
                    "shape": [],
                    "description": "whether the selected gripper grasp succeeded in simulation",
                },
                "observation.images.camera": {
                    "dtype": "uint8",
                    "shape": ["T", "H", "W", "C"],
                    "storage": f"{config.image_dir_name}/<camera_id>/frame_*.png",
                },
            },
            "arrays": {
                config.arrays_name: "npz file containing point clouds, candidates, trajectories, contacts, and metadata_json",
            },
            "config": config.to_metadata(),
        },
    )


def _write_camera_rgb_images(
    config: DatasetExportConfig,
    episode_index: int,
    arrays: Mapping[str, np.ndarray],
) -> None:
    camera_arrays = _camera_rgb_arrays(arrays)
    if not camera_arrays:
        return
    preview_rgb: np.ndarray | None = None
    for camera_id, rgb in camera_arrays.items():
        if rgb.ndim != 4 or rgb.shape[-1] not in (3, 4):
            raise ValueError(
                f"camera {camera_id} rgb must have shape (T, H, W, 3/4), got {rgb.shape}"
            )
        image_dir = config.camera_image_dir(episode_index, camera_id)
        image_dir.mkdir(parents=True, exist_ok=True)
        for frame_index, frame in enumerate(rgb):
            frame_rgb = np.asarray(frame[..., :3], dtype=np.uint8)
            Image.fromarray(frame_rgb).save(image_dir / f"frame_{frame_index:06d}.png")
        if camera_id == config.camera_rgb_dir_name or preview_rgb is None:
            preview_rgb = np.asarray(rgb[-1, ..., :3], dtype=np.uint8)

    if preview_rgb is None:
        return
    preview = np.asarray(preview_rgb, dtype=np.uint8)
    Image.fromarray(preview).save(config.preview_path(episode_index))


def _camera_rgb_paths(
    config: DatasetExportConfig,
    episode_dir: Path,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for camera_id in _camera_rgb_arrays(arrays):
        paths[camera_id] = episode_dir / config.image_dir_name / camera_id
    return paths


def _camera_rgb_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    camera_arrays: dict[str, np.ndarray] = {}
    if "camera_rgb" in arrays:
        camera_arrays["camera"] = np.asarray(arrays["camera_rgb"])
    prefix = "camera_"
    suffix = "_rgb"
    for name, value in arrays.items():
        if name.startswith(prefix) and name.endswith(suffix):
            camera_id = name[len(prefix) : -len(suffix)]
            if camera_id:
                camera_arrays[camera_id] = np.asarray(value)
    return camera_arrays


def _first_camera_frame_count(arrays: Mapping[str, np.ndarray]) -> int:
    camera_arrays = _camera_rgb_arrays(arrays)
    if not camera_arrays:
        return 0
    first = next(iter(camera_arrays.values()))
    return int(np.asarray(first).shape[0])


def _array_length(arrays: Mapping[str, np.ndarray], name: str) -> int:
    if name not in arrays:
        return 0
    return int(np.asarray(arrays[name]).shape[0])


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
