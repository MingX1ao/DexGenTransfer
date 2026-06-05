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
    arrays_dir_name: str = "arrays"
    image_dir_name: str = "images"
    ply_dir_name: str = "ply"
    camera_rgb_dir_name: str = "top"
    preview_name: str = "preview.png"
    camera_video_fps_hz: float = 15.0
    observed_partial_points_world_ply_name: str = "observed_partial_points_world.ply"
    gripper_contact_heatmap_world_ply_name: str = "gripper_contact_heatmap_world.ply"
    contact_heatmap_threshold_m: float = 0.01
    schema_version: str = SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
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

    def arrays_dir(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.arrays_dir_name

    def ply_dir(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.ply_dir_name

    def camera_video_path(self, episode_index: int, camera_id: str) -> Path:
        return (
            self.episode_dir(episode_index)
            / self.image_dir_name
            / f"{camera_id}.mp4"
        )

    def preview_path(self, episode_index: int) -> Path:
        return self.episode_dir(episode_index) / self.preview_name

    def observed_partial_points_world_ply_path(self, episode_index: int) -> Path:
        return (
            self.ply_dir(episode_index)
            / self.observed_partial_points_world_ply_name
        )

    def gripper_contact_heatmap_world_ply_path(
        self,
        episode_index: int,
    ) -> Path:
        return (
            self.ply_dir(episode_index)
            / self.gripper_contact_heatmap_world_ply_name
        )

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
            "arrays_dir_name": self.arrays_dir_name,
            "image_dir_name": self.image_dir_name,
            "ply_dir_name": self.ply_dir_name,
            "camera_rgb_dir_name": self.camera_rgb_dir_name,
            "preview_name": self.preview_name,
            "camera_video_fps_hz": float(self.camera_video_fps_hz),
            "observed_partial_points_world_ply_name": (
                self.observed_partial_points_world_ply_name
            ),
            "gripper_contact_heatmap_world_ply_name": (
                self.gripper_contact_heatmap_world_ply_name
            ),
            "contact_heatmap_threshold_m": float(self.contact_heatmap_threshold_m),
            "schema_version": self.schema_version,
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
    image_only_arrays: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, array in self.arrays.items():
            value = np.asarray(array)
            if value.dtype == object:
                raise ValueError(f"episode array {name} cannot have object dtype")
        for name, array in self.image_only_arrays.items():
            value = np.asarray(array)
            if value.dtype == object:
                raise ValueError(f"image-only array {name} cannot have object dtype")

    def write_shards(self, arrays_dir: Path) -> None:
        _write_array_npz_shards(arrays_dir, self.arrays, self.metadata)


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
    arrays_dir: Path
    camera_rgb_path: Path | None = None
    camera_video_paths: Mapping[str, Path] = field(default_factory=dict)
    image_only_video_paths: Mapping[str, Path] = field(default_factory=dict)
    preview_path: Path | None = None
    point_cloud_paths: Mapping[str, Path] = field(default_factory=dict)
    array_paths: Mapping[str, Path] = field(default_factory=dict)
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
            "arrays_dir": self.arrays_dir.as_posix(),
            "observation.images.camera": (
                self.camera_rgb_path.as_posix()
                if self.camera_rgb_path is not None
                else None
            ),
            "observation.images": {
                camera_id: path.as_posix()
                for camera_id, path in self.camera_video_paths.items()
            },
            "observation.image_only_images": {
                camera_id: path.as_posix()
                for camera_id, path in self.image_only_video_paths.items()
            },
            "preview_path": (
                self.preview_path.as_posix() if self.preview_path is not None else None
            ),
            "point_clouds": {
                cloud_id: path.as_posix()
                for cloud_id, path in self.point_cloud_paths.items()
            },
            "arrays": {
                shard_id: path.as_posix()
                for shard_id, path in self.array_paths.items()
            },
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
        self.arrays.write_shards(config.arrays_dir(self.row.episode_index))
        _write_camera_rgb_videos(config, self.row.episode_index, self.arrays.arrays)
        _write_image_only_rgb_videos(
            config,
            self.row.episode_index,
            self.arrays.image_only_arrays,
        )
        _write_point_cloud_plys(config, self.row.episode_index, self.arrays.arrays)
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
    arrays_dir = episode_dir / config.arrays_dir_name
    camera_video_paths = _camera_video_paths(config, episode_dir, arrays.arrays)
    image_only_video_paths = _image_only_video_paths(
        config,
        episode_dir,
        arrays.image_only_arrays,
    )
    camera_rgb_path = camera_video_paths.get(config.camera_rgb_dir_name)
    if camera_rgb_path is None and camera_video_paths:
        camera_rgb_path = next(iter(camera_video_paths.values()))
    preview_path = (
        episode_dir / config.preview_name if camera_video_paths else None
    )
    point_cloud_paths = _point_cloud_ply_paths(config, episode_dir, arrays.arrays)
    array_paths = _array_paths(
        config,
        episode_dir,
        arrays.arrays,
        arrays.metadata,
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
        arrays_dir=arrays_dir,
        camera_rgb_path=camera_rgb_path,
        camera_video_paths=camera_video_paths,
        image_only_video_paths=image_only_video_paths,
        preview_path=preview_path,
        point_cloud_paths=point_cloud_paths,
        array_paths=array_paths,
        num_camera_frames=_first_camera_frame_count(arrays.arrays),
        num_robot_states=_array_length(arrays.arrays, "robot_world_T_gripper"),
        num_contacts=_array_length(arrays.arrays, "gripper_object_contact_points_world"),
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
    arrays: dict[str, np.ndarray] = {
        "candidate_world_T_gripper": _candidate_transforms(result.policy_prediction.candidates),
        "candidate_width_m": _candidate_widths(result.policy_prediction.candidates),
        "candidate_score": _candidate_scores(result.policy_prediction.candidates),
        "gripper_object_contact_points_world": _contact_points(result.contacts),
    }
    arrays.update(_contact_event_arrays(result))
    if result.camera_trajectory is not None:
        arrays.update(result.camera_trajectory.to_array_payload())
        image_only_arrays = _image_only_camera_rgb_arrays(result.camera_trajectory)
    else:
        image_only_arrays = {}
    if result.robot_trajectory is not None:
        arrays.update(result.robot_trajectory.to_array_payload())

    return EpisodeArrayPayload(
        arrays=arrays,
        image_only_arrays=image_only_arrays,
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
                "gripper_object_contact_points_world",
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
                    "storage": f"{config.image_dir_name}/<camera_id>.mp4",
                    "fps_hz": float(config.camera_video_fps_hz),
                },
            },
            "arrays": {
                config.arrays_dir_name: {
                    "candidates.npz": "Policy_A grasp candidate poses, widths, and scores",
                    "contacts.npz": "gripper-object contact event arrays",
                    "cameras.npz": "recorded top/wrist RGB-D trajectories, camera poses, and first-frame visible object point clouds",
                    "robot.npz": "recorded gripper trajectory and phase ids",
                    "metadata.npz": "JSON metadata for the array payload",
                },
            },
            "visualization_files": {
                (
                    f"{config.ply_dir_name}/"
                    f"{config.observed_partial_points_world_ply_name}"
                ): "merged top and wrist observed partial object point cloud in world coordinates",
                (
                    f"{config.ply_dir_name}/"
                    f"{config.gripper_contact_heatmap_world_ply_name}"
                ): "gripper contact heatmap colored on the merged partial object point cloud",
            },
            "config": config.to_metadata(),
        },
    )


def _write_camera_rgb_videos(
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
        _write_rgb_video(
            config.camera_video_path(episode_index, camera_id),
            rgb,
            fps_hz=config.camera_video_fps_hz,
        )
        if camera_id == config.camera_rgb_dir_name or preview_rgb is None:
            preview_rgb = np.asarray(rgb[-1, ..., :3], dtype=np.uint8)

    if preview_rgb is None:
        return
    preview = np.asarray(preview_rgb, dtype=np.uint8)
    Image.fromarray(preview).save(config.preview_path(episode_index))


def _write_image_only_rgb_videos(
    config: DatasetExportConfig,
    episode_index: int,
    image_only_arrays: Mapping[str, np.ndarray],
) -> None:
    for camera_id, rgb in image_only_arrays.items():
        rgb = np.asarray(rgb)
        if rgb.ndim != 4 or rgb.shape[-1] not in (3, 4):
            raise ValueError(
                f"image-only camera {camera_id} rgb must have shape "
                f"(T, H, W, 3/4), got {rgb.shape}"
            )
        _write_rgb_video(
            config.camera_video_path(episode_index, camera_id),
            rgb,
            fps_hz=config.camera_video_fps_hz,
        )


def _write_rgb_video(path: Path, rgb: np.ndarray, *, fps_hz: float) -> None:
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError(
            "MP4 export requires imageio and imageio-ffmpeg in the active environment"
        ) from exc

    frames = np.asarray(rgb)
    if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
        raise ValueError(f"video frames must have shape (T, H, W, 3/4), got {frames.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        path,
        [np.asarray(frame[..., :3], dtype=np.uint8) for frame in frames],
        fps=float(fps_hz),
        codec="libx264",
        quality=8,
        macro_block_size=16,
    )


def _write_point_cloud_plys(
    config: DatasetExportConfig,
    episode_index: int,
    arrays: Mapping[str, np.ndarray],
) -> None:
    partial_points, partial_colors = _merged_camera_partial_points(arrays)
    if partial_points is None:
        return
    _write_ascii_ply(
        config.observed_partial_points_world_ply_path(episode_index),
        partial_points,
        colors=partial_colors,
    )
    contact_points = arrays.get("gripper_object_contact_points_world")
    contact_values = _nearest_contact_heatmap(
        partial_points,
        np.empty((0, 3), dtype=np.float32)
        if contact_points is None
        else np.asarray(contact_points),
        threshold_m=config.contact_heatmap_threshold_m,
    )
    _write_ascii_ply(
        config.gripper_contact_heatmap_world_ply_path(episode_index),
        partial_points,
        colors=_heatmap_colors(contact_values),
    )


def _write_array_npz_shards(
    arrays_dir: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> None:
    shards = split_episode_arrays(arrays, metadata=metadata)
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for shard_name, shard_arrays in shards.items():
        if not shard_arrays:
            continue
        np.savez_compressed(
            arrays_dir / f"{shard_name}.npz",
            **{name: np.asarray(value) for name, value in shard_arrays.items()},
        )


def split_episode_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Split an episode array payload into readable thematic shards."""

    shards: dict[str, dict[str, np.ndarray]] = {
        "observation": {},
        "candidates": {},
        "contacts": {},
        "cameras": {},
        "robot": {},
        "metadata": {},
        "other": {},
    }
    for name, value in arrays.items():
        if name == "metadata_json" and metadata is not None:
            continue
        shards[_array_shard_name(name)][name] = np.asarray(value)
    if metadata is not None:
        shards["metadata"]["metadata_json"] = np.asarray(
            json.dumps(dict(metadata), sort_keys=True)
        )
    return {name: values for name, values in shards.items() if values}


def _camera_video_paths(
    config: DatasetExportConfig,
    episode_dir: Path,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for camera_id in _camera_rgb_arrays(arrays):
        paths[camera_id] = episode_dir / config.image_dir_name / f"{camera_id}.mp4"
    return paths


def _image_only_video_paths(
    config: DatasetExportConfig,
    episode_dir: Path,
    image_only_arrays: Mapping[str, np.ndarray],
) -> dict[str, Path]:
    return {
        camera_id: episode_dir / config.image_dir_name / f"{camera_id}.mp4"
        for camera_id in image_only_arrays
    }


def _array_paths(
    config: DatasetExportConfig,
    episode_dir: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for shard_name in split_episode_arrays(arrays, metadata=metadata):
        paths[shard_name] = episode_dir / config.arrays_dir_name / f"{shard_name}.npz"
    return paths


def _point_cloud_ply_paths(
    config: DatasetExportConfig,
    episode_dir: Path,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if _camera_partial_point_arrays(arrays):
        paths["observed_partial_points_world"] = (
            episode_dir
            / config.ply_dir_name
            / config.observed_partial_points_world_ply_name
        )
        paths["gripper_contact_heatmap_world"] = (
            episode_dir
            / config.ply_dir_name
            / config.gripper_contact_heatmap_world_ply_name
        )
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


def _image_only_camera_rgb_arrays(result: Any) -> dict[str, np.ndarray]:
    return {
        camera_id: np.asarray(rgb, dtype=np.uint8)
        for camera_id, rgb in result.image_only_rgb_by_camera.items()
    }


def _camera_partial_point_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    point_arrays: dict[str, np.ndarray] = {}
    prefix = "camera_"
    suffix = "_partial_points_world"
    for name, value in arrays.items():
        if name.startswith(prefix) and name.endswith(suffix):
            camera_id = name[len(prefix) : -len(suffix)]
            if camera_id:
                point_arrays[camera_id] = np.asarray(value)
    return point_arrays


def _merged_camera_partial_points(
    arrays: Mapping[str, np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    point_arrays = _camera_partial_point_arrays(arrays)
    if not point_arrays:
        return None, None
    camera_ids = [
        camera_id
        for camera_id in ("top", "wrist")
        if camera_id in point_arrays
    ]
    camera_ids.extend(
        sorted(camera_id for camera_id in point_arrays if camera_id not in camera_ids)
    )

    points = [np.asarray(point_arrays[camera_id], dtype=np.float32) for camera_id in camera_ids]
    merged_points = np.concatenate(points, axis=0)

    colors: list[np.ndarray] = []
    for camera_id, camera_points in zip(camera_ids, points):
        color_array = arrays.get(f"camera_{camera_id}_partial_colors")
        if color_array is None:
            return merged_points, None
        color_array = np.asarray(color_array)
        if color_array.shape != (camera_points.shape[0], 3):
            return merged_points, None
        colors.append(color_array.astype(np.uint8, copy=False))
    return merged_points, np.concatenate(colors, axis=0)


def _array_shard_name(name: str) -> str:
    if name.startswith("candidate_"):
        return "candidates"
    if (
        name.startswith("contact_")
        or name.startswith("gripper_object_contact_")
    ):
        return "contacts"
    if name.startswith("camera_"):
        return "cameras"
    if name.startswith("robot_"):
        return "robot"
    if name == "metadata_json":
        return "metadata"
    return "other"


def _first_camera_frame_count(arrays: Mapping[str, np.ndarray]) -> int:
    camera_arrays = _camera_rgb_arrays(arrays)
    if not camera_arrays:
        return 0
    first = next(iter(camera_arrays.values()))
    return int(np.asarray(first).shape[0])


def _write_ascii_ply(
    path: Path,
    points: np.ndarray,
    *,
    colors: np.ndarray | None = None,
) -> None:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"PLY points must have shape (N, 3), got {points.shape}")
    valid = np.all(np.isfinite(points), axis=1)
    points = points[valid]

    color_values: np.ndarray | None = None
    if colors is not None:
        colors = np.asarray(colors)
        if colors.shape != (valid.shape[0], 3):
            raise ValueError(
                f"PLY colors must have shape ({valid.shape[0]}, 3), got {colors.shape}"
            )
        color_values = _colors_to_uint8(colors[valid])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {points.shape[0]}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        if color_values is not None:
            handle.write("property uchar red\n")
            handle.write("property uchar green\n")
            handle.write("property uchar blue\n")
        handle.write("end_header\n")
        if color_values is None:
            for x, y, z in points:
                handle.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
        else:
            for point, color in zip(points, color_values):
                x, y, z = point
                r, g, b = color
                handle.write(f"{x:.8f} {y:.8f} {z:.8f} {int(r)} {int(g)} {int(b)}\n")


def _colors_to_uint8(colors: np.ndarray) -> np.ndarray:
    colors = np.asarray(colors)
    if not np.all(np.isfinite(colors)):
        raise ValueError("PLY colors contain non-finite values")
    if np.issubdtype(colors.dtype, np.floating) and colors.size > 0 and colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def _nearest_contact_heatmap(
    points: np.ndarray,
    contact_points: np.ndarray,
    *,
    threshold_m: float,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    contact_points = np.asarray(contact_points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if contact_points.ndim != 2 or contact_points.shape[1] != 3:
        raise ValueError(
            f"contact_points must have shape (M, 3), got {contact_points.shape}"
        )
    if threshold_m <= 0.0:
        raise ValueError(f"threshold_m must be positive, got {threshold_m}")
    if points.shape[0] == 0 or contact_points.shape[0] == 0:
        return np.zeros((points.shape[0],), dtype=np.float32)

    valid_contacts = contact_points[np.all(np.isfinite(contact_points), axis=1)]
    if valid_contacts.shape[0] == 0:
        return np.zeros((points.shape[0],), dtype=np.float32)

    nearest_sq = np.full((points.shape[0],), np.inf, dtype=np.float32)
    chunk_size = 8192
    for start in range(0, points.shape[0], chunk_size):
        stop = min(start + chunk_size, points.shape[0])
        diff = points[start:stop, None, :] - valid_contacts[None, :, :]
        distances_sq = np.sum(diff * diff, axis=2)
        nearest_sq[start:stop] = np.min(distances_sq, axis=1)
    nearest = np.sqrt(nearest_sq, dtype=np.float32)
    values = 1.0 - nearest / float(threshold_m)
    return np.clip(values, 0.0, 1.0).astype(np.float32)


def _heatmap_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("heatmap values contain non-finite values")
    values = np.clip(values, 0.0, 1.0)
    colors = np.empty((values.shape[0], 3), dtype=np.uint8)
    colors[:, 0] = np.rint(255.0 * values).astype(np.uint8)
    colors[:, 1] = np.rint(80.0 * (1.0 - values)).astype(np.uint8)
    colors[:, 2] = np.rint(255.0 * (1.0 - values)).astype(np.uint8)
    return colors


def _array_length(arrays: Mapping[str, np.ndarray], name: str) -> int:
    if name not in arrays:
        return 0
    return int(np.asarray(arrays[name]).shape[0])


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
            "contact_normal_world": np.empty((0, 3), dtype=np.float32),
            "contact_force_n": np.empty((0,), dtype=np.float32),
            "contact_phase_id": np.empty((0,), dtype=np.int32),
            "contact_phase_name": np.empty((0,), dtype="<U1"),
        }

    nan_points = np.full((len(contacts), 3), np.nan, dtype=np.float32)
    normals = nan_points.copy()
    forces = np.full((len(contacts),), np.nan, dtype=np.float32)
    phase_ids = np.full((len(contacts),), -1, dtype=np.int32)

    for index, contact in enumerate(contacts):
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
        "contact_normal_world": normals,
        "contact_force_n": forces,
        "contact_phase_id": phase_ids,
        "contact_phase_name": np.asarray(phase_names),
    }


def _resolve_timestamp(result: RolloutResult, timestamp: float | None) -> float:
    if timestamp is not None:
        return float(timestamp)
    if result.observation.timestamp_s is not None:
        return float(result.observation.timestamp_s)
    return 0.0
