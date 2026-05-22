from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from ..common.validation import validate_numpy_array


@dataclass(frozen=True)
class CanonicalSurfaceContactSample:
    object_id: str
    sample_id: str
    obj_points: np.ndarray
    obj_faces: np.ndarray
    obj_normals: np.ndarray
    target_heatmap: np.ndarray
    metadata: dict[str, Any]


class GrabContactMapDataset:
    """Loads canonical GRAB contact-map exports."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"GRAB root does not exist: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"GRAB root is not a directory: {self.root}")
        self._sample_dirs = self._discover_sample_dirs()
        if not self._sample_dirs:
            raise RuntimeError(f"No GRAB samples found under: {self.root}")

    def __len__(self) -> int:
        return len(self._sample_dirs)

    def __getitem__(self, index: int) -> CanonicalSurfaceContactSample:
        sample_dir = self._sample_dirs[index]
        mesh = self._load_mesh(sample_dir / "contact_heatmap.ply")
        stats = np.load(sample_dir / "contact_stats.npz", allow_pickle=True)
        summary = self._load_summary(sample_dir / "summary.json")
        obj_points = np.asarray(mesh.vertices, dtype=np.float32)
        obj_faces = np.asarray(mesh.faces, dtype=np.int64)
        obj_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        validate_numpy_array("obj_points", obj_points, ndim=2)
        validate_numpy_array("obj_faces", obj_faces, ndim=2)
        validate_numpy_array("obj_normals", obj_normals, ndim=2)
        target_heatmap = self._require_array(stats, "contact_frequency", np.float32)
        metadata = {
            "summary": summary,
            "sequence_path": self._load_scalar_string(stats, "sequence_path"),
            "mesh_source": self._load_scalar_string(stats, "mesh_source"),
            "contact_count": self._require_array(stats, "contact_count", np.int32),
            "dominant_contact_id": self._require_array(stats, "dominant_contact_id", np.int8),
            "touched_vertex_mask": self._require_array(stats, "touched_vertex_mask", np.bool_),
            "label_counts_per_vertex": self._require_array(
                stats, "label_counts_per_vertex", np.int32
            ),
            "contact_id_to_part": self._require_array(stats, "contact_id_to_part", object),
            "sample_dir": str(sample_dir),
        }
        return CanonicalSurfaceContactSample(
            object_id=sample_dir.parent.name,
            sample_id=sample_dir.name,
            obj_points=obj_points,
            obj_faces=obj_faces,
            obj_normals=obj_normals,
            target_heatmap=target_heatmap,
            metadata=metadata,
        )

    def sample_ids(self) -> list[str]:
        return [sample_dir.name for sample_dir in self._sample_dirs]

    def object_id(self, index: int) -> str:
        return self._sample_dirs[index].parent.name

    def sample_dir(self, index: int) -> Path:
        return self._sample_dirs[index]

    def _discover_sample_dirs(self) -> list[Path]:
        sample_dirs: list[Path] = []
        for object_dir in sorted(self.root.iterdir()):
            if not object_dir.is_dir():
                continue
            for sample_dir in sorted(object_dir.iterdir()):
                if sample_dir.is_dir() and (sample_dir / "contact_stats.npz").is_file():
                    sample_dirs.append(sample_dir)
        return sample_dirs

    @staticmethod
    def _load_mesh(path: Path) -> trimesh.Trimesh:
        mesh = trimesh.load_mesh(path, process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected a single mesh in {path}, got {type(mesh).__name__}")
        if mesh.vertices.size == 0 or mesh.faces.size == 0:
            raise RuntimeError(f"Mesh is empty: {path}")
        return mesh

    @staticmethod
    def _load_summary(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise TypeError(f"Expected summary.json to contain an object: {path}")
        return data

    @staticmethod
    def _require_array(
        stats: np.lib.npyio.NpzFile,
        key: str,
        expected_dtype: np.dtype[Any] | type[np.generic],
    ) -> np.ndarray:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_stats.npz: {key}")
        array = stats[key]
        validate_numpy_array(key, array, dtype=expected_dtype)
        return array

    @staticmethod
    def _load_scalar_string(stats: np.lib.npyio.NpzFile, key: str) -> str:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_stats.npz: {key}")
        value = stats[key]
        validate_numpy_array(key, value)
        if value.size != 1:
            raise RuntimeError(f"Key {key} must contain exactly one string value")
        scalar = value.reshape(-1)[0]
        if not isinstance(scalar, str):
            raise TypeError(f"Key {key} must contain a string, got {type(scalar).__name__}")
        return scalar


class DexGraspNetContactDistanceDataset:
    """Loads raw DexGraspNet distance dumps into the canonical surface interface."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"DexGraspNet root does not exist: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"DexGraspNet root is not a directory: {self.root}")
        self._sample_paths = sorted(self.root.rglob("grasp_*.npz"))
        if not self._sample_paths:
            raise RuntimeError(f"No DexGraspNet grasps found under: {self.root}")

    def __len__(self) -> int:
        return len(self._sample_paths)

    def __getitem__(self, index: int) -> CanonicalSurfaceContactSample:
        path = self._sample_paths[index]
        data = np.load(path, allow_pickle=True)
        object_id = self._load_scalar_string(data, "object_code")
        sample_id = path.stem
        hand_points = self._require_array(data, "hand_contact_points", np.float32)
        closest_points = self._require_array(data, "closest_points_on_object", np.float32)
        contact_distances = self._require_array(data, "contact_distances", np.float32)
        face_indices = self._require_array(data, "closest_face_indices", np.int64)
        if hand_points.shape != closest_points.shape:
            raise ValueError(f"hand_contact_points and closest_points_on_object must match: {path}")
        if hand_points.shape[0] != contact_distances.shape[0]:
            raise ValueError(f"contact_distances length mismatch: {path}")
        if face_indices.shape[0] != contact_distances.shape[0]:
            raise ValueError(f"closest_face_indices length mismatch: {path}")
        target_heatmap = self._distances_to_soft_contact(contact_distances)
        metadata = {
            "object_code": object_id,
            "source": self._load_scalar_string(data, "source"),
            "category": self._load_scalar_string(data, "category"),
            "instance_id": self._load_scalar_string(data, "instance_id"),
            "backend": self._load_scalar_string(data, "backend"),
            "scale": float(np.asarray(data["scale"]).reshape(())),
            "grasp_index": int(np.asarray(data["grasp_index"]).reshape(())),
            "queried_contact_points": int(np.asarray(data["queried_contact_points"]).reshape(())),
            "contact_distances": contact_distances,
            "closest_face_indices": face_indices,
            "closest_points_on_object": closest_points,
            "sample_path": str(path),
        }
        return CanonicalSurfaceContactSample(
            object_id=object_id,
            sample_id=sample_id,
            obj_points=closest_points.astype(np.float32, copy=False),
            obj_faces=np.empty((0, 3), dtype=np.int64),
            obj_normals=np.zeros_like(closest_points, dtype=np.float32),
            target_heatmap=target_heatmap,
            metadata=metadata,
        )

    @staticmethod
    def _distances_to_soft_contact(distances: np.ndarray) -> np.ndarray:
        # Small, deterministic default. Later stages can swap this for a learned prior.
        scale = 0.01
        return np.exp(-np.clip(distances, 0.0, None) / scale).astype(np.float32, copy=False)

    @staticmethod
    def _require_array(
        stats: np.lib.npyio.NpzFile,
        key: str,
        expected_dtype: np.dtype[Any] | type[np.generic],
    ) -> np.ndarray:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_distance npz: {key}")
        array = stats[key]
        validate_numpy_array(key, array, dtype=expected_dtype)
        return array

    @staticmethod
    def _load_scalar_string(stats: np.lib.npyio.NpzFile, key: str) -> str:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_distance npz: {key}")
        value = stats[key]
        validate_numpy_array(key, value)
        if value.size != 1:
            raise RuntimeError(f"Key {key} must contain exactly one string value")
        scalar = value.reshape(-1)[0]
        if not isinstance(scalar, str):
            raise TypeError(f"Key {key} must contain a string, got {type(scalar).__name__}")
        return scalar


def load_grab_sample(dataset_root: str | Path, index: int) -> CanonicalSurfaceContactSample:
    return GrabContactMapDataset(dataset_root)[index]


def load_dex_sample(dataset_root: str | Path, index: int) -> CanonicalSurfaceContactSample:
    return DexGraspNetContactDistanceDataset(dataset_root)[index]
