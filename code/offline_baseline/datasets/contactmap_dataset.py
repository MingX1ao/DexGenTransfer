from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


@dataclass(frozen=True)
class CanonicalContactSample:
    object_id: str
    sample_id: str
    obj_points: np.ndarray
    obj_faces: np.ndarray
    obj_normals: np.ndarray
    target_heatmap: np.ndarray
    metadata: dict[str, Any]


class GrabContactMapDataset:
    """Loads GRAB contact-map exports into the canonical sample interface."""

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

    def __getitem__(self, index: int) -> CanonicalContactSample:
        sample_dir = self._sample_dirs[index]
        object_id = sample_dir.parent.name
        sample_id = sample_dir.name

        ply_path = sample_dir / "contact_heatmap.ply"
        stats_path = sample_dir / "contact_stats.npz"
        summary_path = sample_dir / "summary.json"

        mesh = self._load_mesh(ply_path)
        stats = self._load_stats(stats_path)
        summary = self._load_summary(summary_path)

        obj_points = np.asarray(mesh.vertices, dtype=np.float32)
        obj_faces = np.asarray(mesh.faces, dtype=np.int64)
        obj_normals = self._compute_vertex_normals(mesh)
        target_heatmap = self._load_target_heatmap(stats, obj_points.shape[0], stats_path)

        metadata = {
            "summary": summary,
            "contact_count": self._require_array(stats, "contact_count", np.int32),
            "dominant_contact_id": self._require_array(stats, "dominant_contact_id", np.int8),
            "touched_vertex_mask": self._require_array(stats, "touched_vertex_mask", np.bool_),
            "label_counts_per_vertex": self._require_array(stats, "label_counts_per_vertex", np.int32),
            "sequence_path": self._load_scalar_string(stats, "sequence_path"),
            "mesh_source": self._load_scalar_string(stats, "mesh_source"),
            "sample_dir": str(sample_dir),
        }

        return CanonicalContactSample(
            object_id=object_id,
            sample_id=sample_id,
            obj_points=obj_points,
            obj_faces=obj_faces,
            obj_normals=obj_normals,
            target_heatmap=target_heatmap,
            metadata=metadata,
        )

    def sample_ids(self) -> list[str]:
        return [sample_dir.name for sample_dir in self._sample_dirs]

    def _discover_sample_dirs(self) -> list[Path]:
        sample_dirs: list[Path] = []
        for object_dir in sorted(self.root.iterdir()):
            if not object_dir.is_dir():
                continue
            for sample_dir in sorted(object_dir.iterdir()):
                if not sample_dir.is_dir():
                    continue
                self._validate_sample_dir(sample_dir)
                sample_dirs.append(sample_dir)
        return sample_dirs

    @staticmethod
    def _validate_sample_dir(sample_dir: Path) -> None:
        required_files = (
            sample_dir / "contact_heatmap.ply",
            sample_dir / "contact_stats.npz",
            sample_dir / "summary.json",
        )
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise RuntimeError(
                f"GRAB sample directory is missing required files: {sample_dir}. "
                f"Missing: {missing}"
            )

    @staticmethod
    def _load_mesh(path: Path) -> trimesh.Trimesh:
        mesh = trimesh.load_mesh(path, process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected a single mesh in {path}, got {type(mesh).__name__}")
        if mesh.vertices.size == 0 or mesh.faces.size == 0:
            raise RuntimeError(f"Mesh is empty: {path}")
        return mesh

    @staticmethod
    def _compute_vertex_normals(mesh: trimesh.Trimesh) -> np.ndarray:
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        if normals.ndim != 2 or normals.shape[1] != 3:
            raise RuntimeError(
                f"Vertex normals must have shape (N, 3), got {normals.shape}"
            )
        if normals.shape[0] != mesh.vertices.shape[0]:
            raise RuntimeError(
                "Vertex-normal count does not match vertex count: "
                f"{normals.shape[0]} vs {mesh.vertices.shape[0]}"
            )
        return normals

    @staticmethod
    def _load_stats(path: Path) -> np.lib.npyio.NpzFile:
        return np.load(path, allow_pickle=True)

    @staticmethod
    def _load_summary(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise TypeError(f"Expected summary.json to contain an object: {path}")
        return data

    def _load_target_heatmap(
        self,
        stats: np.lib.npyio.NpzFile,
        num_vertices: int,
        stats_path: Path,
    ) -> np.ndarray:
        target_heatmap = self._require_array(stats, "contact_frequency", np.float32)
        if target_heatmap.ndim != 1:
            raise RuntimeError(
                f"contact_frequency must be 1D in {stats_path}, got {target_heatmap.shape}"
            )
        if target_heatmap.shape[0] != num_vertices:
            raise RuntimeError(
                "contact_frequency length does not match mesh vertex count in "
                f"{stats_path}: {target_heatmap.shape[0]} vs {num_vertices}"
            )
        if np.min(target_heatmap) < 0.0 or np.max(target_heatmap) > 1.0:
            raise RuntimeError(
                f"contact_frequency must lie in [0, 1] in {stats_path}"
            )
        return target_heatmap

    @staticmethod
    def _require_array(
        stats: np.lib.npyio.NpzFile,
        key: str,
        expected_dtype: np.dtype[Any] | type[np.generic],
    ) -> np.ndarray:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_stats.npz: {key}")
        array = stats[key]
        if not isinstance(array, np.ndarray):
            raise TypeError(f"Expected key {key} to be an ndarray, got {type(array).__name__}")
        if array.dtype != np.dtype(expected_dtype):
            raise RuntimeError(
                f"Key {key} has dtype {array.dtype}, expected {np.dtype(expected_dtype)}"
            )
        return array

    @staticmethod
    def _load_scalar_string(stats: np.lib.npyio.NpzFile, key: str) -> str:
        if key not in stats:
            raise KeyError(f"Missing required key in contact_stats.npz: {key}")
        value = stats[key]
        if not isinstance(value, np.ndarray):
            raise TypeError(f"Expected key {key} to be an ndarray, got {type(value).__name__}")
        if value.size != 1:
            raise RuntimeError(f"Key {key} must contain exactly one string value")
        scalar = value.reshape(-1)[0]
        if not isinstance(scalar, str):
            raise TypeError(f"Key {key} must contain a string, got {type(scalar).__name__}")
        return scalar
