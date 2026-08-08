from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import trimesh
from mani_skill import ASSET_DIR
from mani_skill.utils.io_utils import load_json


@dataclass(frozen=True)
class MeshQuery:
    closest_points_world: torch.Tensor
    inward_normals_world: torch.Tensor
    distances_m: torch.Tensor
    penetration_depths_m: torch.Tensor


@dataclass(frozen=True)
class _DeviceGeometry:
    surface_points: torch.Tensor
    surface_normals: torch.Tensor
    convex_face_points: tuple[torch.Tensor, ...]
    convex_face_normals: tuple[torch.Tensor, ...]


class YcbCollisionGeometry:
    surface_sample_count = 16384

    def __init__(self, model_id: str, mesh: trimesh.Trimesh) -> None:
        self.model_id = model_id
        surface_points, face_ids = trimesh.sample.sample_surface(
            mesh, self.surface_sample_count, seed=0
        )
        self._surface_points = surface_points.astype(np.float32)
        self._surface_normals = mesh.face_normals[face_ids].astype(np.float32)
        convex_parts = []
        for part in mesh.split(only_watertight=False):
            centered = part.vertices - part.vertices.mean(axis=0, keepdims=True)
            if len(part.vertices) >= 4 and np.linalg.matrix_rank(centered) == 3:
                convex_parts.append(part.convex_hull)
        if not convex_parts:
            convex_parts = [mesh.convex_hull]
        self._convex_face_points = tuple(
            part.triangles_center.astype(np.float32) for part in convex_parts
        )
        self._convex_face_normals = tuple(
            part.face_normals.astype(np.float32) for part in convex_parts
        )
        self._device_cache: dict[str, _DeviceGeometry] = {}

    def query(
        self,
        points_world: torch.Tensor,
        object_pose_world: np.ndarray | torch.Tensor,
    ) -> MeshQuery:
        points_world = points_world.reshape(-1, 3)
        device_geometry = self._to_device(points_world.device)
        pose = torch.as_tensor(
            object_pose_world, dtype=points_world.dtype, device=points_world.device
        ).reshape(4, 4)
        rotation = pose[:3, :3]
        translation = pose[:3, 3]
        points_local = (points_world - translation) @ rotation

        distances, indices = torch.cdist(
            points_local.unsqueeze(0),
            device_geometry.surface_points.unsqueeze(0),
        )[0].min(dim=1)
        closest_local = device_geometry.surface_points[indices]
        outward_local = device_geometry.surface_normals[indices]

        penetration = torch.zeros_like(distances)
        for face_points, face_normals in zip(
            device_geometry.convex_face_points,
            device_geometry.convex_face_normals,
        ):
            plane_distances = torch.einsum(
                "nfd,fd->nf",
                points_local[:, None, :] - face_points[None, :, :],
                face_normals,
            )
            max_plane_distance = plane_distances.max(dim=1).values
            part_penetration = torch.where(
                max_plane_distance <= 1e-5,
                -max_plane_distance,
                torch.zeros_like(max_plane_distance),
            )
            penetration = torch.maximum(penetration, part_penetration)

        return MeshQuery(
            closest_points_world=closest_local @ rotation.T + translation,
            inward_normals_world=-outward_local @ rotation.T,
            distances_m=distances,
            penetration_depths_m=penetration,
        )

    def _to_device(self, device: torch.device) -> _DeviceGeometry:
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = _DeviceGeometry(
                surface_points=torch.as_tensor(
                    self._surface_points, dtype=torch.float32, device=device
                ),
                surface_normals=torch.as_tensor(
                    self._surface_normals, dtype=torch.float32, device=device
                ),
                convex_face_points=tuple(
                    torch.as_tensor(value, dtype=torch.float32, device=device)
                    for value in self._convex_face_points
                ),
                convex_face_normals=tuple(
                    torch.as_tensor(value, dtype=torch.float32, device=device)
                    for value in self._convex_face_normals
                ),
            )
            self._device_cache[key] = cached
        return cached


@lru_cache(maxsize=None)
def load_ycb_collision_geometry(model_id: str) -> YcbCollisionGeometry:
    metadata_path = ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"
    metadata = load_json(metadata_path)[model_id]
    mesh_path = (
        ASSET_DIR
        / "assets/mani_skill2_ycb/models"
        / model_id
        / "collision.ply"
    )
    mesh = trimesh.load_mesh(mesh_path, process=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected a triangle mesh at {mesh_path}, got {type(mesh)}")
    mesh.apply_scale(float(metadata.get("scales", [1.0])[0]))
    return YcbCollisionGeometry(model_id, mesh)


def current_ycb_model_id(env) -> str:
    actors = env.unwrapped._objs
    if len(actors) != 1:
        raise ValueError(f"expected one YCB actor, got {len(actors)}")
    name = str(actors[0].name)
    model_id, separator, scene_index = name.rpartition("-")
    if not separator or not scene_index.isdigit():
        raise ValueError(f"cannot parse YCB model id from actor name {name!r}")
    return model_id


def current_object_pose_world(env) -> np.ndarray:
    matrix = env.unwrapped.obj.pose.to_transformation_matrix()
    if hasattr(matrix, "detach"):
        matrix = matrix.detach().cpu().numpy()
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (1, 4, 4):
        raise ValueError(f"expected one object pose, got shape {matrix.shape}")
    return matrix[0]
