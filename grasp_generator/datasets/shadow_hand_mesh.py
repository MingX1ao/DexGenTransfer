from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class HandMesh:
    vertices: np.ndarray
    faces: np.ndarray


class ShadowHandMeshBuilder:
    def __init__(self, dexgraspnet_root: Path, *, device: str = "cpu") -> None:
        self.dexgraspnet_root = Path(dexgraspnet_root).resolve()
        self.device = torch.device(device)
        pykin_root = self.dexgraspnet_root / "thirdparty" / "pytorch_kinematics"
        if not pykin_root.is_dir():
            raise FileNotFoundError(f"missing pytorch_kinematics: {pykin_root}")
        if str(pykin_root) not in sys.path:
            sys.path.insert(0, str(pykin_root))
        import pytorch_kinematics as pk

        self.mjcf_path = (
            self.dexgraspnet_root
            / "grasp_generation"
            / "mjcf"
            / "shadow_hand_wrist_free.xml"
        )
        if not self.mjcf_path.is_file():
            raise FileNotFoundError(f"missing Shadow Hand MJCF: {self.mjcf_path}")
        old_cwd = Path.cwd()
        try:
            os.chdir(self.mjcf_path.parent.parent)
            self.chain = pk.build_chain_from_mjcf(self.mjcf_path.read_text()).to(
                dtype=torch.float,
                device=self.device,
            )
        finally:
            os.chdir(old_cwd)
        self.link_meshes = self._build_link_meshes()

    def mesh_from_hand_pose(self, hand_pose: np.ndarray) -> HandMesh:
        hand_pose = np.asarray(hand_pose, dtype=np.float32).reshape(-1)
        expected_dim = 3 + 6 + len(self.chain.get_joint_parameter_names())
        if hand_pose.shape != (expected_dim,):
            raise ValueError(f"hand_pose must have shape ({expected_dim},), got {hand_pose.shape}")
        translation = hand_pose[:3]
        rotation = _rotation_from_ortho6d(hand_pose[3:9])
        joint_values = torch.as_tensor(
            hand_pose[9:][None, :],
            dtype=torch.float32,
            device=self.device,
        )
        status = self.chain.forward_kinematics(joint_values)
        vertices_out: list[np.ndarray] = []
        faces_out: list[np.ndarray] = []
        vertex_offset = 0
        for link_name, link_mesh in self.link_meshes.items():
            if link_name not in status:
                raise ValueError(f"FK status missing link: {link_name}")
            local_vertices = torch.as_tensor(
                link_mesh.vertices,
                dtype=torch.float32,
                device=self.device,
            )
            transformed = status[link_name].transform_points(local_vertices)
            if transformed.ndim == 3:
                transformed = transformed[0]
            vertices = transformed.detach().cpu().numpy().astype(np.float32)
            vertices = vertices @ rotation.T + translation
            vertices_out.append(vertices.astype(np.float32))
            faces_out.append(link_mesh.faces.astype(np.int64) + vertex_offset)
            vertex_offset += vertices.shape[0]
        return HandMesh(
            vertices=np.concatenate(vertices_out, axis=0),
            faces=np.concatenate(faces_out, axis=0),
        )

    def landmarks_from_hand_pose(self, hand_pose: np.ndarray) -> dict[str, np.ndarray]:
        hand_pose = np.asarray(hand_pose, dtype=np.float32).reshape(-1)
        expected_dim = 3 + 6 + len(self.chain.get_joint_parameter_names())
        if hand_pose.shape != (expected_dim,):
            raise ValueError(f"hand_pose must have shape ({expected_dim},), got {hand_pose.shape}")
        translation = hand_pose[:3]
        rotation = _rotation_from_ortho6d(hand_pose[3:9])
        joint_values = torch.as_tensor(
            hand_pose[9:][None, :],
            dtype=torch.float32,
            device=self.device,
        )
        status = self.chain.forward_kinematics(joint_values)
        landmark_specs = {
            "palm": ("robot0:palm", (0.0, 0.0, 0.0)),
            "thumb_middle": ("robot0:thmiddle", (0.0, 0.0, 0.0)),
            "thumb_distal": ("robot0:thdistal", (0.0, 0.0, 0.0)),
            "thumb_tip": ("robot0:thdistal", (0.0, 0.0, 0.0275)),
            "index_middle": ("robot0:ffmiddle", (0.0, 0.0, 0.0)),
            "index_distal": ("robot0:ffdistal", (0.0, 0.0, 0.0)),
            "index_tip": ("robot0:ffdistal", (0.0, 0.0, 0.026)),
            "middle_middle": ("robot0:mfmiddle", (0.0, 0.0, 0.0)),
            "middle_distal": ("robot0:mfdistal", (0.0, 0.0, 0.0)),
            "middle_tip": ("robot0:mfdistal", (0.0, 0.0, 0.026)),
            "ring_middle": ("robot0:rfmiddle", (0.0, 0.0, 0.0)),
            "ring_distal": ("robot0:rfdistal", (0.0, 0.0, 0.0)),
            "ring_tip": ("robot0:rfdistal", (0.0, 0.0, 0.026)),
            "pinky_middle": ("robot0:lfmiddle", (0.0, 0.0, 0.0)),
            "pinky_distal": ("robot0:lfdistal", (0.0, 0.0, 0.0)),
            "pinky_tip": ("robot0:lfdistal", (0.0, 0.0, 0.026)),
        }
        landmarks: dict[str, np.ndarray] = {}
        for landmark_name, (link_name, local_offset) in landmark_specs.items():
            if link_name not in status:
                raise ValueError(f"FK status missing link: {link_name}")
            local_point = torch.as_tensor(
                [local_offset],
                dtype=torch.float32,
                device=self.device,
            )
            point = status[link_name].transform_points(local_point)
            if point.ndim == 3:
                point = point[0]
            point_np = point.detach().cpu().numpy().reshape(3).astype(np.float32)
            landmarks[landmark_name] = (point_np @ rotation.T + translation).astype(np.float32)
        return landmarks

    def landmarks_from_hand_poses(self, hand_poses: np.ndarray) -> np.ndarray:
        hand_poses = np.asarray(hand_poses, dtype=np.float32)
        expected_dim = 3 + 6 + len(self.chain.get_joint_parameter_names())
        if hand_poses.ndim != 2 or hand_poses.shape[1] != expected_dim:
            raise ValueError(
                f"hand_poses must have shape (B, {expected_dim}), got {hand_poses.shape}"
            )
        translations = torch.as_tensor(
            hand_poses[:, :3],
            dtype=torch.float32,
            device=self.device,
        )
        rotations = _rotation_from_ortho6d_batch_torch(
            torch.as_tensor(hand_poses[:, 3:9], dtype=torch.float32, device=self.device)
        )
        joint_values = torch.as_tensor(
            hand_poses[:, 9:],
            dtype=torch.float32,
            device=self.device,
        )
        status = self.chain.forward_kinematics(joint_values)
        landmark_specs = (
            ("robot0:palm", (0.0, 0.0, 0.0)),
            ("robot0:thmiddle", (0.0, 0.0, 0.0)),
            ("robot0:thdistal", (0.0, 0.0, 0.0)),
            ("robot0:thdistal", (0.0, 0.0, 0.0275)),
            ("robot0:ffmiddle", (0.0, 0.0, 0.0)),
            ("robot0:ffdistal", (0.0, 0.0, 0.0)),
            ("robot0:ffdistal", (0.0, 0.0, 0.026)),
            ("robot0:mfmiddle", (0.0, 0.0, 0.0)),
            ("robot0:mfdistal", (0.0, 0.0, 0.0)),
            ("robot0:mfdistal", (0.0, 0.0, 0.026)),
            ("robot0:rfmiddle", (0.0, 0.0, 0.0)),
            ("robot0:rfdistal", (0.0, 0.0, 0.0)),
            ("robot0:rfdistal", (0.0, 0.0, 0.026)),
            ("robot0:lfmiddle", (0.0, 0.0, 0.0)),
            ("robot0:lfdistal", (0.0, 0.0, 0.0)),
            ("robot0:lfdistal", (0.0, 0.0, 0.026)),
        )
        points = []
        for link_name, local_offset in landmark_specs:
            if link_name not in status:
                raise ValueError(f"FK status missing link: {link_name}")
            local_point = torch.as_tensor(
                [[local_offset]],
                dtype=torch.float32,
                device=self.device,
            ).expand(hand_poses.shape[0], -1, -1)
            point = status[link_name].transform_points(local_point)
            if point.ndim == 2:
                point = point.unsqueeze(1)
            point = point[:, 0, :]
            point = torch.bmm(point.unsqueeze(1), rotations.transpose(1, 2)).squeeze(1)
            points.append(point + translations)
        return torch.stack(points, dim=1).detach().cpu().numpy().astype(np.float32)

    def minimum_vertex_z_from_hand_poses(self, hand_poses: np.ndarray) -> np.ndarray:
        """Return the lowest world-frame visual-mesh vertex for each hand pose."""
        hand_poses = np.asarray(hand_poses, dtype=np.float32)
        expected_dim = 3 + 6 + len(self.chain.get_joint_parameter_names())
        if hand_poses.ndim != 2 or hand_poses.shape[1] != expected_dim:
            raise ValueError(
                f"hand_poses must have shape (B, {expected_dim}), got {hand_poses.shape}"
            )
        translations = torch.as_tensor(
            hand_poses[:, :3],
            dtype=torch.float32,
            device=self.device,
        )
        rotations = _rotation_from_ortho6d_batch_torch(
            torch.as_tensor(hand_poses[:, 3:9], dtype=torch.float32, device=self.device)
        )
        joint_values = torch.as_tensor(
            hand_poses[:, 9:],
            dtype=torch.float32,
            device=self.device,
        )
        status = self.chain.forward_kinematics(joint_values)
        minimum_z = torch.full(
            (hand_poses.shape[0],),
            torch.inf,
            dtype=torch.float32,
            device=self.device,
        )
        for link_name, link_mesh in self.link_meshes.items():
            if link_name not in status:
                raise ValueError(f"FK status missing link: {link_name}")
            local_vertices = torch.as_tensor(
                link_mesh.vertices,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0).expand(hand_poses.shape[0], -1, -1)
            vertices = status[link_name].transform_points(local_vertices)
            vertices = torch.bmm(vertices, rotations.transpose(1, 2))
            link_minimum_z = vertices[:, :, 2].amin(dim=1) + translations[:, 2]
            minimum_z = torch.minimum(minimum_z, link_minimum_z)
        return minimum_z.detach().cpu().numpy().astype(np.float32)

    def _build_link_meshes(self) -> dict[str, HandMesh]:
        meshes: dict[str, HandMesh] = {}

        def recurse(body: object) -> None:
            visuals = body.link.visuals
            if len(visuals) > 0:
                link_vertices: list[np.ndarray] = []
                link_faces: list[np.ndarray] = []
                vertex_offset = 0
                for visual in visuals:
                    vertices, faces = _visual_mesh(visual)
                    vertices_tensor = torch.as_tensor(
                        vertices,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    transformed = visual.offset.to(self.device).transform_points(vertices_tensor)
                    vertices_np = transformed.detach().cpu().numpy().astype(np.float32)
                    link_vertices.append(vertices_np)
                    link_faces.append(faces.astype(np.int64) + vertex_offset)
                    vertex_offset += vertices_np.shape[0]
                meshes[body.link.name] = HandMesh(
                    vertices=np.concatenate(link_vertices, axis=0),
                    faces=np.concatenate(link_faces, axis=0),
                )
            for child in body.children:
                recurse(child)

        recurse(self.chain._root)
        if not meshes:
            raise ValueError("Shadow Hand MJCF produced no visual meshes")
        return meshes


def _visual_mesh(visual: object) -> tuple[np.ndarray, np.ndarray]:
    geom_type = str(visual.geom_type)
    if geom_type == "box":
        half_extents = np.asarray(visual.geom_param.detach().cpu().numpy(), dtype=np.float32)
        return _box_mesh(half_extents)
    if geom_type == "capsule":
        radius, half_height = np.asarray(visual.geom_param.detach().cpu().numpy(), dtype=np.float32)
        return _capsule_mesh(float(radius), float(half_height))
    raise ValueError(f"unsupported Shadow Hand visual geom_type: {geom_type}")


def _box_mesh(half_extents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = half_extents.astype(np.float32)
    vertices = np.asarray(
        [
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _capsule_mesh(
    radius: float,
    half_height: float,
    *,
    radial_segments: int = 12,
    cap_segments: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    if radius <= 0.0 or half_height <= 0.0:
        raise ValueError("capsule radius and half_height must be positive")
    rings: list[tuple[float, float]] = []
    rings.append((0.0, -half_height - radius))
    for index in range(1, cap_segments + 1):
        phi = -0.5 * np.pi + index * (0.5 * np.pi / cap_segments)
        rings.append((radius * np.cos(phi), -half_height + radius * np.sin(phi)))
    rings.append((radius, half_height))
    for index in range(1, cap_segments):
        phi = index * (0.5 * np.pi / cap_segments)
        rings.append((radius * np.cos(phi), half_height + radius * np.sin(phi)))
    rings.append((0.0, half_height + radius))

    vertices: list[list[float]] = []
    ring_indices: list[list[int]] = []
    for ring_radius, z in rings:
        if ring_radius <= 1e-8:
            ring_indices.append([len(vertices)])
            vertices.append([0.0, 0.0, z])
            continue
        indices = []
        for segment in range(radial_segments):
            theta = 2.0 * np.pi * segment / radial_segments
            indices.append(len(vertices))
            vertices.append([ring_radius * np.cos(theta), ring_radius * np.sin(theta), z])
        ring_indices.append(indices)

    faces: list[list[int]] = []
    for lower, upper in zip(ring_indices[:-1], ring_indices[1:]):
        if len(lower) == 1:
            center = lower[0]
            for segment in range(radial_segments):
                faces.append([center, upper[segment], upper[(segment + 1) % radial_segments]])
        elif len(upper) == 1:
            center = upper[0]
            for segment in range(radial_segments):
                faces.append([lower[segment], center, lower[(segment + 1) % radial_segments]])
        else:
            for segment in range(radial_segments):
                a = lower[segment]
                b = lower[(segment + 1) % radial_segments]
                c = upper[segment]
                d = upper[(segment + 1) % radial_segments]
                faces.append([a, c, b])
                faces.append([b, c, d])

    vertices_np = np.asarray(vertices, dtype=np.float32)
    faces_np = np.asarray(faces, dtype=np.int64)
    vertices_np[:, 2] -= np.float32(half_height)
    return vertices_np, faces_np


def _rotation_from_ortho6d(rot6d: np.ndarray) -> np.ndarray:
    x_raw = np.asarray(rot6d[:3], dtype=np.float32)
    y_raw = np.asarray(rot6d[3:6], dtype=np.float32)
    x_vec = _normalize(x_raw)
    y_vec = _normalize(y_raw)
    middle = _normalize(x_vec + y_vec)
    orthmid = _normalize(x_vec - y_vec)
    x_vec = _normalize(middle + orthmid)
    y_vec = _normalize(middle - orthmid)
    z_vec = _normalize(np.cross(x_vec, y_vec))
    return np.stack([x_vec, y_vec, z_vec], axis=1).astype(np.float32)


def _rotation_from_ortho6d_batch_torch(rot6d: torch.Tensor) -> torch.Tensor:
    x_raw = rot6d[:, :3]
    y_raw = rot6d[:, 3:6]
    x_vec = torch.nn.functional.normalize(x_raw, dim=1, eps=1e-8)
    y_vec = torch.nn.functional.normalize(y_raw, dim=1, eps=1e-8)
    middle = torch.nn.functional.normalize(x_vec + y_vec, dim=1, eps=1e-8)
    orthmid = torch.nn.functional.normalize(x_vec - y_vec, dim=1, eps=1e-8)
    x_vec = torch.nn.functional.normalize(middle + orthmid, dim=1, eps=1e-8)
    y_vec = torch.nn.functional.normalize(middle - orthmid, dim=1, eps=1e-8)
    z_vec = torch.nn.functional.normalize(torch.cross(x_vec, y_vec, dim=1), dim=1, eps=1e-8)
    return torch.stack([x_vec, y_vec, z_vec], dim=2)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("cannot normalize near-zero vector")
    return (vector / np.float32(norm)).astype(np.float32)
