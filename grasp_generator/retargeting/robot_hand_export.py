"""Build posed robot visual meshes for grasp execution outputs."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from grasp_generator.geometry import transform_points
from grasp_generator.retargeting.urdf import origin_matrix, parse_vector, resolve_urdf_mesh_path


class UrdfVisualMeshExporter:
    def __init__(self, urdf_path: Path) -> None:
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"URDF path does not exist: {self.urdf_path}")
        import pytorch_kinematics as pk

        self.chain = pk.build_chain_from_urdf(self.urdf_path.read_bytes())
        self.joint_names = list(self.chain.get_joint_parameter_names())
        self.visuals = self._load_visual_meshes()
        if not self.visuals:
            raise RuntimeError(f"No visual meshes found in URDF: {self.urdf_path}")

    def mesh_for_pose(
        self,
        *,
        joint_names: list[str],
        joints: np.ndarray,
        trans: np.ndarray,
        global_orient: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        joint_values = joints_in_chain_order(
            source_names=joint_names,
            source_values=joints,
            target_names=self.joint_names,
        )
        joint_t = torch.as_tensor(joint_values, dtype=torch.float32).reshape(
            1,
            len(self.joint_names),
        )
        fk_results = self.chain.forward_kinematics(joint_t)
        vertices_parts = []
        faces_parts = []
        vertex_offset = 0
        for visual in self.visuals:
            link_transform = (
                fk_results[visual.link_name].get_matrix()[0].detach().cpu().numpy()
            )
            vertices = transform_points(link_transform @ visual.origin, visual.vertices)
            vertices_parts.append(vertices)
            faces_parts.append(visual.faces + vertex_offset)
            vertex_offset += vertices.shape[0]
        vertices_local = np.concatenate(vertices_parts, axis=0).astype(np.float32)
        faces = np.concatenate(faces_parts, axis=0).astype(np.int64)
        return apply_pose(
            vertices_local,
            trans=np.asarray(trans, dtype=np.float32).reshape(3),
            global_orient=np.asarray(global_orient, dtype=np.float32).reshape(3),
        ), faces

    def _load_visual_meshes(self) -> list[UrdfVisualMesh]:
        import trimesh

        root = ET.parse(self.urdf_path).getroot()
        visuals: list[UrdfVisualMesh] = []
        for link_element in root.findall("link"):
            link_name = str(link_element.attrib["name"])
            for visual_element in link_element.findall("visual"):
                mesh_element = visual_element.find("geometry/mesh")
                if mesh_element is None:
                    continue
                filename = mesh_element.attrib.get("filename")
                if not filename:
                    continue
                mesh_path = resolve_urdf_mesh_path(self.urdf_path, filename)
                mesh = trimesh.load_mesh(mesh_path, process=False)
                if isinstance(mesh, trimesh.Scene):
                    mesh = mesh.dump(concatenate=True)
                vertices = np.asarray(mesh.vertices, dtype=np.float32)
                scale_text = mesh_element.attrib.get("scale")
                if scale_text:
                    scale = parse_vector(scale_text, size=3)
                    vertices = vertices * scale.reshape(1, 3)
                visuals.append(
                    UrdfVisualMesh(
                        link_name=link_name,
                        vertices=vertices,
                        faces=np.asarray(mesh.faces, dtype=np.int64),
                        origin=origin_matrix(visual_element.find("origin")),
                    )
                )
        return visuals


@dataclass(frozen=True)
class UrdfVisualMesh:
    link_name: str
    vertices: np.ndarray
    faces: np.ndarray
    origin: np.ndarray


def joints_in_chain_order(
    *,
    source_names: list[str],
    source_values: np.ndarray,
    target_names: list[str],
) -> np.ndarray:
    source_values = np.asarray(source_values, dtype=np.float32).reshape(len(source_names))
    value_by_name = dict(zip(source_names, source_values))
    missing = [name for name in target_names if name not in value_by_name]
    if missing:
        raise ValueError(f"missing joint values for URDF chain joints: {missing}")
    return np.asarray([value_by_name[name] for name in target_names], dtype=np.float32)


def apply_pose(
    points: np.ndarray,
    *,
    trans: np.ndarray,
    global_orient: np.ndarray,
) -> np.ndarray:
    rotation = Rotation.from_rotvec(global_orient).as_matrix().astype(np.float32)
    return (points @ rotation.T + trans.reshape(1, 3)).astype(np.float32)


def solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)
