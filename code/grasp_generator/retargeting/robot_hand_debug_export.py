from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.retargeting.mano_to_robot import (
    ManoToRobotRetargetConfig,
    ManoToRobotRetargetResult,
    ManoToRobotRetargeter,
)
from grasp_generator.retargeting.robot_hand_model import RobotHandSpec
from grasp_generator.retargeting.sharpa import create_sharpa_wave_right_spec
from grasp_generator.retargeting.sharpa import (
    sharpa_wave_right_global_orient_from_gripper_mano,
)


RobotHandSpecFactory = Callable[[], RobotHandSpec]


@dataclass(frozen=True)
class RobotHandDebugSpec:
    hand_type: str
    metadata_prefix: str
    spec_factory: RobotHandSpecFactory


@dataclass(frozen=True)
class RobotHandPrediction:
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    transl: np.ndarray
    color: tuple[int, int, int]
    init_global_orient: np.ndarray | None = None


ROBOT_HAND_DEBUG_SPECS: dict[str, RobotHandDebugSpec] = {
    "sharpa": RobotHandDebugSpec(
        hand_type="sharpa",
        metadata_prefix="sharpa",
        spec_factory=create_sharpa_wave_right_spec,
    ),
}


def supported_robot_hand_debug_types() -> tuple[str, ...]:
    return tuple(sorted(ROBOT_HAND_DEBUG_SPECS))


def create_robot_hand_debug_exporter(
    *,
    hand_type: str,
    mano_root: Path,
    mano_side: str,
    device: str,
    landmark_fit_steps: int = 300,
    flat_hand_mean: bool = False,
) -> RobotHandDebugExporter | None:
    if hand_type == "":
        return None
    debug_spec = ROBOT_HAND_DEBUG_SPECS.get(hand_type)
    if debug_spec is None:
        supported = ", ".join(supported_robot_hand_debug_types())
        raise ValueError(f"unsupported hand_type {hand_type!r}; supported: {supported}")
    robot_spec = debug_spec.spec_factory()
    retargeter = ManoToRobotRetargeter(
        robot_spec=robot_spec,
        config=ManoToRobotRetargetConfig(
            mano_root=mano_root,
            mano_side=mano_side,
            device=device,
            landmark_fit_steps=int(landmark_fit_steps),
            flat_hand_mean=bool(flat_hand_mean),
        ),
    )
    return RobotHandDebugExporter(
        debug_spec=debug_spec,
        robot_spec=robot_spec,
        retargeter=retargeter,
        urdf_path=robot_spec.urdf_path,
    )


class RobotHandDebugExporter:
    def __init__(
        self,
        *,
        debug_spec: RobotHandDebugSpec,
        retargeter: ManoToRobotRetargeter,
        urdf_path: Path,
        robot_spec: RobotHandSpec | None = None,
    ) -> None:
        self.debug_spec = debug_spec
        self.robot_spec = robot_spec or retargeter.robot_spec
        self.retargeter = retargeter
        self.mesh_exporter = UrdfVisualMeshExporter(urdf_path)

    def retarget_prediction(
        self,
        *,
        prediction: RobotHandPrediction,
        gripper_t_object: np.ndarray,
    ) -> ManoToRobotRetargetResult:
        with torch.enable_grad():
            return self.retargeter.retarget_sample(
                mano_global_orient=prediction.global_orient,
                mano_hand_pose=prediction.hand_pose,
                mano_betas=prediction.betas,
                mano_transl=prediction.transl,
                init_robot_global_orient=self._init_global_orient(
                    prediction=prediction,
                    gripper_t_object=gripper_t_object,
                ),
            )

    def export_robot_pose(
        self,
        *,
        output_dir: Path,
        name: str,
        joint_names: list[str],
        joints: np.ndarray,
        trans: np.ndarray,
        global_orient: np.ndarray,
        color: tuple[int, int, int],
        export_gripper: bool = True,
        gripper_t_object: np.ndarray | None = None,
    ) -> dict[str, Any]:
        prefix = self.debug_spec.metadata_prefix
        stem = (
            f"refined_{prefix}_{name.removeprefix('refined_')}"
            if name.startswith("refined_")
            else f"{prefix}_{name}"
        )
        vertices_object, faces = self.mesh_exporter.mesh_for_pose(
            joint_names=joint_names,
            joints=joints,
            trans=trans,
            global_orient=global_orient,
        )
        object_path = output_dir / f"{stem}_object.ply"
        write_colored_mesh_ply(
            object_path,
            vertices_object,
            faces,
            solid_colors(vertices_object.shape[0], color),
        )
        metadata: dict[str, Any] = {
            f"{prefix}_{name}_object_ply": object_path.as_posix(),
            f"{prefix}_{name}_robot_trans_object": np.asarray(trans).tolist(),
            f"{prefix}_{name}_robot_global_orient_object": np.asarray(
                global_orient
            ).tolist(),
            f"{prefix}_{name}_robot_joints": np.asarray(joints).tolist(),
        }
        if export_gripper:
            if gripper_t_object is None:
                raise ValueError("gripper_t_object is required when export_gripper is enabled")
            vertices_gripper = transform_points(gripper_t_object, vertices_object)
            gripper_path = output_dir / f"{prefix}_{name}_gripper.ply"
            write_colored_mesh_ply(
                gripper_path,
                vertices_gripper,
                faces,
                solid_colors(vertices_gripper.shape[0], color),
            )
            metadata[f"{prefix}_{name}_gripper_ply"] = gripper_path.as_posix()
        return metadata

    def export_predictions(
        self,
        *,
        output_dir: Path,
        gripper_t_object: np.ndarray,
        predictions: dict[str, RobotHandPrediction],
    ) -> dict[str, Any]:
        prefix = self.debug_spec.metadata_prefix
        metadata: dict[str, Any] = {
            "hand_type": self.debug_spec.hand_type,
        }
        for name, prediction in predictions.items():
            result = self.retarget_prediction(
                prediction=prediction,
                gripper_t_object=gripper_t_object,
            )
            metadata.update(
                self.export_robot_pose(
                    output_dir=output_dir,
                    name=name,
                    joint_names=result.robot_joint_names,
                    joints=result.robot_joints,
                    trans=result.robot_trans,
                    global_orient=result.robot_global_orient,
                    color=prediction.color,
                    gripper_t_object=gripper_t_object,
                )
            )
            metadata[f"{prefix}_{name}_fit_error"] = dict(result.fit_error)
        metadata[f"{prefix}_joint_names"] = list(self.retargeter.robot_joint_names)
        return metadata

    def _init_global_orient(
        self,
        *,
        prediction: RobotHandPrediction,
        gripper_t_object: np.ndarray,
    ) -> np.ndarray | None:
        if prediction.init_global_orient is not None:
            return prediction.init_global_orient
        if self.debug_spec.hand_type == "sharpa":
            return sharpa_wave_right_global_orient_from_gripper_mano(
                mano_global_orient_object=prediction.global_orient,
                gripper_t_object=gripper_t_object,
            )
        return None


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
                colors = None
                if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(vertices):
                    colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)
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
                        colors=colors,
                    )
                )
        return visuals


@dataclass(frozen=True)
class UrdfVisualMesh:
    link_name: str
    vertices: np.ndarray
    faces: np.ndarray
    origin: np.ndarray
    colors: np.ndarray | None = None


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


def resolve_urdf_mesh_path(urdf_path: Path, filename: str) -> Path:
    if filename.startswith("package://"):
        relative = filename.removeprefix("package://")
        parts = Path(relative).parts
        if len(parts) >= 2 and parts[0] == urdf_path.parent.name:
            relative = str(Path(*parts[1:]))
        return (urdf_path.parent / relative).resolve()
    path = Path(filename)
    if path.is_absolute():
        return path
    return (urdf_path.parent / path).resolve()


def origin_matrix(origin_element: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    if origin_element is None:
        return matrix
    xyz = parse_vector(origin_element.attrib.get("xyz", "0 0 0"), size=3)
    rpy = parse_vector(origin_element.attrib.get("rpy", "0 0 0"), size=3)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix().astype(np.float32)
    matrix[:3, 3] = xyz
    return matrix


def parse_vector(text: str, *, size: int) -> np.ndarray:
    values = np.asarray([float(value) for value in text.split()], dtype=np.float32)
    if values.shape != (size,):
        raise ValueError(f"expected {size} values, got {text!r}")
    return values


def apply_pose(
    points: np.ndarray,
    *,
    trans: np.ndarray,
    global_orient: np.ndarray,
) -> np.ndarray:
    rotation = Rotation.from_rotvec(global_orient).as_matrix().astype(np.float32)
    return (points @ rotation.T + trans.reshape(1, 3)).astype(np.float32)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], int(count), axis=0)
