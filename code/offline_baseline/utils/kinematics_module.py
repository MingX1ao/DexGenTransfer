from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pytorch_kinematics as pk
import torch
import torch.nn.functional as F
import trimesh

from utils.validation import (
    validate_finite_scalar,
    validate_same_device,
    validate_torch_tensor,
    validate_vector_batch_pair,
)


HAND_ASSET_ROOT = Path("data/HandsAndObejects/hands")


@dataclass(frozen=True)
class HandKinematicsOutput:
    collision_points: torch.Tensor
    contact_points: torch.Tensor
    collision_point_link_ids: torch.Tensor
    self_collision_exempt_mask: torch.Tensor
    link_point_counts: torch.Tensor
    contact_link_point_counts: torch.Tensor

    @property
    def hand_points(self) -> torch.Tensor:
        return self.collision_points


@dataclass(frozen=True)
class ContactSurfaceSpec:
    palm_link_name: str
    cavity_point_in_palm: tuple[float, float, float]
    contact_link_names: tuple[str, ...]
    contact_point_fractions: dict[str, float]


@dataclass(frozen=True)
class JointLimits:
    joint_names: list[str]
    lower: torch.Tensor
    upper: torch.Tensor


class HandKinematics:
    def __init__(self, urdf_path: str | Path) -> None:
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF path does not exist: {self.urdf_path}")
        if self.urdf_path.suffix.lower() != ".urdf":
            raise ValueError(f"Expected a .urdf file, got: {self.urdf_path}")

        urdf_bytes = self.urdf_path.read_bytes()
        self.chain = pk.build_chain_from_urdf(urdf_bytes)
        self.urdf_dir = self.urdf_path.parent
        self.joint_names = self.chain.get_joint_parameter_names()
        if not self.joint_names:
            raise RuntimeError(f"No actuated joints found in URDF: {self.urdf_path}")

        self.link_points, self.link_normals, self.link_point_counts = self._load_link_points()
        self.link_names = tuple(self.link_points.keys())
        self.link_name_to_index = {
            link_name: index for index, link_name in enumerate(self.link_names)
        }
        self.collision_point_link_ids = self._build_collision_point_link_ids()
        self.joint_limits = self._load_joint_limits()
        self.contact_surface_spec = self._build_contact_surface_spec()
        self.contact_link_point_counts = self._build_contact_link_point_counts()
        self.self_collision_exempt_mask = self._build_self_collision_exempt_mask()
        self._device = torch.device("cpu")
        self._dtype = torch.float32

    def num_joints(self) -> int:
        return len(self.joint_names)

    def to(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "HandKinematics":
        target_device = device or self._device
        target_dtype = dtype or self._dtype
        self.chain = self.chain.to(device=target_device, dtype=target_dtype)
        self.link_points = {
            name: points.to(device=target_device, dtype=target_dtype)
            for name, points in self.link_points.items()
        }
        self.link_normals = {
            name: normals.to(device=target_device, dtype=target_dtype)
            for name, normals in self.link_normals.items()
        }
        self.link_point_counts = self.link_point_counts.to(device=target_device)
        self.contact_link_point_counts = self.contact_link_point_counts.to(device=target_device)
        self.collision_point_link_ids = self.collision_point_link_ids.to(device=target_device)
        self.self_collision_exempt_mask = self.self_collision_exempt_mask.to(
            device=target_device
        )
        self.joint_limits = JointLimits(
            joint_names=self.joint_limits.joint_names,
            lower=self.joint_limits.lower.to(device=target_device, dtype=target_dtype),
            upper=self.joint_limits.upper.to(device=target_device, dtype=target_dtype),
        )
        self._device = target_device
        self._dtype = target_dtype
        return self

    def forward(
        self,
        trans: torch.Tensor,
        rot6d: torch.Tensor,
        joints: torch.Tensor,
    ) -> HandKinematicsOutput:
        validate_torch_tensor("trans", trans, ndim=2)
        validate_torch_tensor("rot6d", rot6d, ndim=2)
        validate_torch_tensor("joints", joints, ndim=2)
        if trans.shape[1] != 3:
            raise ValueError(f"trans must have shape (B, 3), got {tuple(trans.shape)}")
        if rot6d.shape[1] != 6:
            raise ValueError(f"rot6d must have shape (B, 6), got {tuple(rot6d.shape)}")
        if joints.shape[1] != self.num_joints():
            raise ValueError(
                f"joints width must match URDF joint count {self.num_joints()}, "
                f"got {joints.shape[1]}"
            )
        if trans.shape[0] != rot6d.shape[0] or trans.shape[0] != joints.shape[0]:
            raise ValueError(
                "trans, rot6d, and joints must share the same batch size, got "
                f"{trans.shape[0]}, {rot6d.shape[0]}, {joints.shape[0]}"
            )
        validate_same_device(("trans", trans), ("rot6d", rot6d), ("joints", joints))

        rotation = pk.rotation_6d_to_matrix(rot6d)
        fk_results = self.chain.forward_kinematics(joints)
        cavity_center = self._compute_cavity_center(
            fk_results,
            rotation=rotation,
            trans=trans,
            dtype=trans.dtype,
            device=trans.device,
        )

        base_counts = self.link_point_counts.to(device=trans.device)
        contact_counts = self.contact_link_point_counts.to(device=trans.device)

        collision_points = []
        contact_points = []
        for link_name, local_points in self.link_points.items():
            if local_points.numel() == 0:
                continue
            if link_name not in fk_results:
                raise KeyError(f"Link {link_name} is missing from forward_kinematics results")

            link_transform = fk_results[link_name]
            local_points = local_points.to(device=trans.device, dtype=trans.dtype)
            local_normals = self.link_normals[link_name].to(device=trans.device, dtype=trans.dtype)
            batch_link_points = local_points.unsqueeze(0).expand(trans.shape[0], -1, -1)
            batch_link_normals = local_normals.unsqueeze(0).expand(trans.shape[0], -1, -1)

            link_world_points = self._transform_link_points(
                link_transform,
                batch_link_points,
                rotation=rotation,
                trans=trans,
            )
            link_world_normals = self._transform_link_normals(
                link_transform,
                batch_link_normals,
                rotation=rotation,
            )
            collision_points.append(link_world_points)

            if link_name in self.contact_surface_spec.contact_link_names:
                selected = self._select_contact_points(
                    link_name,
                    link_world_points=link_world_points,
                    link_world_normals=link_world_normals,
                    cavity_center=cavity_center,
                )
                contact_points.append(selected)

        if not collision_points:
            raise RuntimeError(f"No link points were loaded from URDF meshes: {self.urdf_path}")
        if not contact_points:
            raise RuntimeError(
                f"No contact points were selected for hand model: {self.urdf_path}"
            )

        collision_points_tensor = torch.cat(collision_points, dim=1)
        contact_points_tensor = torch.cat(contact_points, dim=1)
        return HandKinematicsOutput(
            collision_points=collision_points_tensor,
            contact_points=contact_points_tensor,
            collision_point_link_ids=self.collision_point_link_ids.to(device=trans.device),
            self_collision_exempt_mask=self.self_collision_exempt_mask.to(device=trans.device),
            link_point_counts=base_counts,
            contact_link_point_counts=contact_counts,
        )

    def get_joint_limits(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> JointLimits:
        lower = self.joint_limits.lower
        upper = self.joint_limits.upper
        if device is not None or dtype is not None:
            lower = lower.to(device=device or lower.device, dtype=dtype or lower.dtype)
            upper = upper.to(device=device or upper.device, dtype=dtype or upper.dtype)
        return JointLimits(
            joint_names=list(self.joint_limits.joint_names),
            lower=lower,
            upper=upper,
        )

    def get_neutral_joints(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        joint_limits = self.get_joint_limits(device=device, dtype=dtype)
        return 0.5 * (joint_limits.lower + joint_limits.upper)

    def get_straight_joints(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        joint_limits = self.get_joint_limits(device=device, dtype=dtype)
        zeros = torch.zeros_like(joint_limits.lower)
        return torch.clamp(zeros, min=joint_limits.lower, max=joint_limits.upper)

    def get_relaxed_open_joints(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        joint_limits = self.get_joint_limits(device=device, dtype=dtype)
        if self.urdf_path.name != "shadow_hand_right.urdf":
            return self.get_straight_joints(device=device, dtype=dtype)

        seed_by_name = {
            "WRJ2": 0.0,
            "WRJ1": 0.0,
            "FFJ4": 0.0,
            "FFJ3": 0.20,
            "FFJ2": 0.20,
            "FFJ1": 0.20,
            "MFJ4": 0.0,
            "MFJ3": 0.20,
            "MFJ2": 0.20,
            "MFJ1": 0.20,
            "RFJ4": 0.0,
            "RFJ3": 0.20,
            "RFJ2": 0.20,
            "RFJ1": 0.20,
            "LFJ5": 0.10,
            "LFJ4": 0.0,
            "LFJ3": 0.20,
            "LFJ2": 0.20,
            "LFJ1": 0.20,
            "THJ5": -0.10,
            "THJ4": 0.20,
            "THJ3": 0.0,
            "THJ2": -0.15,
            "THJ1": 0.20,
        }

        seed = torch.zeros_like(joint_limits.lower)
        for index, joint_name in enumerate(joint_limits.joint_names):
            if joint_name not in seed_by_name:
                raise KeyError(
                    "Missing relaxed-open seed value for Shadow Hand joint: "
                    f"{joint_name}"
                )
            seed[index] = seed_by_name[joint_name]
        return torch.clamp(seed, min=joint_limits.lower, max=joint_limits.upper)

    def estimate_palm_length(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        palm_link = self.contact_surface_spec.palm_link_name
        if palm_link not in self.link_points:
            raise KeyError(f"Palm link {palm_link} is missing from loaded link points")

        palm_points = self.link_points[palm_link]
        palm_points = palm_points.to(
            device=device or palm_points.device,
            dtype=dtype or palm_points.dtype,
        )
        centered = palm_points - palm_points.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        principal_axis = vh[0]
        projections = centered @ principal_axis
        return projections.max() - projections.min()

    def estimate_local_contact_direction(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device = device or self._device
        target_dtype = dtype or self._dtype
        neutral_joints = self.get_neutral_joints(device=target_device, dtype=target_dtype)
        trans = torch.zeros((1, 3), dtype=target_dtype, device=target_device)
        rot6d = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
            dtype=target_dtype,
            device=target_device,
        )
        output = self.forward(trans, rot6d, neutral_joints.unsqueeze(0))
        contact_center = output.contact_points[0].mean(dim=0)
        return F.normalize(contact_center, dim=0, eps=1e-8)

    def _load_link_points(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        link_points: dict[str, torch.Tensor] = {}
        link_normals: dict[str, torch.Tensor] = {}
        link_counts: list[int] = []

        for link_element in root.findall("link"):
            link_name = link_element.attrib["name"]
            visual_geometry = self._load_visual_points(link_element)
            if visual_geometry is None:
                continue
            visual_points, visual_normals = visual_geometry
            link_points[link_name] = visual_points
            link_normals[link_name] = visual_normals
            link_counts.append(visual_points.shape[0])

        if not link_points:
            raise RuntimeError(f"No visual mesh points could be loaded from URDF: {self.urdf_path}")
        return link_points, link_normals, torch.tensor(link_counts, dtype=torch.int64)

    def _build_collision_point_link_ids(self) -> torch.Tensor:
        collision_point_link_ids: list[torch.Tensor] = []
        for link_index, link_name in enumerate(self.link_names):
            num_points = self.link_points[link_name].shape[0]
            collision_point_link_ids.append(
                torch.full((num_points,), link_index, dtype=torch.int64)
            )
        return torch.cat(collision_point_link_ids, dim=0)

    def _load_visual_points(
        self,
        link_element: ET.Element,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        collected_points: list[torch.Tensor] = []
        collected_normals: list[torch.Tensor] = []

        for visual in link_element.findall("visual"):
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            mesh = geometry.find("mesh")
            if mesh is None:
                continue

            mesh_filename = mesh.attrib.get("filename")
            if mesh_filename is None:
                raise RuntimeError(
                    f"Mesh filename missing in link {link_element.attrib['name']} of {self.urdf_path}"
                )
            mesh_path = self.urdf_dir / mesh_filename
            if not mesh_path.exists():
                raise FileNotFoundError(f"Referenced mesh does not exist: {mesh_path}")

            scale = _parse_xyz(mesh.attrib.get("scale", "1 1 1"))
            origin = visual.find("origin")
            visual_xyz = _parse_xyz(origin.attrib.get("xyz", "0 0 0")) if origin is not None else torch.zeros(3)
            visual_rpy = _parse_xyz(origin.attrib.get("rpy", "0 0 0")) if origin is not None else torch.zeros(3)

            mesh_data = trimesh.load_mesh(mesh_path, process=False)
            if not isinstance(mesh_data, trimesh.Trimesh):
                raise TypeError(f"Expected a single mesh in {mesh_path}, got {type(mesh_data).__name__}")

            vertices = torch.from_numpy(mesh_data.vertices.astype("float32"))
            normals = torch.from_numpy(mesh_data.vertex_normals.astype("float32"))
            vertices = vertices * scale.unsqueeze(0)
            rotation = _rpy_to_matrix(visual_rpy)
            vertices = torch.matmul(vertices, rotation.transpose(0, 1))
            vertices = vertices + visual_xyz.unsqueeze(0)
            normals = torch.matmul(normals, rotation.transpose(0, 1))
            normals = F.normalize(normals, dim=-1, eps=1e-8)
            collected_points.append(vertices)
            collected_normals.append(normals)

        if not collected_points:
            return None
        return torch.cat(collected_points, dim=0), torch.cat(collected_normals, dim=0)

    def _build_contact_surface_spec(self) -> ContactSurfaceSpec:
        if self.urdf_path.name == "shadow_hand_right.urdf":
            return ContactSurfaceSpec(
                palm_link_name="palm",
                cavity_point_in_palm=(0.01, -0.03, 0.10),
                contact_link_names=(
                    # "ffproximal",
                    "ffmiddle",
                    "ffdistal",
                    # "mfproximal",
                    "mfmiddle",
                    "mfdistal",
                    # "rfproximal",
                    "rfmiddle",
                    "rfdistal",
                    # "lfproximal",
                    "lfmiddle",
                    "lfdistal",
                    # "thproximal",
                    # "thmiddle",
                    "thdistal",
                ),
                contact_point_fractions={
                    # "thproximal": 0.45,
                    # "thmiddle": 0.45,
                    "thdistal": 0.35,
                },
            )
        raise RuntimeError(
            "No contact-surface specification is registered for hand URDF: "
            f"{self.urdf_path}. Add a hand-specific spec before using this model."
        )

    def _build_contact_link_point_counts(self) -> torch.Tensor:
        missing = set(self.contact_surface_spec.contact_link_names).difference(self.link_points.keys())
        if missing:
            raise RuntimeError(
                "Contact-surface specification references unknown links: "
                f"{sorted(missing)} for {self.urdf_path}"
            )

        counts: list[int] = []
        for link_name in self.contact_surface_spec.contact_link_names:
            num_points = self.link_points[link_name].shape[0]
            fraction = self.contact_surface_spec.contact_point_fractions.get(link_name, 0.25)
            validate_finite_scalar(f"{link_name}.contact_point_fraction", fraction, positive=True)
            if fraction > 1.0:
                raise ValueError(
                    f"{link_name}.contact_point_fraction must be <= 1.0, got {fraction}"
                )
            count = max(1, int(round(fraction * num_points)))
            counts.append(count)
        return torch.tensor(counts, dtype=torch.int64)

    def _build_self_collision_exempt_mask(self) -> torch.Tensor:
        num_links = len(self.link_names)
        exempt_mask = torch.eye(num_links, dtype=torch.bool)

        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        for joint_element in root.findall("joint"):
            parent_element = joint_element.find("parent")
            child_element = joint_element.find("child")
            if parent_element is None or child_element is None:
                continue

            parent_link = parent_element.attrib.get("link")
            child_link = child_element.attrib.get("link")
            if parent_link is None or child_link is None:
                continue
            if parent_link not in self.link_name_to_index or child_link not in self.link_name_to_index:
                continue

            parent_index = self.link_name_to_index[parent_link]
            child_index = self.link_name_to_index[child_link]
            exempt_mask[parent_index, child_index] = True
            exempt_mask[child_index, parent_index] = True

        return exempt_mask

    def _compute_cavity_center(
        self,
        fk_results: dict[str, object],
        *,
        rotation: torch.Tensor,
        trans: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        palm_link = self.contact_surface_spec.palm_link_name
        if palm_link not in fk_results:
            raise KeyError(f"Palm link {palm_link} is missing from forward_kinematics results")

        cavity_point = torch.tensor(
            self.contact_surface_spec.cavity_point_in_palm,
            dtype=dtype,
            device=device,
        ).view(1, 1, 3)
        cavity_point = cavity_point.expand(trans.shape[0], -1, -1)
        palm_world = self._transform_link_points(
            fk_results[palm_link],
            cavity_point,
            rotation=rotation,
            trans=trans,
        )
        return palm_world[:, 0, :]

    @staticmethod
    def _transform_link_points(
        link_transform,
        points: torch.Tensor,
        *,
        rotation: torch.Tensor,
        trans: torch.Tensor,
    ) -> torch.Tensor:
        world_points = link_transform.transform_points(points)
        world_points = torch.matmul(world_points, rotation.transpose(1, 2))
        world_points = world_points + trans.unsqueeze(1)
        return world_points

    @staticmethod
    def _transform_link_normals(
        link_transform,
        normals: torch.Tensor,
        *,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        zeros = torch.zeros((normals.shape[0], 1, 3), dtype=normals.dtype, device=normals.device)
        world_origin = link_transform.transform_points(zeros)
        world_normals = link_transform.transform_points(normals) - world_origin
        world_normals = torch.matmul(world_normals, rotation.transpose(1, 2))
        return F.normalize(world_normals, dim=-1, eps=1e-8)

    def _select_contact_points(
        self,
        link_name: str,
        *,
        link_world_points: torch.Tensor,
        link_world_normals: torch.Tensor,
        cavity_center: torch.Tensor,
    ) -> torch.Tensor:
        direction_to_cavity = F.normalize(
            cavity_center.unsqueeze(1) - link_world_points,
            dim=-1,
            eps=1e-8,
        )
        alignment = (link_world_normals * direction_to_cavity).sum(dim=-1)

        fraction = self.contact_surface_spec.contact_point_fractions.get(link_name, 0.35)
        num_keep = max(1, int(round(fraction * link_world_points.shape[1])))
        topk_indices = torch.topk(alignment, k=num_keep, dim=1, largest=True, sorted=False).indices
        gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, link_world_points.shape[-1])
        return torch.gather(link_world_points, dim=1, index=gather_indices)

    def _load_joint_limits(self) -> JointLimits:
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        limit_by_name: dict[str, tuple[float, float]] = {}

        for joint_element in root.findall("joint"):
            joint_name = joint_element.attrib["name"]
            limit_element = joint_element.find("limit")
            if limit_element is None:
                continue
            lower_text = limit_element.attrib.get("lower")
            upper_text = limit_element.attrib.get("upper")
            if lower_text is None or upper_text is None:
                continue
            lower = float(lower_text)
            upper = float(upper_text)
            validate_finite_scalar(f"{joint_name}.lower", lower)
            validate_finite_scalar(f"{joint_name}.upper", upper)
            if lower > upper:
                raise ValueError(f"Joint {joint_name} has lower > upper: {lower} > {upper}")
            limit_by_name[joint_name] = (lower, upper)

        missing = [name for name in self.joint_names if name not in limit_by_name]
        if missing:
            raise RuntimeError(f"Missing joint limits for actuated joints: {missing}")

        lower = torch.tensor([limit_by_name[name][0] for name in self.joint_names], dtype=torch.float32)
        upper = torch.tensor([limit_by_name[name][1] for name in self.joint_names], dtype=torch.float32)
        validate_vector_batch_pair(lower.unsqueeze(0), lower, "lower_batch", "lower")
        validate_vector_batch_pair(upper.unsqueeze(0), upper, "upper_batch", "upper")
        return JointLimits(
            joint_names=list(self.joint_names),
            lower=lower,
            upper=upper,
        )


def _parse_xyz(raw_value: str) -> torch.Tensor:
    parts = raw_value.split()
    if len(parts) != 3:
        raise ValueError(f"Expected three values, got: {raw_value}")
    values = [float(part) for part in parts]
    for index, value in enumerate(values):
        validate_finite_scalar(f"xyz[{index}]", value)
    return torch.tensor(values, dtype=torch.float32)


def _rpy_to_matrix(rpy: torch.Tensor) -> torch.Tensor:
    roll, pitch, yaw = rpy.tolist()
    cx, sx = torch.cos(torch.tensor(roll)), torch.sin(torch.tensor(roll))
    cy, sy = torch.cos(torch.tensor(pitch)), torch.sin(torch.tensor(pitch))
    cz, sz = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))

    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = torch.tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx
