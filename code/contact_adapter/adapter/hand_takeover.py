from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class HandTakeoverPlan:
    gripper_T_hand_target: np.ndarray
    tcp_residual_translation: np.ndarray
    hand_joint_names: tuple[str, ...]
    hand_joint_positions: np.ndarray
    loss_history: tuple[dict[str, float], ...]
    metadata: dict[str, Any]


class SimpleGradientHandTakeover:
    """Differentiable Shadow Hand takeover optimizer.

    The optimizer keeps the VGN virtual-gripper frame fixed and optimizes a
    bounded TCP residual plus Shadow Hand joint targets. Contact-capable hand
    surface points are produced with URDF forward kinematics, so the predicted
    contact heatmap directly drives finger motion.
    """

    def __init__(
        self,
        *,
        joint_names: tuple[str, ...],
        hand_urdf_path: str | Path = "data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf",
        gripper_T_hand_tcp: np.ndarray | None = None,
        steps: int = 25,
        learning_rate: float = 3e-2,
        max_tcp_residual_m: float = 0.04,
        target_count: int = 64,
        contact_point_count_per_link: int = 96,
        contact_loss_weight: float = 1.0,
        hand_to_target_weight: float = 0.15,
        joint_prior_weight: float = 1e-3,
        residual_weight: float = 1e-2,
        device: str = "auto",
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be positive")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if max_tcp_residual_m <= 0.0:
            raise ValueError("max_tcp_residual_m must be positive")
        if target_count <= 0:
            raise ValueError("target_count must be positive")
        if contact_point_count_per_link <= 0:
            raise ValueError("contact_point_count_per_link must be positive")
        self.joint_names = tuple(joint_names)
        self.hand_urdf_path = Path(hand_urdf_path)
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.max_tcp_residual_m = float(max_tcp_residual_m)
        self.target_count = int(target_count)
        self.contact_point_count_per_link = int(contact_point_count_per_link)
        self.contact_loss_weight = float(contact_loss_weight)
        self.hand_to_target_weight = float(hand_to_target_weight)
        self.joint_prior_weight = float(joint_prior_weight)
        self.residual_weight = float(residual_weight)
        self.device = _resolve_device(device)
        self.gripper_T_hand_tcp = _as_transform_tensor(
            np.eye(4, dtype=np.float32) if gripper_T_hand_tcp is None else gripper_T_hand_tcp,
            device=self.device,
        )
        self._hand_model = _ShadowHandRuntimeKinematics(
            self.hand_urdf_path,
            contact_point_count_per_link=self.contact_point_count_per_link,
            device=self.device,
        )

    def plan(
        self,
        *,
        points_gripper: np.ndarray,
        contact_scores: np.ndarray,
        topk_indices: np.ndarray,
        current_joint_positions: np.ndarray,
    ) -> HandTakeoverPlan:
        points = np.asarray(points_gripper, dtype=np.float32)
        scores = np.asarray(contact_scores, dtype=np.float32).reshape(-1)
        topk = np.asarray(topk_indices, dtype=np.int64).reshape(-1)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points_gripper must have shape (N, 3), got {points.shape}")
        if scores.shape != (points.shape[0],):
            raise ValueError("contact_scores length must match points_gripper")
        topk = topk[(topk >= 0) & (topk < points.shape[0])]
        if topk.size == 0:
            raise ValueError("topk_indices cannot be empty")
        topk = topk[np.argsort(scores[topk])[::-1]][: self.target_count]
        targets = torch.as_tensor(points[topk], dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(scores[topk], dtype=torch.float32, device=self.device)
        weights = weights - torch.min(weights)
        weights = weights / torch.clamp(torch.sum(weights), min=1e-8)
        if not torch.all(torch.isfinite(weights)) or float(torch.sum(weights).detach().cpu()) <= 0.0:
            weights = torch.full_like(weights, 1.0 / weights.numel())

        current_by_name = _joint_position_map(self.joint_names, current_joint_positions)
        joint_init_np = np.asarray(
            [
                current_by_name.get(_strip_shadow_prefix(name), 0.0)
                for name in self._hand_model.joint_names
            ],
            dtype=np.float32,
        )
        joint_lower = self._hand_model.joint_lower
        joint_upper = self._hand_model.joint_upper
        joint_init = torch.as_tensor(joint_init_np, dtype=torch.float32, device=self.device)
        joint_init = torch.clamp(joint_init, min=joint_lower, max=joint_upper)
        joint_raw = _bounded_to_raw(joint_init, joint_lower, joint_upper).detach()
        joint_raw = joint_raw.unsqueeze(0).requires_grad_(True)
        residual_raw = torch.zeros((1, 3), dtype=torch.float32, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([joint_raw, residual_raw], lr=self.learning_rate)
        history: list[dict[str, float]] = []

        for step in range(self.steps):
            optimizer.zero_grad(set_to_none=True)
            residual = self.max_tcp_residual_m * torch.tanh(residual_raw)
            joints = _raw_to_bounded(joint_raw, joint_lower, joint_upper)
            contact_points = self._hand_model.contact_points_in_gripper(
                joints,
                gripper_T_hand_tcp=self.gripper_T_hand_tcp,
                tcp_residual=residual,
            )
            distances = torch.cdist(targets.unsqueeze(0), contact_points, p=2)[0]
            target_to_hand = torch.sum(weights * distances.min(dim=1).values.square())
            hand_to_target = distances.min(dim=0).values.square().mean()
            joint_loss = (joints[0] - joint_init).square().mean()
            residual_loss = torch.mean(residual.square())
            total = (
                self.contact_loss_weight * target_to_hand
                + self.hand_to_target_weight * hand_to_target
                + self.joint_prior_weight * joint_loss
                + self.residual_weight * residual_loss
            )
            total.backward()
            optimizer.step()
            if step == 0 or step == self.steps - 1 or (step + 1) % 10 == 0:
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "target_to_hand": float(target_to_hand.detach().cpu()),
                        "hand_to_target": float(hand_to_target.detach().cpu()),
                        "joint_prior": float(joint_loss.detach().cpu()),
                        "tcp_residual": float(residual_loss.detach().cpu()),
                        "mean_contact_distance_m": float(
                            torch.sqrt(torch.clamp(distances.min(dim=1).values.square().mean(), min=0.0))
                            .detach()
                            .cpu()
                        ),
                        "max_abs_joint_delta_rad": float(
                            torch.max(torch.abs(joints[0] - joint_init)).detach().cpu()
                        ),
                    }
                )

        with torch.no_grad():
            residual = self.max_tcp_residual_m * torch.tanh(residual_raw)
            joints = _raw_to_bounded(joint_raw, joint_lower, joint_upper)[0]
        output_positions = _map_fk_joints_to_requested_order(
            requested_joint_names=self.joint_names,
            fk_joint_names=self._hand_model.joint_names,
            fk_joint_positions=joints.detach().cpu().numpy().astype(np.float32),
            fallback_positions=current_joint_positions,
        )
        gripper_T_hand = np.eye(4, dtype=np.float32)
        gripper_T_hand[:3, 3] = residual[0].detach().cpu().numpy().astype(np.float32)
        return HandTakeoverPlan(
            gripper_T_hand_target=gripper_T_hand,
            tcp_residual_translation=residual[0].detach().cpu().numpy().astype(np.float32),
            hand_joint_names=self.joint_names,
            hand_joint_positions=output_positions,
            loss_history=tuple(history),
            metadata={
                "planner_id": "shadow_hand_fk_contact_takeover_v1",
                "hand_urdf_path": self.hand_urdf_path.as_posix(),
                "steps": self.steps,
                "learning_rate": self.learning_rate,
                "max_tcp_residual_m": self.max_tcp_residual_m,
                "target_count": int(topk.shape[0]),
                "contact_point_count": int(self._hand_model.num_contact_points),
                "contact_point_count_per_link": self.contact_point_count_per_link,
                "contact_loss_weight": self.contact_loss_weight,
                "hand_to_target_weight": self.hand_to_target_weight,
                "joint_prior_weight": self.joint_prior_weight,
                "residual_weight": self.residual_weight,
                "device": str(self.device),
            },
        )


class _ShadowHandRuntimeKinematics:
    _CONTACT_LINK_NAMES = (
        "palm",
        "ffproximal",
        "ffmiddle",
        "ffdistal",
        "mfproximal",
        "mfmiddle",
        "mfdistal",
        "rfproximal",
        "rfmiddle",
        "rfdistal",
        "lfproximal",
        "lfmiddle",
        "lfdistal",
        "thproximal",
        "thmiddle",
        "thdistal",
    )

    def __init__(
        self,
        urdf_path: Path,
        *,
        contact_point_count_per_link: int,
        device: torch.device,
    ) -> None:
        if not urdf_path.is_file():
            raise FileNotFoundError(f"Shadow Hand URDF not found: {urdf_path}")
        try:
            import pytorch_kinematics as pk
        except ImportError as exc:
            raise RuntimeError(
                "pytorch_kinematics is required for Shadow Hand FK takeover optimization"
            ) from exc

        self.urdf_path = urdf_path
        self.urdf_dir = urdf_path.parent
        self.device = device
        self.chain = pk.build_chain_from_urdf(urdf_path.read_bytes()).to(
            device=device,
            dtype=torch.float32,
        )
        self.joint_names = tuple(str(name) for name in self.chain.get_joint_parameter_names())
        lower, upper = _load_joint_limits(urdf_path, self.joint_names)
        self.joint_lower = lower.to(device=device, dtype=torch.float32)
        self.joint_upper = upper.to(device=device, dtype=torch.float32)
        self.contact_points_by_link = _load_contact_surface_points(
            urdf_path,
            self._CONTACT_LINK_NAMES,
            count_per_link=contact_point_count_per_link,
            device=device,
        )
        self.num_contact_points = int(
            sum(points.shape[0] for points in self.contact_points_by_link.values())
        )
        if self.num_contact_points <= 0:
            raise RuntimeError(f"No contact surface points loaded from {urdf_path}")

    def contact_points_in_gripper(
        self,
        joints: torch.Tensor,
        *,
        gripper_T_hand_tcp: torch.Tensor,
        tcp_residual: torch.Tensor,
    ) -> torch.Tensor:
        fk = self.chain.forward_kinematics(joints)
        if "ee_link" not in fk:
            raise KeyError("Shadow Hand URDF is missing ee_link")
        root_T_ee = fk["ee_link"].get_matrix().to(device=joints.device, dtype=joints.dtype)
        ee_T_root = _invert_transform_batch(root_T_ee)
        gripper_T_hand_tcp = gripper_T_hand_tcp.to(device=joints.device, dtype=joints.dtype)
        contact_points = []
        for link_name, local_points in self.contact_points_by_link.items():
            if link_name not in fk:
                continue
            local_points = local_points.to(device=joints.device, dtype=joints.dtype)
            batch_points = local_points.unsqueeze(0).expand(joints.shape[0], -1, -1)
            root_points = fk[link_name].transform_points(batch_points)
            ee_points = _transform_points_batch(ee_T_root, root_points)
            gripper_points = _transform_points_single(gripper_T_hand_tcp, ee_points)
            gripper_points = gripper_points + tcp_residual.unsqueeze(1)
            contact_points.append(gripper_points)
        if not contact_points:
            raise RuntimeError("No FK contact links were available")
        return torch.cat(contact_points, dim=1)


def _load_joint_limits(
    urdf_path: Path,
    joint_names: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = joint.attrib.get("name")
        limit = joint.find("limit")
        if not name or limit is None:
            continue
        lower = limit.attrib.get("lower")
        upper = limit.attrib.get("upper")
        if lower is None or upper is None:
            continue
        limits[name] = (float(lower), float(upper))

    missing = [name for name in joint_names if name not in limits]
    if missing:
        raise RuntimeError(f"Missing joint limits in {urdf_path}: {missing}")
    lower = torch.tensor([limits[name][0] for name in joint_names], dtype=torch.float32)
    upper = torch.tensor([limits[name][1] for name in joint_names], dtype=torch.float32)
    return lower, upper


def _load_contact_surface_points(
    urdf_path: Path,
    link_names: tuple[str, ...],
    *,
    count_per_link: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("trimesh is required for Shadow Hand contact surface sampling") from exc

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    requested = set(link_names)
    points_by_link: dict[str, torch.Tensor] = {}
    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        if link_name not in requested:
            continue
        collected: list[np.ndarray] = []
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")
            mesh = geometry.find("mesh") if geometry is not None else None
            if mesh is None:
                continue
            filename = mesh.attrib.get("filename")
            if not filename:
                continue
            mesh_path = (urdf_path.parent / filename).resolve()
            if not mesh_path.is_file():
                continue
            mesh_data = trimesh.load_mesh(mesh_path, process=False)
            if not isinstance(mesh_data, trimesh.Trimesh):
                continue
            vertices = np.asarray(mesh_data.vertices, dtype=np.float32)
            scale = _parse_xyz(mesh.attrib.get("scale", "1 1 1"))
            vertices = vertices * scale[None, :]
            origin = visual.find("origin")
            if origin is not None:
                rpy = _parse_xyz(origin.attrib.get("rpy", "0 0 0"))
                xyz = _parse_xyz(origin.attrib.get("xyz", "0 0 0"))
                vertices = vertices @ _rpy_matrix(rpy).T + xyz[None, :]
            collected.append(vertices)
        if not collected:
            continue
        vertices = np.concatenate(collected, axis=0)
        sampled = _deterministic_subsample(vertices, count_per_link)
        points_by_link[link_name] = torch.as_tensor(
            sampled,
            dtype=torch.float32,
            device=device,
        )
    missing = sorted(requested.difference(points_by_link.keys()))
    if missing:
        raise RuntimeError(f"Missing contact surface visual meshes in {urdf_path}: {missing}")
    return points_by_link


def _deterministic_subsample(points: np.ndarray, count: int) -> np.ndarray:
    if points.shape[0] <= count:
        return points.astype(np.float32, copy=False)
    indices = np.linspace(0, points.shape[0] - 1, num=count)
    return points[np.round(indices).astype(np.int64)].astype(np.float32, copy=False)


def _parse_xyz(raw: str) -> np.ndarray:
    parts = [float(part) for part in raw.split()]
    if len(parts) != 3:
        raise ValueError(f"expected 3 values, got: {raw}")
    return np.asarray(parts, dtype=np.float32)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(value) for value in rpy]
    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.asarray([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ ry @ rx


def _joint_position_map(
    joint_names: tuple[str, ...],
    positions: np.ndarray,
) -> dict[str, float]:
    values = np.asarray(positions, dtype=np.float32).reshape(-1)
    return {
        _strip_shadow_prefix(name): float(value)
        for name, value in zip(joint_names, values)
    }


def _strip_shadow_prefix(name: str) -> str:
    text = str(name)
    return text[len("shadow_") :] if text.startswith("shadow_") else text


def _map_fk_joints_to_requested_order(
    *,
    requested_joint_names: tuple[str, ...],
    fk_joint_names: tuple[str, ...],
    fk_joint_positions: np.ndarray,
    fallback_positions: np.ndarray,
) -> np.ndarray:
    fk_by_name = {
        _strip_shadow_prefix(name): float(value)
        for name, value in zip(fk_joint_names, np.asarray(fk_joint_positions).reshape(-1))
    }
    fallback = np.asarray(fallback_positions, dtype=np.float32).reshape(-1)
    output = np.zeros((len(requested_joint_names),), dtype=np.float32)
    for index, name in enumerate(requested_joint_names):
        key = _strip_shadow_prefix(name)
        if key in fk_by_name:
            output[index] = np.float32(fk_by_name[key])
        elif index < fallback.shape[0]:
            output[index] = fallback[index]
    return output


def _as_transform_tensor(transform: np.ndarray, *, device: torch.device) -> torch.Tensor:
    matrix = np.asarray(transform, dtype=np.float32)
    if matrix.shape != (4, 4):
        raise ValueError(f"transform must have shape (4, 4), got {matrix.shape}")
    return torch.as_tensor(matrix, dtype=torch.float32, device=device)


def _raw_to_bounded(
    raw: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    center = 0.5 * (lower + upper)
    radius = 0.5 * (upper - lower)
    return center.unsqueeze(0) + radius.unsqueeze(0) * torch.tanh(raw)


def _bounded_to_raw(
    value: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    center = 0.5 * (lower + upper)
    radius = torch.clamp(0.5 * (upper - lower), min=1e-6)
    normalized = torch.clamp((value - center) / radius, min=-0.999, max=0.999)
    return 0.5 * torch.log((1.0 + normalized) / (1.0 - normalized))


def _invert_transform_batch(transform: torch.Tensor) -> torch.Tensor:
    rot = transform[:, :3, :3]
    trans = transform[:, :3, 3]
    inv = torch.eye(4, dtype=transform.dtype, device=transform.device).unsqueeze(0).repeat(
        transform.shape[0],
        1,
        1,
    )
    inv[:, :3, :3] = rot.transpose(1, 2)
    inv[:, :3, 3] = -(rot.transpose(1, 2) @ trans.unsqueeze(-1)).squeeze(-1)
    return inv


def _transform_points_batch(transform: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    rot = transform[:, :3, :3]
    trans = transform[:, :3, 3]
    return points @ rot.transpose(1, 2) + trans.unsqueeze(1)


def _transform_points_single(transform: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    rot = transform[:3, :3]
    trans = transform[:3, 3]
    return points @ rot.T + trans.view(1, 1, 3)


def _resolve_device(device: str) -> torch.device:
    request = str(device).strip().lower()
    if request in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={device} requested but CUDA is not available")
    return torch.device(request)
