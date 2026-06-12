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
        closure_opposition_weight: float = 0.20,
        closure_spread_weight: float = 0.05,
        closure_target_span_scale: float = 0.75,
        force_closure_steps: int = 10,
        force_closure_learning_rate: float | None = None,
        force_closure_weight: float = 1.0,
        force_closure_balance_weight: float = 0.25,
        force_closure_mu: float = 0.8,
        force_closure_cone_edges: int = 8,
        force_closure_contact_temperature_m: float = 0.02,
        force_closure_min_eigenvalue: float = 0.02,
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
        if force_closure_steps < 0:
            raise ValueError("force_closure_steps must be non-negative")
        if force_closure_cone_edges < 4:
            raise ValueError("force_closure_cone_edges must be at least 4")
        if force_closure_mu <= 0.0:
            raise ValueError("force_closure_mu must be positive")
        if force_closure_contact_temperature_m <= 0.0:
            raise ValueError("force_closure_contact_temperature_m must be positive")
        self.joint_names = tuple(joint_names)
        self.hand_urdf_path = Path(hand_urdf_path)
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.max_tcp_residual_m = float(max_tcp_residual_m)
        self.target_count = int(target_count)
        self.contact_point_count_per_link = int(contact_point_count_per_link)
        self.contact_loss_weight = float(contact_loss_weight)
        self.hand_to_target_weight = float(hand_to_target_weight)
        self.closure_opposition_weight = float(closure_opposition_weight)
        self.closure_spread_weight = float(closure_spread_weight)
        self.closure_target_span_scale = float(closure_target_span_scale)
        self.force_closure_steps = int(force_closure_steps)
        self.force_closure_learning_rate = (
            0.5 * self.learning_rate
            if force_closure_learning_rate is None
            else float(force_closure_learning_rate)
        )
        self.force_closure_weight = float(force_closure_weight)
        self.force_closure_balance_weight = float(force_closure_balance_weight)
        self.force_closure_mu = float(force_closure_mu)
        self.force_closure_cone_edges = int(force_closure_cone_edges)
        self.force_closure_contact_temperature_m = float(force_closure_contact_temperature_m)
        self.force_closure_min_eigenvalue = float(force_closure_min_eigenvalue)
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
        closure_axis, closure_center, closure_required_half_span = _closure_reference(
            targets,
            weights,
            span_scale=self.closure_target_span_scale,
        )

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
            closure_opposition, closure_spread = _force_closure_proxy_losses(
                contact_points[0],
                axis=closure_axis,
                center=closure_center,
                required_half_span=closure_required_half_span,
            )
            joint_loss = (joints[0] - joint_init).square().mean()
            residual_loss = torch.mean(residual.square())
            total = (
                self.contact_loss_weight * target_to_hand
                + self.hand_to_target_weight * hand_to_target
                + self.closure_opposition_weight * closure_opposition
                + self.closure_spread_weight * closure_spread
                + self.joint_prior_weight * joint_loss
                + self.residual_weight * residual_loss
            )
            total.backward()
            optimizer.step()
            if step == 0 or step == self.steps - 1 or (step + 1) % 10 == 0:
                history.append(
                    {
                        "stage": "contact_fit",
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "target_to_hand": float(target_to_hand.detach().cpu()),
                        "hand_to_target": float(hand_to_target.detach().cpu()),
                        "closure_opposition": float(closure_opposition.detach().cpu()),
                        "closure_spread": float(closure_spread.detach().cpu()),
                        "joint_prior": float(joint_loss.detach().cpu()),
                        "tcp_residual": float(residual_loss.detach().cpu()),
                        "closure_required_half_span_m": float(
                            closure_required_half_span.detach().cpu()
                        ),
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

        if self.force_closure_steps > 0 and self.force_closure_weight > 0.0:
            force_optimizer = torch.optim.Adam(
                [joint_raw, residual_raw],
                lr=self.force_closure_learning_rate,
            )
            for step in range(self.force_closure_steps):
                force_optimizer.zero_grad(set_to_none=True)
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
                closure_opposition, closure_spread = _force_closure_proxy_losses(
                    contact_points[0],
                    axis=closure_axis,
                    center=closure_center,
                    required_half_span=closure_required_half_span,
                )
                wrench_loss, wrench_rank, wrench_balance, wrench_min_eigenvalue = (
                    _wrench_force_closure_losses(
                        contact_points[0],
                        targets=targets,
                        target_weights=weights,
                        center=closure_center,
                        mu=self.force_closure_mu,
                        cone_edges=self.force_closure_cone_edges,
                        contact_temperature_m=self.force_closure_contact_temperature_m,
                        min_eigenvalue=self.force_closure_min_eigenvalue,
                        balance_weight=self.force_closure_balance_weight,
                    )
                )
                joint_loss = (joints[0] - joint_init).square().mean()
                residual_loss = torch.mean(residual.square())
                total = (
                    self.contact_loss_weight * target_to_hand
                    + self.hand_to_target_weight * hand_to_target
                    + self.closure_opposition_weight * closure_opposition
                    + self.closure_spread_weight * closure_spread
                    + self.force_closure_weight * wrench_loss
                    + self.joint_prior_weight * joint_loss
                    + self.residual_weight * residual_loss
                )
                total.backward()
                force_optimizer.step()
                if step == 0 or step == self.force_closure_steps - 1 or (step + 1) % 10 == 0:
                    history.append(
                        {
                            "stage": "force_closure",
                            "step": float(step + 1),
                            "total": float(total.detach().cpu()),
                            "target_to_hand": float(target_to_hand.detach().cpu()),
                            "hand_to_target": float(hand_to_target.detach().cpu()),
                            "closure_opposition": float(closure_opposition.detach().cpu()),
                            "closure_spread": float(closure_spread.detach().cpu()),
                            "wrench_force_closure": float(wrench_loss.detach().cpu()),
                            "wrench_rank": float(wrench_rank.detach().cpu()),
                            "wrench_balance": float(wrench_balance.detach().cpu()),
                            "wrench_min_eigenvalue": float(
                                wrench_min_eigenvalue.detach().cpu()
                            ),
                            "joint_prior": float(joint_loss.detach().cpu()),
                            "tcp_residual": float(residual_loss.detach().cpu()),
                            "mean_contact_distance_m": float(
                                torch.sqrt(
                                    torch.clamp(
                                        distances.min(dim=1).values.square().mean(),
                                        min=0.0,
                                    )
                                )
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
                "closure_opposition_weight": self.closure_opposition_weight,
                "closure_spread_weight": self.closure_spread_weight,
                "closure_target_span_scale": self.closure_target_span_scale,
                "force_closure_steps": self.force_closure_steps,
                "force_closure_learning_rate": self.force_closure_learning_rate,
                "force_closure_weight": self.force_closure_weight,
                "force_closure_balance_weight": self.force_closure_balance_weight,
                "force_closure_mu": self.force_closure_mu,
                "force_closure_cone_edges": self.force_closure_cone_edges,
                "force_closure_contact_temperature_m": self.force_closure_contact_temperature_m,
                "force_closure_min_eigenvalue": self.force_closure_min_eigenvalue,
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


def _closure_reference(
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    span_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    center = torch.sum(targets * weights[:, None], dim=0)
    centered = targets - center.unsqueeze(0)
    weighted_centered = centered * torch.sqrt(torch.clamp(weights, min=1e-8)).unsqueeze(1)
    if targets.shape[0] >= 3:
        _, _, vh = torch.linalg.svd(weighted_centered, full_matrices=False)
        axis = vh[0]
    else:
        axis = centered[torch.argmax(torch.linalg.norm(centered, dim=1))]
    axis = torch.nn.functional.normalize(axis, dim=0, eps=1e-8)
    target_projection = centered @ axis
    target_span = torch.quantile(target_projection, 0.90) - torch.quantile(target_projection, 0.10)
    required_half_span = torch.clamp(
        0.5 * float(span_scale) * target_span,
        min=torch.as_tensor(0.01, dtype=targets.dtype, device=targets.device),
        max=torch.as_tensor(0.08, dtype=targets.dtype, device=targets.device),
    )
    return axis, center, required_half_span


def _force_closure_proxy_losses(
    contact_points: torch.Tensor,
    *,
    axis: torch.Tensor,
    center: torch.Tensor,
    required_half_span: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    projections = (contact_points - center.unsqueeze(0)) @ axis
    soft_temperature = torch.clamp(required_half_span * 0.5, min=0.005)
    positive_support = _soft_max(projections, temperature=soft_temperature)
    negative_support = _soft_min(projections, temperature=soft_temperature)
    positive_loss = torch.relu(required_half_span - positive_support).square()
    negative_loss = torch.relu(required_half_span + negative_support).square()
    span_loss = torch.relu(2.0 * required_half_span - (positive_support - negative_support)).square()
    opposition_loss = positive_loss + negative_loss
    return opposition_loss, span_loss


def _wrench_force_closure_losses(
    contact_points: torch.Tensor,
    *,
    targets: torch.Tensor,
    target_weights: torch.Tensor,
    center: torch.Tensor,
    mu: float,
    cone_edges: int,
    contact_temperature_m: float,
    min_eigenvalue: float,
    balance_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    distances = torch.cdist(targets.unsqueeze(0), contact_points.unsqueeze(0), p=2)[0]
    nearest_distance, nearest_target_index = distances.min(dim=0)
    matched_targets = targets.index_select(dim=0, index=nearest_target_index)
    matched_weights = target_weights.index_select(dim=0, index=nearest_target_index)
    contact_weights = matched_weights * torch.exp(
        -nearest_distance / float(contact_temperature_m)
    )
    contact_weights = contact_weights / torch.clamp(contact_weights.sum(), min=1e-8)

    inward_normals = torch.nn.functional.normalize(
        center.unsqueeze(0) - matched_targets,
        dim=1,
        eps=1e-8,
    )
    forces = _friction_cone_edge_forces(
        inward_normals,
        mu=float(mu),
        edge_count=int(cone_edges),
    )
    radii = matched_targets - center.unsqueeze(0)
    torques = torch.cross(radii.unsqueeze(1).expand_as(forces), forces, dim=2)
    torque_scale = torch.clamp(
        torch.linalg.norm(targets - center.unsqueeze(0), dim=1).mean(),
        min=0.02,
    )
    wrenches = torch.cat([forces, torques / torque_scale], dim=2).reshape(-1, 6)
    wrenches = torch.nn.functional.normalize(wrenches, dim=1, eps=1e-8)

    edge_weights = (
        contact_weights.unsqueeze(1)
        .expand(-1, int(cone_edges))
        .reshape(-1)
        / float(cone_edges)
    )
    weighted_wrenches = wrenches * edge_weights.unsqueeze(1)
    gram = wrenches.transpose(0, 1) @ weighted_wrenches
    gram = 0.5 * (gram + gram.transpose(0, 1))
    eigenvalues = torch.linalg.eigvalsh(
        gram + 1e-6 * torch.eye(6, dtype=gram.dtype, device=gram.device)
    )
    rank_loss = torch.relu(float(min_eigenvalue) - eigenvalues).square().mean()
    net_wrench = weighted_wrenches.sum(dim=0)
    balance_loss = net_wrench.square().mean()
    total = rank_loss + float(balance_weight) * balance_loss
    return total, rank_loss, balance_loss, eigenvalues.min()


def _friction_cone_edge_forces(
    normals: torch.Tensor,
    *,
    mu: float,
    edge_count: int,
) -> torch.Tensor:
    tangent_a, tangent_b = _orthonormal_tangent_basis(normals)
    angles = torch.linspace(
        0.0,
        2.0 * np.pi,
        steps=edge_count + 1,
        dtype=normals.dtype,
        device=normals.device,
    )[:-1]
    tangents = (
        torch.cos(angles).view(1, -1, 1) * tangent_a.unsqueeze(1)
        + torch.sin(angles).view(1, -1, 1) * tangent_b.unsqueeze(1)
    )
    forces = normals.unsqueeze(1) + float(mu) * tangents
    return torch.nn.functional.normalize(forces, dim=2, eps=1e-8)


def _orthonormal_tangent_basis(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    reference_z = torch.tensor(
        [0.0, 0.0, 1.0],
        dtype=normals.dtype,
        device=normals.device,
    ).view(1, 3)
    reference_y = torch.tensor(
        [0.0, 1.0, 0.0],
        dtype=normals.dtype,
        device=normals.device,
    ).view(1, 3)
    use_y = torch.abs((normals * reference_z).sum(dim=1, keepdim=True)) > 0.90
    reference = torch.where(use_y, reference_y, reference_z)
    tangent_a = torch.cross(normals, reference.expand_as(normals), dim=1)
    tangent_a = torch.nn.functional.normalize(tangent_a, dim=1, eps=1e-8)
    tangent_b = torch.cross(normals, tangent_a, dim=1)
    tangent_b = torch.nn.functional.normalize(tangent_b, dim=1, eps=1e-8)
    return tangent_a, tangent_b


def _soft_max(values: torch.Tensor, *, temperature: torch.Tensor) -> torch.Tensor:
    return temperature * torch.logsumexp(values / temperature, dim=0)


def _soft_min(values: torch.Tensor, *, temperature: torch.Tensor) -> torch.Tensor:
    return -_soft_max(-values, temperature=temperature)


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
