from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grasp_generator.retargeting.mano_model import ManoFitResult, patch_numpy_for_chumpy


@dataclass(frozen=True)
class ForceClosureRefineConfig:
    mano_root: Path
    mano_side: str = "right"
    device: str = "auto"
    num_object_points: int = 1024
    num_hand_contact_vertices: int = 128
    num_contact_points: int = 32
    contact_distance_threshold_m: float = 0.01
    contact_temperature_m: float = 0.02
    min_contact_regions: int = 3
    contact_region_grid_m: float = 0.03
    steps: int = 0
    learning_rate: float = 2e-2
    mu: float = 0.8
    cone_edges: int = 8
    min_qfc_margin: float = 1e-4
    contact_weight: float = 1.0
    qfc_weight: float = 1.0
    balance_weight: float = 0.25
    coverage_weight: float = 0.25
    pose_reg_weight: float = 1e-2
    betas_reg_weight: float = 1e-2
    transl_reg_weight: float = 10.0
    orient_reg_weight: float = 1.0


@dataclass(frozen=True)
class StaticForceClosureMetrics:
    qfc_margin: float
    qfc_loss: float
    wrench_balance: float
    contact_count: int
    contact_region_count: int
    mean_contact_distance_m: float
    max_contact_distance_m: float
    contact_feasible: bool
    force_closure: bool
    admitted_static: bool


class ManoForceClosureRefiner:
    def __init__(self, config: ForceClosureRefineConfig) -> None:
        self.config = config
        self._validate_config()
        self.device = _resolve_device(self.config.device)
        self._mano = self._create_mano_model().to(self.device)
        self._hand_contact_indices = self._build_hand_contact_indices()

    def refine(
        self,
        *,
        object_points: np.ndarray,
        init_result: ManoFitResult,
    ) -> ManoFitResult:
        object_points = _downsample_points(
            np.asarray(object_points, dtype=np.float32).reshape(-1, 3),
            count=self.config.num_object_points,
        )
        if object_points.shape[0] < 32:
            raise ValueError("object_points must contain enough points for refinement")

        object_points_t = torch.as_tensor(object_points, dtype=torch.float32, device=self.device)
        object_center = object_points_t.mean(dim=0)
        object_normals = _estimate_inward_object_normals(object_points_t, center=object_center)
        target_weights = torch.full(
            (object_points_t.shape[0],),
            1.0 / float(object_points_t.shape[0]),
            dtype=torch.float32,
            device=self.device,
        )

        global_orient0 = torch.as_tensor(init_result.global_orient, dtype=torch.float32, device=self.device)
        hand_pose0 = torch.as_tensor(init_result.hand_pose, dtype=torch.float32, device=self.device)
        betas0 = torch.as_tensor(init_result.betas, dtype=torch.float32, device=self.device)
        transl0 = torch.as_tensor(init_result.transl, dtype=torch.float32, device=self.device)
        if self.config.steps == 0:
            return self.evaluate(object_points_t=object_points_t, init_result=init_result)

        global_orient = torch.nn.Parameter(global_orient0.clone())
        hand_pose = torch.nn.Parameter(hand_pose0.clone())
        betas = torch.nn.Parameter(betas0.clone())
        transl = torch.nn.Parameter(transl0.clone())
        optimizer = torch.optim.Adam(
            [global_orient, hand_pose, betas, transl],
            lr=float(self.config.learning_rate),
        )

        history: list[dict[str, float | int | bool]] = []
        for step in range(self.config.steps):
            optimizer.zero_grad(set_to_none=True)
            output = self._forward(global_orient, hand_pose, betas, transl)
            contact_vertices = output["vertices"].index_select(0, self._hand_contact_indices)
            contact_state = _select_soft_contact_state(
                hand_points=contact_vertices,
                object_points=object_points_t,
                object_normals=object_normals,
                target_weights=target_weights,
                center=object_center,
                config=self.config,
            )
            contact_loss = contact_state["mean_distance"].square()
            coverage_loss = contact_state["object_to_hand_distance"].square()
            qfc_loss = torch.relu(
                torch.as_tensor(self.config.min_qfc_margin, dtype=torch.float32, device=self.device)
                - contact_state["qfc_margin"]
            ).square()
            pose_reg = torch.mean((hand_pose - hand_pose0) ** 2)
            betas_reg = torch.mean((betas - betas0) ** 2)
            transl_reg = torch.mean((transl - transl0) ** 2)
            orient_reg = torch.mean((global_orient - global_orient0) ** 2)
            total = (
                float(self.config.contact_weight) * contact_loss
                + float(self.config.coverage_weight) * coverage_loss
                + float(self.config.qfc_weight) * qfc_loss
                + float(self.config.balance_weight) * contact_state["wrench_balance"]
                + float(self.config.pose_reg_weight) * pose_reg
                + float(self.config.betas_reg_weight) * betas_reg
                + float(self.config.transl_reg_weight) * transl_reg
                + float(self.config.orient_reg_weight) * orient_reg
            )
            total.backward()
            optimizer.step()
            if step == 0 or step == self.config.steps - 1 or (step + 1) % 10 == 0:
                metrics = _static_metrics_from_contact_state(contact_state, self.config)
                history.append(
                    {
                        "stage": "static_force_closure",
                        "step": step + 1,
                        "total": float(total.detach().cpu()),
                        "contact_loss": float(contact_loss.detach().cpu()),
                        "coverage_loss": float(coverage_loss.detach().cpu()),
                        "qfc_loss": float(qfc_loss.detach().cpu()),
                        "wrench_balance": float(contact_state["wrench_balance"].detach().cpu()),
                        "qfc_margin": metrics.qfc_margin,
                        "contact_count": metrics.contact_count,
                        "contact_region_count": metrics.contact_region_count,
                        "mean_contact_distance_m": metrics.mean_contact_distance_m,
                        "max_contact_distance_m": metrics.max_contact_distance_m,
                        "contact_feasible": metrics.contact_feasible,
                        "force_closure": metrics.force_closure,
                        "admitted_static": metrics.admitted_static,
                    }
                )

        final_output = self._forward(global_orient, hand_pose, betas, transl)
        final_contact_vertices = final_output["vertices"].index_select(0, self._hand_contact_indices)
        final_state = _select_soft_contact_state(
            hand_points=final_contact_vertices,
            object_points=object_points_t,
            object_normals=object_normals,
            target_weights=target_weights,
            center=object_center,
            config=self.config,
        )
        final_metrics = _static_metrics_from_contact_state(final_state, self.config)
        metadata = {
            "refinement_stage": "static_force_closure",
            "success": bool(final_metrics.admitted_static),
            "steps": int(self.config.steps),
            "learning_rate": float(self.config.learning_rate),
            "num_object_points": int(object_points_t.shape[0]),
            "num_hand_contact_vertices": int(self._hand_contact_indices.shape[0]),
            "num_contact_points": int(self.config.num_contact_points),
            "device": str(self.device),
            "mu": float(self.config.mu),
            "cone_edges": int(self.config.cone_edges),
            "min_qfc_margin": float(self.config.min_qfc_margin),
            "contact_distance_threshold_m": float(self.config.contact_distance_threshold_m),
            "min_contact_regions": int(self.config.min_contact_regions),
            "final_static_metrics": final_metrics.__dict__,
            "history": history,
        }
        return ManoFitResult(
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            hand_pose=hand_pose.detach().cpu().numpy().astype(np.float32),
            betas=betas.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            vertices=final_output["vertices"].detach().cpu().numpy().astype(np.float32),
            joints=final_output["joints"].detach().cpu().numpy().astype(np.float32),
            loss=float(history[-1]["total"]) if history else 0.0,
            residual_rms=float(final_metrics.mean_contact_distance_m),
            metadata=metadata,
        )

    def _forward(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
        transl: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        output = self._mano(
            global_orient=global_orient.view(1, 3),
            hand_pose=hand_pose.view(1, 45),
            betas=betas.view(1, 10),
            transl=transl.view(1, 3),
        )
        return {"vertices": output.vertices[0], "joints": output.joints[0]}

    def _build_hand_contact_indices(self) -> torch.Tensor:
        with torch.no_grad():
            output = self._mano(
                global_orient=torch.zeros((1, 3), dtype=torch.float32, device=self.device),
                hand_pose=torch.zeros((1, 45), dtype=torch.float32, device=self.device),
                betas=torch.zeros((1, 10), dtype=torch.float32, device=self.device),
                transl=torch.zeros((1, 3), dtype=torch.float32, device=self.device),
            )
        num_vertices = int(output.vertices.shape[1])
        count = min(self.config.num_hand_contact_vertices, num_vertices)
        indices = np.linspace(0, num_vertices - 1, num=count, dtype=np.int64)
        return torch.as_tensor(indices, dtype=torch.long, device=self.device)

    def _create_mano_model(self) -> Any:
        patch_numpy_for_chumpy()
        try:
            import smplx
        except ModuleNotFoundError as exc:  # pragma: no cover - env dependent
            raise ModuleNotFoundError(
                "smplx is required for MANO force-closure refinement"
            ) from exc
        mano_model_path = self.config.mano_root / "models"
        return smplx.MANO(
            model_path=mano_model_path.as_posix(),
            is_rhand=self.config.mano_side == "right",
            use_pca=False,
            flat_hand_mean=False,
            batch_size=1,
        )

    def _validate_config(self) -> None:
        if self.config.mano_side not in ("right", "left"):
            raise ValueError("mano_side must be 'right' or 'left'")
        mano_root = Path(self.config.mano_root).resolve()
        if not mano_root.is_dir():
            raise FileNotFoundError(f"MANO root does not exist: {mano_root}")
        mano_model = mano_root / "models" / f"MANO_{self.config.mano_side.upper()}.pkl"
        if not mano_model.is_file():
            raise FileNotFoundError(f"missing MANO model file: {mano_model}")
        if self.config.num_object_points <= 0:
            raise ValueError("num_object_points must be positive")
        if self.config.num_hand_contact_vertices <= 0:
            raise ValueError("num_hand_contact_vertices must be positive")
        if self.config.num_contact_points <= 0:
            raise ValueError("num_contact_points must be positive")
        if self.config.steps < 0:
            raise ValueError("steps must be non-negative")
        if self.config.cone_edges < 4:
            raise ValueError("cone_edges must be at least 4")
        if self.config.mu <= 0.0:
            raise ValueError("mu must be positive")

    def evaluate(
        self,
        *,
        object_points_t: torch.Tensor,
        init_result: ManoFitResult,
    ) -> ManoFitResult:
        object_center = object_points_t.mean(dim=0)
        object_normals = _estimate_inward_object_normals(object_points_t, center=object_center)
        target_weights = torch.full(
            (object_points_t.shape[0],),
            1.0 / float(object_points_t.shape[0]),
            dtype=torch.float32,
            device=self.device,
        )
        global_orient = torch.as_tensor(init_result.global_orient, dtype=torch.float32, device=self.device)
        hand_pose = torch.as_tensor(init_result.hand_pose, dtype=torch.float32, device=self.device)
        betas = torch.as_tensor(init_result.betas, dtype=torch.float32, device=self.device)
        transl = torch.as_tensor(init_result.transl, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            output = self._forward(global_orient, hand_pose, betas, transl)
            contact_vertices = output["vertices"].index_select(0, self._hand_contact_indices)
            contact_state = _select_soft_contact_state(
                hand_points=contact_vertices,
                object_points=object_points_t,
                object_normals=object_normals,
                target_weights=target_weights,
                center=object_center,
                config=self.config,
            )
            metrics = _static_metrics_from_contact_state(contact_state, self.config)
        metadata = {
            "refinement_stage": "static_force_closure_eval_only",
            "success": bool(metrics.admitted_static),
            "steps": 0,
            "num_object_points": int(object_points_t.shape[0]),
            "num_hand_contact_vertices": int(self._hand_contact_indices.shape[0]),
            "num_contact_points": int(self.config.num_contact_points),
            "device": str(self.device),
            "mu": float(self.config.mu),
            "cone_edges": int(self.config.cone_edges),
            "min_qfc_margin": float(self.config.min_qfc_margin),
            "contact_distance_threshold_m": float(self.config.contact_distance_threshold_m),
            "min_contact_regions": int(self.config.min_contact_regions),
            "final_static_metrics": metrics.__dict__,
            "history": [],
        }
        return ManoFitResult(
            global_orient=init_result.global_orient.astype(np.float32),
            hand_pose=init_result.hand_pose.astype(np.float32),
            betas=init_result.betas.astype(np.float32),
            transl=init_result.transl.astype(np.float32),
            vertices=output["vertices"].detach().cpu().numpy().astype(np.float32),
            joints=output["joints"].detach().cpu().numpy().astype(np.float32),
            loss=0.0,
            residual_rms=float(metrics.mean_contact_distance_m),
            metadata=metadata,
        )


def _select_soft_contact_state(
    *,
    hand_points: torch.Tensor,
    object_points: torch.Tensor,
    object_normals: torch.Tensor,
    target_weights: torch.Tensor,
    center: torch.Tensor,
    config: ForceClosureRefineConfig,
) -> dict[str, torch.Tensor]:
    distances = torch.cdist(hand_points.unsqueeze(0), object_points.unsqueeze(0), p=2)[0]
    nearest_distances, nearest_indices = distances.min(dim=1)
    contact_count = min(int(config.num_contact_points), int(hand_points.shape[0]))
    selected_distances, selected_hand_indices = torch.topk(
        nearest_distances,
        k=contact_count,
        largest=False,
    )
    selected_object_indices = nearest_indices.index_select(dim=0, index=selected_hand_indices)
    contact_points = hand_points.index_select(dim=0, index=selected_hand_indices)
    surface_points = object_points.index_select(dim=0, index=selected_object_indices)
    contact_normals = object_normals.index_select(dim=0, index=selected_object_indices)
    matched_weights = target_weights.index_select(dim=0, index=selected_object_indices)
    soft_weights = matched_weights * torch.exp(
        -selected_distances / float(config.contact_temperature_m)
    )
    soft_weights = soft_weights / torch.clamp(soft_weights.sum(), min=1e-8)
    qfc_margin, wrench_balance = _force_closure_margin(
        contact_points=contact_points,
        normals=contact_normals,
        center=center,
        contact_weights=soft_weights,
        mu=float(config.mu),
        cone_edges=int(config.cone_edges),
    )
    object_to_hand = torch.cdist(object_points.unsqueeze(0), hand_points.unsqueeze(0), p=2)[0]
    return {
        "contact_points": contact_points,
        "surface_points": surface_points,
        "contact_distances": selected_distances,
        "contact_normals": contact_normals,
        "contact_weights": soft_weights,
        "mean_distance": selected_distances.mean(),
        "max_distance": selected_distances.max(),
        "object_to_hand_distance": object_to_hand.min(dim=1).values.mean(),
        "qfc_margin": qfc_margin,
        "wrench_balance": wrench_balance,
    }


def _static_metrics_from_contact_state(
    state: dict[str, torch.Tensor],
    config: ForceClosureRefineConfig,
) -> StaticForceClosureMetrics:
    contact_distances = state["contact_distances"].detach()
    surface_points = state["surface_points"].detach()
    active = contact_distances <= float(config.contact_distance_threshold_m)
    active_count = int(active.sum().detach().cpu())
    if active_count > 0:
        active_points = surface_points[active]
        contact_region_count = _contact_region_count(
            active_points.detach().cpu().numpy(),
            grid_m=float(config.contact_region_grid_m),
        )
    else:
        contact_region_count = 0
    qfc_margin = float(state["qfc_margin"].detach().cpu())
    qfc_loss = float(
        torch.relu(
            torch.as_tensor(config.min_qfc_margin, dtype=state["qfc_margin"].dtype, device=state["qfc_margin"].device)
            - state["qfc_margin"]
        )
        .square()
        .detach()
        .cpu()
    )
    contact_feasible = active_count >= int(config.min_contact_regions)
    force_closure = qfc_margin > float(config.min_qfc_margin)
    return StaticForceClosureMetrics(
        qfc_margin=qfc_margin,
        qfc_loss=qfc_loss,
        wrench_balance=float(state["wrench_balance"].detach().cpu()),
        contact_count=active_count,
        contact_region_count=contact_region_count,
        mean_contact_distance_m=float(contact_distances.mean().detach().cpu()),
        max_contact_distance_m=float(contact_distances.max().detach().cpu()),
        contact_feasible=bool(contact_feasible),
        force_closure=bool(force_closure),
        admitted_static=bool(
            contact_feasible
            and contact_region_count >= int(config.min_contact_regions)
            and force_closure
        ),
    )


def _force_closure_margin(
    *,
    contact_points: torch.Tensor,
    normals: torch.Tensor,
    center: torch.Tensor,
    contact_weights: torch.Tensor,
    mu: float,
    cone_edges: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    forces = _friction_cone_edge_forces(normals, mu=mu, edge_count=cone_edges)
    radii = contact_points - center.unsqueeze(0)
    torques = torch.cross(radii.unsqueeze(1).expand_as(forces), forces, dim=2)
    torque_scale = torch.clamp(torch.linalg.norm(radii, dim=1).mean(), min=0.02)
    wrenches = torch.cat([forces, torques / torque_scale], dim=2).reshape(-1, 6)
    wrenches = torch.nn.functional.normalize(wrenches, dim=1, eps=1e-8)
    edge_weights = contact_weights.unsqueeze(1).expand(-1, cone_edges).reshape(-1) / float(cone_edges)
    weighted_wrenches = wrenches * edge_weights.unsqueeze(1)
    gram = wrenches.transpose(0, 1) @ weighted_wrenches
    gram = 0.5 * (gram + gram.transpose(0, 1))
    eigenvalues = torch.linalg.eigvalsh(
        gram + 1e-6 * torch.eye(6, dtype=gram.dtype, device=gram.device)
    )
    net_wrench = weighted_wrenches.sum(dim=0)
    balance = net_wrench.square().mean()
    return eigenvalues.min(), balance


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
    reference_z = torch.tensor([0.0, 0.0, 1.0], dtype=normals.dtype, device=normals.device)
    reference_y = torch.tensor([0.0, 1.0, 0.0], dtype=normals.dtype, device=normals.device)
    use_z = torch.abs(normals[:, 2]) < 0.9
    reference = torch.where(use_z.unsqueeze(1), reference_z, reference_y)
    tangent_a = torch.nn.functional.normalize(
        torch.cross(reference.expand_as(normals), normals, dim=1),
        dim=1,
        eps=1e-8,
    )
    tangent_b = torch.nn.functional.normalize(
        torch.cross(normals, tangent_a, dim=1),
        dim=1,
        eps=1e-8,
    )
    return tangent_a, tangent_b


def _estimate_inward_object_normals(points: torch.Tensor, *, center: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(center.unsqueeze(0) - points, dim=1, eps=1e-8)


def _downsample_points(points: np.ndarray, *, count: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if points.shape[0] <= count:
        return points
    indices = np.linspace(0, points.shape[0] - 1, num=count, dtype=np.int64)
    return points[indices]


def _contact_region_count(points: np.ndarray, *, grid_m: float) -> int:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if points.shape[0] == 0:
        return 0
    cells = np.floor(points / np.float32(grid_m)).astype(np.int64)
    return int(np.unique(cells, axis=0).shape[0])


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
