from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from anygrasp_sapien.refinement.contact_refiner import (
    _estimate_outward_normals,
    _joint_limit_loss,
    _penetration_loss,
    _penetration_metrics,
    _point_cloud_sdf,
    _resolve_device,
    _validate_sdf_points,
    _weighted_contact_losses,
)
from grasp_generator.retargeting.robot_hand_model import (
    FINGER_NAMES,
    RobotHandModel,
    RobotHandSpec,
)


@dataclass(frozen=True)
class SemanticContactRefinementConfig:
    steps: int = 20
    learning_rate: float = 1e-2
    top_contact_points_per_finger: int = 32
    contact_weight: float = 5.0
    contact_normal_weight: float = 1e-3
    coverage_weight: float = 0.25
    seed_weight: float = 1.0
    joint_limit_weight: float = 5.0
    wrist_weight: float = 2.0
    penetration_weight: float = 200.0
    penetration_margin_m: float = 4e-3
    sdf_normal_neighbors: int = 16
    collision_surface_samples_per_geometry: int = 64
    max_wrist_translation_m: float = 0.04
    max_wrist_rotvec_rad: float = 0.35
    contact_recall_threshold_m: float = 5e-3
    device: str = "auto"
    record_history: bool = False


@dataclass(frozen=True)
class SemanticContactRefinementResult:
    robot_trans: np.ndarray
    robot_global_orient: np.ndarray
    robot_joints: np.ndarray
    history: list[dict[str, float]]
    metadata: dict[str, Any]


class SemanticContactRefiner:
    def __init__(
        self,
        *,
        robot_spec: RobotHandSpec,
        config: SemanticContactRefinementConfig,
    ) -> None:
        self.config = config
        _validate_config(config)
        self.device = _resolve_device(config.device)
        self.hand_model = RobotHandModel(robot_spec).to(
            device=self.device,
            dtype=torch.float32,
        )

    def refine(
        self,
        *,
        object_points: np.ndarray,
        contact_scores: np.ndarray,
        contact_binary: np.ndarray,
        contact_finger_labels: np.ndarray,
        sdf_object_points: np.ndarray,
        seed_trans: np.ndarray,
        seed_global_orient: np.ndarray,
        seed_joints: np.ndarray,
    ) -> SemanticContactRefinementResult:
        points_np = _validate_sdf_points(object_points)
        targets_np = _select_finger_targets(
            points_np,
            contact_scores,
            contact_binary,
            contact_finger_labels,
            count=int(self.config.top_contact_points_per_finger),
        )
        surface_points = torch.as_tensor(
            points_np, dtype=torch.float32, device=self.device
        )
        surface_normals = _estimate_outward_normals(
            surface_points,
            neighbors=int(self.config.sdf_normal_neighbors),
        )
        targets = {
            finger: (
                torch.as_tensor(points, dtype=torch.float32, device=self.device),
                torch.as_tensor(scores, dtype=torch.float32, device=self.device),
                surface_normals[
                    torch.as_tensor(indices, dtype=torch.long, device=self.device)
                ],
            )
            for finger, (points, scores, indices) in targets_np.items()
        }
        sdf_np = _validate_sdf_points(sdf_object_points)
        sdf_points = torch.as_tensor(sdf_np, dtype=torch.float32, device=self.device)
        sdf_normals = _estimate_outward_normals(
            sdf_points,
            neighbors=int(self.config.sdf_normal_neighbors),
        )

        trans0 = torch.as_tensor(
            seed_trans, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        orient0 = torch.as_tensor(
            seed_global_orient, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        joints0 = self.hand_model.clamp_joints(
            torch.as_tensor(
                seed_joints, dtype=torch.float32, device=self.device
            ).reshape(1, self.hand_model.num_joints)
        )
        trans_delta = torch.nn.Parameter(torch.zeros_like(trans0))
        orient_delta = torch.nn.Parameter(torch.zeros_like(orient0))
        joints = torch.nn.Parameter(joints0.clone())
        optimizer = torch.optim.Adam(
            [trans_delta, orient_delta, joints],
            lr=float(self.config.learning_rate),
        )
        history: list[dict[str, float]] = []
        initial_penetration: dict[str, float] | None = None

        for step in range(int(self.config.steps)):
            optimizer.zero_grad(set_to_none=True)
            trans, orient = self._bounded_wrist(
                trans0, orient0, trans_delta, orient_delta
            )
            contact_losses = []
            normal_losses = []
            coverage_losses = []
            for finger, (target_points, scores, target_normals) in targets.items():
                hand_points, hand_normals = self.hand_model.collision_surface_samples(
                    trans=trans,
                    global_orient=orient,
                    joints=joints,
                    samples_per_geometry=int(
                        self.config.collision_surface_samples_per_geometry
                    ),
                    link_names=self.hand_model.spec.finger_contact_links[finger],
                )
                normalized_scores = scores / torch.clamp(scores.sum(), min=1e-6)
                contact_loss, normal_loss = _weighted_contact_losses(
                    hand_points[0],
                    hand_normals[0],
                    target_points,
                    target_normals,
                    normalized_scores,
                )
                contact_losses.append(contact_loss)
                normal_losses.append(normal_loss)
                coverage_losses.append(
                    torch.cdist(hand_points, target_points.unsqueeze(0))[0]
                    .min(dim=1)
                    .values.square()
                    .mean()
                )
            contact_loss = torch.stack(contact_losses).mean()
            normal_loss = torch.stack(normal_losses).mean()
            coverage_loss = torch.stack(coverage_losses).mean()

            collision_points = self.hand_model.collision_surface_points(
                trans=trans,
                global_orient=orient,
                joints=joints,
                samples_per_geometry=int(
                    self.config.collision_surface_samples_per_geometry
                ),
            )[0]
            signed_distances = _point_cloud_sdf(
                collision_points, sdf_points, sdf_normals
            )
            penetration_loss = _penetration_loss(
                signed_distances,
                margin_m=float(self.config.penetration_margin_m),
            )
            if initial_penetration is None:
                initial_penetration = _penetration_metrics(signed_distances)
            seed_loss = torch.mean((joints - joints0).square())
            wrist_loss = torch.mean((trans - trans0).square()) + torch.mean(
                (orient - orient0).square()
            )
            joint_limit_loss = _joint_limit_loss(
                joints,
                self.hand_model.joint_limits.lower,
                self.hand_model.joint_limits.upper,
            )
            total = (
                float(self.config.contact_weight) * contact_loss
                + float(self.config.contact_normal_weight) * normal_loss
                + float(self.config.coverage_weight) * coverage_loss
                + float(self.config.seed_weight) * seed_loss
                + float(self.config.wrist_weight) * wrist_loss
                + float(self.config.joint_limit_weight) * joint_limit_loss
                + float(self.config.penetration_weight) * penetration_loss
            )
            total.backward()
            optimizer.step()
            with torch.no_grad():
                joints.copy_(self.hand_model.clamp_joints(joints))
            if self.config.record_history and (
                step == 0 or step == self.config.steps - 1 or (step + 1) % 25 == 0
            ):
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "contact": float(contact_loss.detach().cpu()),
                        "contact_normal": float(normal_loss.detach().cpu()),
                        "coverage": float(coverage_loss.detach().cpu()),
                        "seed": float(seed_loss.detach().cpu()),
                        "wrist": float(wrist_loss.detach().cpu()),
                        "joint_limit": float(joint_limit_loss.detach().cpu()),
                        "penetration": float(penetration_loss.detach().cpu()),
                    }
                )

        with torch.no_grad():
            trans, orient = self._bounded_wrist(
                trans0, orient0, trans_delta, orient_delta
            )
            final_joints = self.hand_model.clamp_joints(joints)
            final_collision_points = self.hand_model.collision_surface_points(
                trans=trans,
                global_orient=orient,
                joints=final_joints,
                samples_per_geometry=int(
                    self.config.collision_surface_samples_per_geometry
                ),
            )[0]
            final_signed_distances = _point_cloud_sdf(
                final_collision_points, sdf_points, sdf_normals
            )
            final_penetration = _penetration_metrics(final_signed_distances)
            semantic_metrics = self._semantic_metrics(
                trans, orient, final_joints, targets
            )
            if initial_penetration is None:
                initial_penetration = dict(final_penetration)
        return SemanticContactRefinementResult(
            robot_trans=trans[0].detach().cpu().numpy().astype(np.float32),
            robot_global_orient=orient[0].detach().cpu().numpy().astype(np.float32),
            robot_joints=final_joints[0].detach().cpu().numpy().astype(np.float32),
            history=history,
            metadata={
                "refinement_stage": "semantic_contact",
                "active_fingers": list(targets),
                "selected_points_per_finger": {
                    finger: int(values[0].shape[0])
                    for finger, values in targets_np.items()
                },
                "semantic_metrics": semantic_metrics,
                "initial_penetration": initial_penetration,
                "final_penetration": final_penetration,
                "config": self.config.__dict__,
            },
        )

    def evaluate(
        self,
        *,
        object_points: np.ndarray,
        contact_scores: np.ndarray,
        contact_binary: np.ndarray,
        contact_finger_labels: np.ndarray,
        sdf_object_points: np.ndarray,
        robot_trans: np.ndarray,
        robot_global_orient: np.ndarray,
        robot_joints: np.ndarray,
    ) -> dict[str, Any]:
        points_np = _validate_sdf_points(object_points)
        selected = _select_finger_targets(
            points_np,
            contact_scores,
            contact_binary,
            contact_finger_labels,
            count=points_np.shape[0],
        )
        targets = {
            finger: (
                torch.as_tensor(points, dtype=torch.float32, device=self.device),
                torch.empty(0, device=self.device),
                torch.empty(0, device=self.device),
            )
            for finger, (points, _, _) in selected.items()
        }
        trans = torch.as_tensor(
            robot_trans, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        orient = torch.as_tensor(
            robot_global_orient, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        joints = torch.as_tensor(
            robot_joints, dtype=torch.float32, device=self.device
        ).reshape(1, self.hand_model.num_joints)
        sdf_points = torch.as_tensor(
            _validate_sdf_points(sdf_object_points),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            collision_points = self.hand_model.collision_surface_points(
                trans=trans,
                global_orient=orient,
                joints=joints,
                samples_per_geometry=int(
                    self.config.collision_surface_samples_per_geometry
                ),
            )[0]
            sdf_normals = _estimate_outward_normals(
                sdf_points,
                neighbors=int(self.config.sdf_normal_neighbors),
            )
            signed_distances = _point_cloud_sdf(
                collision_points, sdf_points, sdf_normals
            )
            return {
                "semantic": self._semantic_metrics(trans, orient, joints, targets),
                "penetration": _penetration_metrics(signed_distances),
            }

    def _bounded_wrist(
        self,
        trans0: torch.Tensor,
        orient0: torch.Tensor,
        trans_delta: torch.Tensor,
        orient_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trans = trans0 + float(self.config.max_wrist_translation_m) * torch.tanh(
            trans_delta
        )
        orient = orient0 + float(self.config.max_wrist_rotvec_rad) * torch.tanh(
            orient_delta
        )
        return trans, orient

    def _semantic_metrics(
        self,
        trans: torch.Tensor,
        orient: torch.Tensor,
        joints: torch.Tensor,
        targets: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> dict[str, Any]:
        hand_groups = []
        hand_labels = []
        for finger_id, finger in enumerate(FINGER_NAMES, start=1):
            points = self.hand_model.collision_surface_points(
                trans=trans,
                global_orient=orient,
                joints=joints,
                samples_per_geometry=int(
                    self.config.collision_surface_samples_per_geometry
                ),
                link_names=self.hand_model.spec.finger_contact_links[finger],
            )[0]
            hand_groups.append(points)
            hand_labels.append(
                torch.full(
                    (points.shape[0],), finger_id, dtype=torch.long, device=self.device
                )
            )
        all_hand_points = torch.cat(hand_groups)
        all_hand_labels = torch.cat(hand_labels)
        per_finger: dict[str, dict[str, float]] = {}
        correct_distances = []
        semantic_matches = []
        for finger_id, finger in enumerate(FINGER_NAMES, start=1):
            if finger not in targets:
                continue
            target_points = targets[finger][0]
            correct = torch.cdist(
                target_points.unsqueeze(0), hand_groups[finger_id - 1].unsqueeze(0)
            )[0].min(dim=1).values
            nearest_all = torch.cdist(
                target_points.unsqueeze(0), all_hand_points.unsqueeze(0)
            )[0].argmin(dim=1)
            matches = all_hand_labels[nearest_all] == finger_id
            correct_distances.append(correct)
            semantic_matches.append(matches)
            per_finger[finger] = {
                "mean_distance_m": float(correct.mean().cpu()),
                "max_distance_m": float(correct.max().cpu()),
                "recall": float(
                    (correct <= float(self.config.contact_recall_threshold_m))
                    .float()
                    .mean()
                    .cpu()
                ),
                "semantic_match_rate": float(matches.float().mean().cpu()),
            }
        distances = torch.cat(correct_distances)
        matches = torch.cat(semantic_matches)
        return {
            "mean_distance_m": float(distances.mean().cpu()),
            "max_distance_m": float(distances.max().cpu()),
            "recall": float(
                (distances <= float(self.config.contact_recall_threshold_m))
                .float()
                .mean()
                .cpu()
            ),
            "semantic_match_rate": float(matches.float().mean().cpu()),
            "per_finger": per_finger,
        }


def _select_finger_targets(
    object_points: np.ndarray,
    contact_scores: np.ndarray,
    contact_binary: np.ndarray,
    contact_finger_labels: np.ndarray,
    *,
    count: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    scores = np.asarray(contact_scores, dtype=np.float32).reshape(-1)
    binary = np.asarray(contact_binary, dtype=np.float32).reshape(-1)
    labels = np.asarray(contact_finger_labels, dtype=np.int64).reshape(-1)
    expected = object_points.shape[0]
    if (
        scores.shape[0] != expected
        or binary.shape[0] != expected
        or labels.shape[0] != expected
    ):
        raise ValueError("contact arrays must align with object_points")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(binary)):
        raise ValueError("contact scores and binary labels must be finite")
    if np.any((labels < 0) | (labels > len(FINGER_NAMES))):
        raise ValueError("contact_finger_labels must be in [0, 5]")
    binary_mask = binary > 0.5
    if not np.array_equal(labels > 0, binary_mask):
        raise ValueError("contact binary mask and finger labels disagree")
    if count <= 0:
        raise ValueError("top_contact_points_per_finger must be positive")
    selected = {}
    for finger_id, finger in enumerate(FINGER_NAMES, start=1):
        indices = np.flatnonzero(labels == finger_id)
        if indices.size == 0:
            continue
        order = indices[np.argsort(scores[indices])[-min(count, indices.size) :]]
        selected[finger] = (
            object_points[order].astype(np.float32),
            scores[order].astype(np.float32),
            order.astype(np.int64),
        )
    if not selected:
        raise ValueError("sample has no finger contact targets")
    return selected


def _validate_config(config: SemanticContactRefinementConfig) -> None:
    if config.steps < 0:
        raise ValueError("steps must be non-negative")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if config.top_contact_points_per_finger <= 0:
        raise ValueError("top_contact_points_per_finger must be positive")
    if config.sdf_normal_neighbors < 3:
        raise ValueError("sdf_normal_neighbors must be at least 3")
    if config.collision_surface_samples_per_geometry <= 0:
        raise ValueError("collision_surface_samples_per_geometry must be positive")
    nonnegative = (
        config.contact_weight,
        config.contact_normal_weight,
        config.coverage_weight,
        config.seed_weight,
        config.joint_limit_weight,
        config.wrist_weight,
        config.penetration_weight,
        config.penetration_margin_m,
        config.max_wrist_translation_m,
        config.max_wrist_rotvec_rad,
        config.contact_recall_threshold_m,
    )
    if any(value < 0 for value in nonnegative):
        raise ValueError(
            "semantic refinement weights and distance bounds must be non-negative"
        )
