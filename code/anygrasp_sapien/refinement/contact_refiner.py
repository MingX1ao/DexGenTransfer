from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from grasp_generator.retargeting.robot_hand_model import RobotHandModel, RobotHandSpec


@dataclass(frozen=True)
class ContactRefinementConfig:
    steps: int = 150
    learning_rate: float = 1e-2
    top_contact_points: int = 128
    contact_weight: float = 25.0
    seed_weight: float = 1.0
    joint_limit_weight: float = 5.0
    wrist_weight: float = 2.0
    max_wrist_translation_m: float = 0.04
    max_wrist_rotvec_rad: float = 0.35
    device: str = "auto"


@dataclass(frozen=True)
class ContactRefinementResult:
    robot_trans: np.ndarray
    robot_global_orient: np.ndarray
    robot_joints: np.ndarray
    history: list[dict[str, float]]
    metadata: dict[str, Any]


class ContactRefiner:
    def __init__(
        self,
        *,
        robot_spec: RobotHandSpec,
        config: ContactRefinementConfig | None = None,
    ) -> None:
        self.config = ContactRefinementConfig() if config is None else config
        if self.config.steps < 0:
            raise ValueError("steps must be non-negative")
        self.device = _resolve_device(self.config.device)
        self.hand_model = RobotHandModel(robot_spec).to(
            device=self.device,
            dtype=torch.float32,
        )

    def refine(
        self,
        *,
        object_points: np.ndarray,
        contact_scores: np.ndarray,
        seed_trans: np.ndarray,
        seed_global_orient: np.ndarray,
        seed_joints: np.ndarray,
    ) -> ContactRefinementResult:
        points_np, scores_np = _select_contact_points(
            object_points=object_points,
            contact_scores=contact_scores,
            count=int(self.config.top_contact_points),
        )
        points = torch.as_tensor(points_np, dtype=torch.float32, device=self.device)
        scores = torch.as_tensor(scores_np, dtype=torch.float32, device=self.device)
        scores = scores / torch.clamp(scores.sum(), min=1e-6)
        trans0 = torch.as_tensor(
            seed_trans,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, 3)
        orient0 = torch.as_tensor(
            seed_global_orient,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, 3)
        joints0 = torch.as_tensor(seed_joints, dtype=torch.float32, device=self.device).reshape(
            1,
            self.hand_model.num_joints,
        )
        joints0 = self.hand_model.clamp_joints(joints0)

        trans_delta = torch.nn.Parameter(torch.zeros_like(trans0))
        orient_delta = torch.nn.Parameter(torch.zeros_like(orient0))
        joints = torch.nn.Parameter(joints0.clone())
        optimizer = torch.optim.Adam(
            [trans_delta, orient_delta, joints],
            lr=float(self.config.learning_rate),
        )
        history: list[dict[str, float]] = []

        for step in range(int(self.config.steps)):
            optimizer.zero_grad(set_to_none=True)
            trans, orient = self._bounded_wrist(trans0, orient0, trans_delta, orient_delta)
            landmarks = self.hand_model.landmarks(
                trans=trans,
                global_orient=orient,
                joints=joints,
            )[0]
            contact_loss = _weighted_contact_loss(landmarks, points, scores)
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
                + float(self.config.seed_weight) * seed_loss
                + float(self.config.wrist_weight) * wrist_loss
                + float(self.config.joint_limit_weight) * joint_limit_loss
            )
            total.backward()
            optimizer.step()
            with torch.no_grad():
                joints.copy_(self.hand_model.clamp_joints(joints))
            if step == 0 or step == self.config.steps - 1 or (step + 1) % 25 == 0:
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "contact": float(contact_loss.detach().cpu()),
                        "seed": float(seed_loss.detach().cpu()),
                        "wrist": float(wrist_loss.detach().cpu()),
                        "joint_limit": float(joint_limit_loss.detach().cpu()),
                    }
                )

        with torch.no_grad():
            trans, orient = self._bounded_wrist(trans0, orient0, trans_delta, orient_delta)
            final_joints = self.hand_model.clamp_joints(joints)
        return ContactRefinementResult(
            robot_trans=trans[0].detach().cpu().numpy().astype(np.float32),
            robot_global_orient=orient[0].detach().cpu().numpy().astype(np.float32),
            robot_joints=final_joints[0].detach().cpu().numpy().astype(np.float32),
            history=history,
            metadata={
                "selected_contact_points": int(points_np.shape[0]),
                "contact_score_min": float(scores_np.min()) if scores_np.size else 0.0,
                "contact_score_max": float(scores_np.max()) if scores_np.size else 0.0,
                "config": self.config.__dict__,
            },
        )

    def _bounded_wrist(
        self,
        trans0: torch.Tensor,
        orient0: torch.Tensor,
        trans_delta: torch.Tensor,
        orient_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_t = float(self.config.max_wrist_translation_m)
        max_r = float(self.config.max_wrist_rotvec_rad)
        trans = trans0 + max_t * torch.tanh(trans_delta)
        orient = orient0 + max_r * torch.tanh(orient_delta)
        return trans, orient


def _select_contact_points(
    *,
    object_points: np.ndarray,
    contact_scores: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(object_points, dtype=np.float32)
    scores = np.asarray(contact_scores, dtype=np.float32).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"object_points must have shape (N, 3), got {points.shape}")
    if scores.shape[0] != points.shape[0]:
        raise ValueError("contact_scores and object_points must have the same length")
    if count <= 0:
        raise ValueError("top_contact_points must be positive")
    selected_count = min(int(count), points.shape[0])
    order = np.argsort(scores)[-selected_count:]
    return points[order].astype(np.float32), scores[order].astype(np.float32)


def _weighted_contact_loss(
    landmarks: torch.Tensor,
    points: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    distances = torch.cdist(points.unsqueeze(0), landmarks.unsqueeze(0), p=2)[0]
    nearest = distances.min(dim=1).values
    return torch.sum(scores * nearest.square())


def _joint_limit_loss(
    joints: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    lower_violation = F.relu(lower.unsqueeze(0) - joints)
    upper_violation = F.relu(joints - upper.unsqueeze(0))
    return torch.mean(lower_violation.square() + upper_violation.square())


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
