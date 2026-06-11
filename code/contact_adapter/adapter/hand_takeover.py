from __future__ import annotations

from dataclasses import dataclass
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
    """Small differentiable hand takeover optimizer for integration tests.

    This is intentionally a runtime scaffold. It optimizes a TCP residual and
    available Shadow Hand joint targets toward the generated contact heatmap.
    The optimizer step count is the explicit debug threshold for handing control
    back to the VGN lift phase.
    """

    def __init__(
        self,
        *,
        joint_names: tuple[str, ...],
        steps: int = 25,
        learning_rate: float = 3e-2,
        max_tcp_residual_m: float = 0.04,
        target_count: int = 64,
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
        self.joint_names = tuple(joint_names)
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.max_tcp_residual_m = float(max_tcp_residual_m)
        self.target_count = int(target_count)
        self.device = _resolve_device(device)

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

        joint_init = np.asarray(current_joint_positions, dtype=np.float32).reshape(-1)
        if joint_init.size != len(self.joint_names):
            joint_init = np.zeros((len(self.joint_names),), dtype=np.float32)
        joint_target = torch.as_tensor(joint_init[None, :], dtype=torch.float32, device=self.device)
        joint_delta = torch.zeros_like(joint_target, requires_grad=True)
        residual_raw = torch.zeros((1, 3), dtype=torch.float32, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([joint_delta, residual_raw], lr=self.learning_rate)
        history: list[dict[str, float]] = []

        for step in range(self.steps):
            optimizer.zero_grad(set_to_none=True)
            residual = self.max_tcp_residual_m * torch.tanh(residual_raw)
            shifted = targets - residual
            centroid_loss = torch.sum(weights[:, None] * shifted.square())
            joint_loss = torch.mean(joint_delta.square()) if joint_delta.numel() else residual.sum() * 0.0
            residual_loss = torch.mean(residual.square())
            total = centroid_loss + 1e-3 * joint_loss + 1e-2 * residual_loss
            total.backward()
            optimizer.step()
            if step == 0 or step == self.steps - 1 or (step + 1) % 10 == 0:
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "centroid": float(centroid_loss.detach().cpu()),
                        "joint_prior": float(joint_loss.detach().cpu()),
                        "tcp_residual": float(residual_loss.detach().cpu()),
                    }
                )

        with torch.no_grad():
            residual = self.max_tcp_residual_m * torch.tanh(residual_raw)
            joints = joint_target + joint_delta
        gripper_T_hand = np.eye(4, dtype=np.float32)
        gripper_T_hand[:3, 3] = residual[0].detach().cpu().numpy().astype(np.float32)
        return HandTakeoverPlan(
            gripper_T_hand_target=gripper_T_hand,
            tcp_residual_translation=residual[0].detach().cpu().numpy().astype(np.float32),
            hand_joint_names=self.joint_names,
            hand_joint_positions=joints[0].detach().cpu().numpy().astype(np.float32),
            loss_history=tuple(history),
            metadata={
                "planner_id": "simple_gradient_hand_takeover_v0",
                "steps": self.steps,
                "learning_rate": self.learning_rate,
                "max_tcp_residual_m": self.max_tcp_residual_m,
                "target_count": int(topk.shape[0]),
                "device": str(self.device),
            },
        )


def _resolve_device(device: str) -> torch.device:
    request = str(device).strip().lower()
    if request in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={device} requested but CUDA is not available")
    return torch.device(request)
