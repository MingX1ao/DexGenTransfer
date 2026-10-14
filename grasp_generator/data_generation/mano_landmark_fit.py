from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grasp_generator.retargeting.mano_landmarks import (
    select_mano_landmarks,
    target_landmark_array,
)
from grasp_generator.retargeting.mano_model import create_mano_model_quietly


@dataclass(frozen=True)
class ManoLandmarkFitConfig:
    mano_root: Path
    mano_side: str = "right"
    device: str = "auto"
    steps: int = 200
    learning_rate: float = 2e-2
    landmark_weight: float = 20.0
    pose_reg_weight: float = 1e-4
    betas_reg_weight: float = 1e-3
    transl_reg_weight: float = 1e-4
    orient_reg_weight: float = 1e-4


@dataclass(frozen=True)
class ManoLandmarkFitResult:
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    transl: np.ndarray
    loss: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ManoLandmarkFitBatchResult:
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    transl: np.ndarray
    loss: np.ndarray
    metadata: list[dict[str, Any]]


class ManoLandmarkFitter:
    def __init__(self, config: ManoLandmarkFitConfig) -> None:
        self.config = config
        self.device = _resolve_device(config.device)
        self._validate_config()
        self._mano = self._create_mano_model().to(self.device)

    def fit(
        self,
        *,
        target_landmarks: dict[str, np.ndarray],
        init_global_orient: np.ndarray,
        init_hand_pose: np.ndarray,
        init_transl: np.ndarray,
        init_betas: np.ndarray | None = None,
    ) -> ManoLandmarkFitResult:
        target_names, target_points = target_landmark_array(target_landmarks)
        target_t = torch.as_tensor(target_points, dtype=torch.float32, device=self.device)
        landmark_weights = torch.as_tensor(
            _landmark_weights(target_names),
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)
        global_orient0 = torch.as_tensor(np.asarray(init_global_orient, dtype=np.float32).reshape(3), device=self.device)
        hand_pose0 = torch.as_tensor(np.asarray(init_hand_pose, dtype=np.float32).reshape(45), device=self.device)
        transl0 = torch.as_tensor(np.asarray(init_transl, dtype=np.float32).reshape(3), device=self.device)
        betas0 = torch.zeros(10, dtype=torch.float32, device=self.device) if init_betas is None else torch.as_tensor(np.asarray(init_betas, dtype=np.float32).reshape(10), device=self.device)

        global_orient = torch.nn.Parameter(global_orient0.clone())
        hand_pose = torch.nn.Parameter(hand_pose0.clone())
        transl = torch.nn.Parameter(transl0.clone())
        betas = torch.nn.Parameter(betas0.clone())
        optimizer = torch.optim.Adam([global_orient, hand_pose, transl, betas], lr=float(self.config.learning_rate))
        history: list[dict[str, float]] = []
        for step in range(self.config.steps):
            optimizer.zero_grad(set_to_none=True)
            pred = self._mano_landmarks(global_orient, hand_pose, betas, transl)
            landmark_loss = torch.mean(landmark_weights * (pred - target_t) ** 2)
            pose_reg = torch.mean((hand_pose - hand_pose0) ** 2)
            betas_reg = torch.mean((betas - betas0) ** 2)
            transl_reg = torch.mean((transl - transl0) ** 2)
            orient_reg = torch.mean((global_orient - global_orient0) ** 2)
            total = (
                float(self.config.landmark_weight) * landmark_loss
                + float(self.config.pose_reg_weight) * pose_reg
                + float(self.config.betas_reg_weight) * betas_reg
                + float(self.config.transl_reg_weight) * transl_reg
                + float(self.config.orient_reg_weight) * orient_reg
            )
            total.backward()
            optimizer.step()
            if step == 0 or step == self.config.steps - 1 or (step + 1) % 20 == 0:
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "weighted_landmark_rmse_m": float(torch.sqrt(landmark_loss).detach().cpu()),
                    }
                )
        pred = self._mano_landmarks(global_orient, hand_pose, betas, transl)
        rmse = torch.sqrt(torch.mean((pred - target_t) ** 2))
        weighted_rmse = torch.sqrt(torch.mean(landmark_weights * (pred - target_t) ** 2))
        metadata = {
            "target_landmark_names": target_names,
            "landmark_rmse_m": float(rmse.detach().cpu()),
            "weighted_landmark_rmse_m": float(weighted_rmse.detach().cpu()),
            "history": history,
        }
        return ManoLandmarkFitResult(
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            hand_pose=hand_pose.detach().cpu().numpy().astype(np.float32),
            betas=betas.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            loss=float(history[-1]["total"]) if history else 0.0,
            metadata=metadata,
        )

    def fit_batch(
        self,
        *,
        target_landmarks: np.ndarray,
        init_global_orient: np.ndarray,
        init_hand_pose: np.ndarray,
        init_transl: np.ndarray,
        init_betas: np.ndarray | None = None,
    ) -> ManoLandmarkFitBatchResult:
        target_landmarks = np.asarray(target_landmarks, dtype=np.float32)
        if target_landmarks.ndim != 3 or target_landmarks.shape[1:] != (16, 3):
            raise ValueError(
                f"target_landmarks must have shape (B, 16, 3), got {target_landmarks.shape}"
            )
        batch_size = int(target_landmarks.shape[0])
        target_t = torch.as_tensor(target_landmarks, dtype=torch.float32, device=self.device)
        landmark_weights = torch.as_tensor(
            _landmark_weights(list(_target_landmark_names())),
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)
        global_orient0 = torch.as_tensor(
            np.asarray(init_global_orient, dtype=np.float32).reshape(batch_size, 3),
            device=self.device,
        )
        hand_pose0 = torch.as_tensor(
            np.asarray(init_hand_pose, dtype=np.float32).reshape(batch_size, 45),
            device=self.device,
        )
        transl0 = torch.as_tensor(
            np.asarray(init_transl, dtype=np.float32).reshape(batch_size, 3),
            device=self.device,
        )
        betas0 = (
            torch.zeros((batch_size, 10), dtype=torch.float32, device=self.device)
            if init_betas is None
            else torch.as_tensor(
                np.asarray(init_betas, dtype=np.float32).reshape(batch_size, 10),
                device=self.device,
            )
        )

        global_orient = torch.nn.Parameter(global_orient0.clone())
        hand_pose = torch.nn.Parameter(hand_pose0.clone())
        transl = torch.nn.Parameter(transl0.clone())
        betas = torch.nn.Parameter(betas0.clone())
        optimizer = torch.optim.Adam(
            [global_orient, hand_pose, transl, betas],
            lr=float(self.config.learning_rate),
        )
        history: list[dict[str, float]] = []
        for step in range(self.config.steps):
            optimizer.zero_grad(set_to_none=True)
            pred = self._mano_landmarks_batch(global_orient, hand_pose, betas, transl)
            per_landmark_loss = landmark_weights * (pred - target_t) ** 2
            landmark_loss = torch.mean(per_landmark_loss)
            pose_reg = torch.mean((hand_pose - hand_pose0) ** 2)
            betas_reg = torch.mean((betas - betas0) ** 2)
            transl_reg = torch.mean((transl - transl0) ** 2)
            orient_reg = torch.mean((global_orient - global_orient0) ** 2)
            total = (
                float(self.config.landmark_weight) * landmark_loss
                + float(self.config.pose_reg_weight) * pose_reg
                + float(self.config.betas_reg_weight) * betas_reg
                + float(self.config.transl_reg_weight) * transl_reg
                + float(self.config.orient_reg_weight) * orient_reg
            )
            total.backward()
            optimizer.step()
            if step == 0 or step == self.config.steps - 1 or (step + 1) % 20 == 0:
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "weighted_landmark_rmse_m": float(torch.sqrt(landmark_loss).detach().cpu()),
                    }
                )

        pred = self._mano_landmarks_batch(global_orient, hand_pose, betas, transl)
        diff = pred - target_t
        rmse = torch.sqrt(torch.mean(diff.square(), dim=(1, 2)))
        weighted_rmse = torch.sqrt(torch.mean(landmark_weights * diff.square(), dim=(1, 2)))
        per_sample_loss = (
            float(self.config.landmark_weight) * torch.mean(landmark_weights * diff.square(), dim=(1, 2))
            + float(self.config.pose_reg_weight) * torch.mean((hand_pose - hand_pose0) ** 2, dim=1)
            + float(self.config.betas_reg_weight) * torch.mean((betas - betas0) ** 2, dim=1)
            + float(self.config.transl_reg_weight) * torch.mean((transl - transl0) ** 2, dim=1)
            + float(self.config.orient_reg_weight) * torch.mean((global_orient - global_orient0) ** 2, dim=1)
        )
        rmse_np = rmse.detach().cpu().numpy().astype(np.float32)
        weighted_rmse_np = weighted_rmse.detach().cpu().numpy().astype(np.float32)
        loss_np = per_sample_loss.detach().cpu().numpy().astype(np.float32)
        metadata = [
            {
                "target_landmark_names": list(_target_landmark_names()),
                "landmark_rmse_m": float(rmse_np[index]),
                "weighted_landmark_rmse_m": float(weighted_rmse_np[index]),
                "history": history,
            }
            for index in range(batch_size)
        ]
        return ManoLandmarkFitBatchResult(
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            hand_pose=hand_pose.detach().cpu().numpy().astype(np.float32),
            betas=betas.detach().cpu().numpy().astype(np.float32),
            transl=transl.detach().cpu().numpy().astype(np.float32),
            loss=loss_np,
            metadata=metadata,
        )

    def _mano_landmarks(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
        transl: torch.Tensor,
    ) -> torch.Tensor:
        output = self._mano(
            global_orient=global_orient.view(1, 3),
            hand_pose=hand_pose.view(1, 45),
            betas=betas.view(1, 10),
            transl=transl.view(1, 3),
        )
        return select_mano_landmarks(output.joints[0], output.vertices[0])

    def _mano_landmarks_batch(
        self,
        global_orient: torch.Tensor,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
        transl: torch.Tensor,
    ) -> torch.Tensor:
        output = self._mano(
            global_orient=global_orient,
            hand_pose=hand_pose,
            betas=betas,
            transl=transl,
        )
        return torch.stack(
            [
                output.joints[:, 0],
                output.joints[:, 14],
                output.joints[:, 15],
                output.vertices[:, 745],
                output.joints[:, 2],
                output.joints[:, 3],
                output.vertices[:, 317],
                output.joints[:, 5],
                output.joints[:, 6],
                output.vertices[:, 444],
                output.joints[:, 11],
                output.joints[:, 12],
                output.vertices[:, 556],
                output.joints[:, 8],
                output.joints[:, 9],
                output.vertices[:, 673],
            ],
            dim=1,
        )

    def _create_mano_model(self) -> Any:
        return create_mano_model_quietly(
            model_path=(self.config.mano_root / "models").as_posix(),
            is_rhand=self.config.mano_side == "right",
            use_pca=False,
            flat_hand_mean=False,
            batch_size=1,
        )

    def _validate_config(self) -> None:
        if self.config.mano_side not in ("right", "left"):
            raise ValueError("mano_side must be 'right' or 'left'")
        model = self.config.mano_root / "models" / f"MANO_{self.config.mano_side.upper()}.pkl"
        if not model.is_file():
            raise FileNotFoundError(f"missing MANO model file: {model}")

def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _target_landmark_names() -> tuple[str, ...]:
    return (
        "palm",
        "thumb_middle",
        "thumb_distal",
        "thumb_tip",
        "index_middle",
        "index_distal",
        "index_tip",
        "middle_middle",
        "middle_distal",
        "middle_tip",
        "ring_middle",
        "ring_distal",
        "ring_tip",
        "pinky_middle",
        "pinky_distal",
        "pinky_tip",
    )


def _landmark_weights(names: list[str]) -> np.ndarray:
    weights = np.ones(len(names), dtype=np.float32)
    for index, name in enumerate(names):
        if name.endswith("_tip"):
            weights[index] = 2.0
        if name == "pinky_tip":
            weights[index] = 3.0
    return weights
