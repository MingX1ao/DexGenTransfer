from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES


@dataclass(frozen=True)
class RobotHandSpec:
    name: str
    urdf_path: Path
    landmark_links: dict[str, str]
    mano_to_joint_seed: Callable[[np.ndarray, list[str]], np.ndarray] | None = None
    mano_to_global_orient_seed: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        missing = sorted(set(MANO_LANDMARK_NAMES).difference(self.landmark_links))
        extra = sorted(set(self.landmark_links).difference(MANO_LANDMARK_NAMES))
        if missing or extra:
            raise ValueError(
                "landmark_links must match MANO landmarks exactly. "
                f"Missing: {missing}, extra: {extra}"
            )


@dataclass(frozen=True)
class RobotJointLimits:
    joint_names: list[str]
    lower: torch.Tensor
    upper: torch.Tensor


class RobotHandModel:
    """Differentiable URDF hand wrapper for landmark retargeting."""

    def __init__(self, spec: RobotHandSpec) -> None:
        self.spec = spec
        self.urdf_path = Path(spec.urdf_path)
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"URDF path does not exist: {self.urdf_path}")

        import pytorch_kinematics as pk
        from pytorch_kinematics.transforms.rotation_conversions import (
            axis_angle_to_matrix,
        )

        self._pk = pk
        self._axis_angle_to_matrix = axis_angle_to_matrix
        self.chain = pk.build_chain_from_urdf(self.urdf_path.read_bytes())
        self.joint_names = list(self.chain.get_joint_parameter_names())
        if not self.joint_names:
            raise RuntimeError(f"No actuated joints found in URDF: {self.urdf_path}")
        self.link_names = tuple(self.chain.get_link_names())
        unknown_links = sorted(set(spec.landmark_links.values()).difference(self.link_names))
        if unknown_links:
            raise ValueError(
                f"Robot hand spec references unknown URDF links: {unknown_links}"
            )
        self.joint_limits = self._load_joint_limits()
        self._device = torch.device("cpu")
        self._dtype = torch.float32

    def to(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> RobotHandModel:
        target_device = device or self._device
        target_dtype = dtype or self._dtype
        self.chain = self.chain.to(device=target_device, dtype=target_dtype)
        # pytorch_kinematics traverses these tensors from Python and repeatedly
        # calls .item() on them.  Keeping static topology on CUDA therefore
        # introduces a device synchronization for every visited frame/joint.
        # They are indices/control-flow data, not differentiable model state.
        self.chain.parents_indices = [
            indices.cpu() for indices in self.chain.parents_indices
        ]
        self.chain.joint_indices = self.chain.joint_indices.cpu()
        self.chain.joint_type_indices = self.chain.joint_type_indices.cpu()
        self.joint_limits = RobotJointLimits(
            joint_names=self.joint_limits.joint_names,
            lower=self.joint_limits.lower.to(device=target_device, dtype=target_dtype),
            upper=self.joint_limits.upper.to(device=target_device, dtype=target_dtype),
        )
        self._device = target_device
        self._dtype = target_dtype
        return self

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def clamp_joints(self, joints: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            joints,
            min=self.joint_limits.lower.unsqueeze(0),
            max=self.joint_limits.upper.unsqueeze(0),
        )

    def landmarks(
        self,
        *,
        trans: torch.Tensor,
        global_orient: torch.Tensor,
        joints: torch.Tensor,
    ) -> torch.Tensor:
        if trans.ndim != 2 or trans.shape[-1] != 3:
            raise ValueError(f"trans must have shape (B, 3), got {tuple(trans.shape)}")
        if global_orient.ndim != 2 or global_orient.shape[-1] != 3:
            raise ValueError(
                f"global_orient must have shape (B, 3), got {tuple(global_orient.shape)}"
            )
        if joints.ndim != 2 or joints.shape[-1] != self.num_joints:
            raise ValueError(
                f"joints must have shape (B, {self.num_joints}), got {tuple(joints.shape)}"
            )
        if trans.shape[0] != global_orient.shape[0] or trans.shape[0] != joints.shape[0]:
            raise ValueError("trans, global_orient, and joints must share batch size")

        rotation = self._axis_angle_to_matrix(global_orient)
        fk_results = self.chain.forward_kinematics(joints)
        zero = torch.zeros(
            (trans.shape[0], 1, 3),
            dtype=trans.dtype,
            device=trans.device,
        )
        points = []
        for landmark_name in MANO_LANDMARK_NAMES:
            link_name = self.spec.landmark_links[landmark_name]
            link_point = fk_results[link_name].transform_points(zero)[:, 0, :]
            points.append(torch.matmul(link_point.unsqueeze(1), rotation.transpose(1, 2))[:, 0, :] + trans)
        return torch.stack(points, dim=1)

    def _load_joint_limits(self) -> RobotJointLimits:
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
            limit_by_name[joint_name] = (float(lower_text), float(upper_text))
        missing = [name for name in self.joint_names if name not in limit_by_name]
        if missing:
            raise RuntimeError(f"Missing joint limits for actuated joints: {missing}")
        lower = torch.tensor(
            [limit_by_name[name][0] for name in self.joint_names],
            dtype=torch.float32,
        )
        upper = torch.tensor(
            [limit_by_name[name][1] for name in self.joint_names],
            dtype=torch.float32,
        )
        return RobotJointLimits(joint_names=list(self.joint_names), lower=lower, upper=upper)


@dataclass(frozen=True)
class RobotHandLandmarkFitConfig:
    device: str = "auto"
    steps: int = 300
    learning_rate: float = 2e-2
    landmark_weight: float = 20.0
    joint_limit_weight: float = 1.0
    joint_reg_weight: float = 1e-3
    trans_reg_weight: float = 1e-4
    orient_reg_weight: float = 1e-4
    record_history: bool = False


@dataclass(frozen=True)
class RobotHandLandmarkFitResult:
    trans: np.ndarray
    global_orient: np.ndarray
    joints: np.ndarray
    loss: np.ndarray
    metadata: list[dict[str, Any]]


class RobotHandLandmarkFitter:
    def __init__(
        self,
        *,
        hand_model: RobotHandModel,
        config: RobotHandLandmarkFitConfig | None = None,
    ) -> None:
        self.config = RobotHandLandmarkFitConfig() if config is None else config
        if self.config.steps < 0:
            raise ValueError("steps must be non-negative")
        self.device = _resolve_device(self.config.device)
        self.hand_model = hand_model.to(device=self.device, dtype=torch.float32)

    def fit_batch(
        self,
        *,
        target_landmarks: np.ndarray,
        init_trans: np.ndarray,
        init_global_orient: np.ndarray,
        init_joints: np.ndarray | None = None,
    ) -> RobotHandLandmarkFitResult:
        target_landmarks = np.asarray(target_landmarks, dtype=np.float32)
        if target_landmarks.ndim != 3 or target_landmarks.shape[1:] != (16, 3):
            raise ValueError(
                f"target_landmarks must have shape (B, 16, 3), got {target_landmarks.shape}"
            )
        batch_size = int(target_landmarks.shape[0])
        target_t = torch.as_tensor(target_landmarks, dtype=torch.float32, device=self.device)
        trans0 = torch.as_tensor(
            np.asarray(init_trans, dtype=np.float32).reshape(batch_size, 3),
            dtype=torch.float32,
            device=self.device,
        )
        orient0 = torch.as_tensor(
            np.asarray(init_global_orient, dtype=np.float32).reshape(batch_size, 3),
            dtype=torch.float32,
            device=self.device,
        )
        if init_joints is None:
            raise ValueError("init_joints is required; initialize robot joints from MANO pose")
        joints0 = torch.as_tensor(
            np.asarray(init_joints, dtype=np.float32).reshape(
                batch_size,
                self.hand_model.num_joints,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        joints0 = self.hand_model.clamp_joints(joints0)

        trans = torch.nn.Parameter(trans0.clone())
        global_orient = torch.nn.Parameter(orient0.clone())
        joints = torch.nn.Parameter(joints0.clone())
        optimizer = torch.optim.Adam(
            [trans, global_orient, joints],
            lr=float(self.config.learning_rate),
        )
        landmark_weights = torch.as_tensor(
            _landmark_weights(),
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)
        history: list[dict[str, float]] = []
        for step in range(int(self.config.steps)):
            optimizer.zero_grad(set_to_none=True)
            pred = self.hand_model.landmarks(
                trans=trans,
                global_orient=global_orient,
                joints=joints,
            )
            diff = pred - target_t
            landmark_loss = torch.mean(landmark_weights * diff.square())
            joint_limit_loss = _joint_limit_loss(
                joints,
                self.hand_model.joint_limits.lower,
                self.hand_model.joint_limits.upper,
            )
            joint_reg = torch.mean((joints - joints0).square())
            trans_reg = torch.mean((trans - trans0).square())
            orient_reg = torch.mean((global_orient - orient0).square())
            total = (
                float(self.config.landmark_weight) * landmark_loss
                + float(self.config.joint_limit_weight) * joint_limit_loss
                + float(self.config.joint_reg_weight) * joint_reg
                + float(self.config.trans_reg_weight) * trans_reg
                + float(self.config.orient_reg_weight) * orient_reg
            )
            total.backward()
            optimizer.step()
            with torch.no_grad():
                joints.copy_(self.hand_model.clamp_joints(joints))
            if self.config.record_history and (
                step == 0 or step == self.config.steps - 1 or (step + 1) % 50 == 0
            ):
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "weighted_landmark_rmse_m": float(
                            torch.sqrt(landmark_loss).detach().cpu()
                        ),
                        "joint_limit_loss": float(joint_limit_loss.detach().cpu()),
                    }
                )

        pred = self.hand_model.landmarks(
            trans=trans,
            global_orient=global_orient,
            joints=joints,
        )
        diff = pred - target_t
        rmse = torch.sqrt(torch.mean(diff.square(), dim=(1, 2)))
        weighted_rmse = torch.sqrt(torch.mean(landmark_weights * diff.square(), dim=(1, 2)))
        per_sample_loss = float(self.config.landmark_weight) * torch.mean(
            landmark_weights * diff.square(),
            dim=(1, 2),
        )
        metadata = [
            {
                "target_landmark_names": list(MANO_LANDMARK_NAMES),
                "landmark_rmse_m": float(rmse[index].detach().cpu()),
                "weighted_landmark_rmse_m": float(weighted_rmse[index].detach().cpu()),
                "history": history,
            }
            for index in range(batch_size)
        ]
        return RobotHandLandmarkFitResult(
            trans=trans.detach().cpu().numpy().astype(np.float32),
            global_orient=global_orient.detach().cpu().numpy().astype(np.float32),
            joints=joints.detach().cpu().numpy().astype(np.float32),
            loss=per_sample_loss.detach().cpu().numpy().astype(np.float32),
            metadata=metadata,
        )


def _joint_limit_loss(
    joints: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    lower_violation = F.relu(lower.unsqueeze(0) - joints)
    upper_violation = F.relu(joints - upper.unsqueeze(0))
    return torch.mean(lower_violation.square() + upper_violation.square())


def _landmark_weights() -> np.ndarray:
    weights = np.ones(len(MANO_LANDMARK_NAMES), dtype=np.float32)
    for index, name in enumerate(MANO_LANDMARK_NAMES):
        if name.endswith("_tip"):
            weights[index] = 2.0
        if name == "pinky_tip":
            weights[index] = 3.0
    return weights


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
