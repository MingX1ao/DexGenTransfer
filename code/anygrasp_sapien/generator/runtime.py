from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anygrasp_sapien.generator.hand_registry import HandAdapter
from grasp_generator.datasets.packed_mano_dataset import GraspDataNormalizer, GraspTargetNormalizer
from grasp_generator.models import ContactMapHead, DDPMSchedule, GraspGeneratorModel
from grasp_generator.retargeting import ManoToRobotRetargetConfig, ManoToRobotRetargeter
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig


@dataclass(frozen=True)
class GeneratorRuntimeConfig:
    contact_checkpoint: Path
    backbone_weights: str = "ema"
    posterior_conditioning: str = "auto"
    mano_root: Path = Path("data/HandsAndObejects/mano")
    mano_side: str = "right"
    hand_assets_root: Path = Path("data/HandsAndObejects/hands")
    diffusion_steps: int = 100
    retarget_landmark_fit_steps: int = 50
    device: str = "auto"
    seed: int = 0


@dataclass(frozen=True)
class GeneratorRuntimeOutput:
    wrist_translation: np.ndarray
    mano_orient: np.ndarray
    mano_hand_pose: np.ndarray
    contact_scores: np.ndarray | None
    robot_trans: np.ndarray
    robot_global_orient: np.ndarray
    robot_joints: np.ndarray
    robot_joint_names: list[str]
    retarget_fit_error: dict[str, float]
    metadata: dict[str, Any]


class GeneratorRuntime:
    def __init__(
        self,
        *,
        config: GeneratorRuntimeConfig,
        hand_adapter: HandAdapter,
    ) -> None:
        self.config = config
        self.hand_adapter = hand_adapter
        self.device = _resolve_device(config.device)
        torch.manual_seed(int(config.seed))
        contact_checkpoint = _load_checkpoint(config.contact_checkpoint, self.device)
        backbone_checkpoint_path = _resolve_backbone_checkpoint_path(contact_checkpoint)
        backbone_checkpoint = _load_checkpoint(backbone_checkpoint_path, self.device)
        self.normalizer = _data_normalizer_from_checkpoint(backbone_checkpoint)
        self.target_normalizer = _target_normalizer_from_checkpoints(
            backbone_checkpoint,
            contact_checkpoint,
        )
        posterior_conditioning = _resolve_posterior_conditioning(
            backbone_checkpoint,
            contact_checkpoint=contact_checkpoint,
            requested=config.posterior_conditioning,
        )
        self.backbone = GraspGeneratorModel(
            posterior_conditioning=posterior_conditioning,
        ).to(self.device)
        _load_backbone_weights(
            self.backbone,
            backbone_checkpoint,
            weights=config.backbone_weights,
        )
        self.backbone.eval()
        self.diffusion_schedule = DDPMSchedule.create(
            num_steps=int(config.diffusion_steps),
            device=self.device,
        )
        self.mano_model = ManoModel(
            ManoModelConfig(
                mano_root=Path(config.mano_root),
                mano_side=str(config.mano_side),
            )
        )
        self.contact_head = self._load_contact_head(contact_checkpoint)
        robot_spec = hand_adapter.create_spec(config.hand_assets_root)
        self.retargeter = ManoToRobotRetargeter(
            robot_spec=robot_spec,
            config=ManoToRobotRetargetConfig(
                mano_root=Path(config.mano_root),
                mano_side=str(config.mano_side),
                device=str(config.device),
                landmark_fit_steps=int(config.retarget_landmark_fit_steps),
            ),
        )
        self.metadata = {
            "backbone_checkpoint": backbone_checkpoint_path.as_posix(),
            "contact_checkpoint": Path(config.contact_checkpoint).as_posix(),
            "backbone_weights": config.backbone_weights,
            "posterior_conditioning": posterior_conditioning,
            "data_normalization": self.normalizer.config(),
            "target_normalization": self.target_normalizer.config(),
            "point_translation_normalization": _point_translation_normalization_from_checkpoint(
                backbone_checkpoint
            ),
            "diffusion_steps": int(config.diffusion_steps),
            "seed": int(config.seed),
            "hand_type": hand_adapter.hand_type,
            "device": str(self.device),
        }

    @torch.no_grad()
    def run(
        self,
        points: np.ndarray,
        *,
        object_center: np.ndarray | None = None,
    ) -> GeneratorRuntimeOutput:
        center_raw = _resolve_runtime_object_center(
            object_center=object_center,
            contract=str(self.metadata.get("point_translation_normalization", "none")),
        )
        center_points = self.normalizer.normalize_points(center_raw)
        points_t = torch.as_tensor(
            _translate_runtime_points(points, center_points),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        prediction = self.backbone.sample(
            points_t,
            diffusion_schedule=self.diffusion_schedule,
        )
        wrist, mano_orient, mano_hand_pose = _denormalize_prediction(
            prediction,
            target_normalizer=self.target_normalizer,
        )
        wrist = (wrist + center_raw).astype(np.float32)
        contact_scores = self._predict_contact_scores(
            points_t=points_t,
            condition_feature=prediction.condition_feature,
            prior_mu=prediction.prior_mu,
        )
        init_orient = None
        if self.hand_adapter.orient_seed_from_mano_frame is not None:
            init_orient = self.hand_adapter.orient_seed_from_mano_frame(mano_orient)
        mano_transl = _mano_translation_for_wrist(
            mano_model=self.mano_model,
            wrist_translation=wrist,
            global_orient=mano_orient,
            hand_pose=mano_hand_pose,
        )
        with torch.enable_grad():
            robot = self.retargeter.retarget_sample(
                mano_global_orient=mano_orient,
                mano_hand_pose=mano_hand_pose,
                mano_transl=mano_transl,
                init_robot_global_orient=init_orient,
            )
        return GeneratorRuntimeOutput(
            wrist_translation=wrist,
            mano_orient=mano_orient,
            mano_hand_pose=mano_hand_pose,
            contact_scores=contact_scores,
            robot_trans=robot.robot_trans,
            robot_global_orient=robot.robot_global_orient,
            robot_joints=robot.robot_joints,
            robot_joint_names=robot.robot_joint_names,
            retarget_fit_error=dict(robot.fit_error),
            metadata=dict(self.metadata),
        )

    def _predict_contact_scores(
        self,
        *,
        points_t: torch.Tensor,
        condition_feature: torch.Tensor,
        prior_mu: torch.Tensor,
    ) -> np.ndarray | None:
        if self.contact_head is None:
            return None
        output = self.contact_head(
            points=points_t,
            condition_feature=condition_feature,
            prior_mu=prior_mu,
        )
        return output.scores.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _load_contact_head(self, checkpoint: dict[str, Any]) -> ContactMapHead:
        head = _make_contact_head(checkpoint).to(self.device)
        head.load_state_dict(checkpoint["contact_head_state_dict"])
        head.eval()
        return head


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def _load_backbone_weights(
    model: GraspGeneratorModel,
    checkpoint: dict[str, Any],
    *,
    weights: str,
) -> None:
    if weights == "ema" and "ema_state_dict" in checkpoint:
        state = dict(checkpoint["model_state_dict"])
        state.update(dict(checkpoint["ema_state_dict"]["shadow"]))
        model.load_state_dict(state)
        return
    if weights != "model" and weights != "ema":
        raise ValueError("backbone_weights must be 'ema' or 'model'")
    model.load_state_dict(checkpoint["model_state_dict"])


def _resolve_backbone_checkpoint_path(contact_checkpoint: dict[str, Any]) -> Path:
    stored = contact_checkpoint.get("backbone_checkpoint")
    if not stored:
        args = contact_checkpoint.get("args", {})
        if isinstance(args, dict):
            stored = args.get("backbone_checkpoint")
    if not stored:
        raise ValueError("contact checkpoint does not store backbone_checkpoint")
    path = Path(str(stored))
    if not path.is_file():
        raise FileNotFoundError(f"backbone checkpoint from contact checkpoint does not exist: {path}")
    return path


def _resolve_posterior_conditioning(
    backbone_checkpoint: dict[str, Any],
    *,
    contact_checkpoint: dict[str, Any],
    requested: str,
) -> str:
    if requested != "auto":
        if requested not in {"target_film", "full_feature_only"}:
            raise ValueError(
                "posterior_conditioning must be auto, target_film, or full_feature_only"
            )
        return requested
    value = contact_checkpoint.get("posterior_conditioning")
    if value in {"target_film", "full_feature_only"}:
        return str(value)
    for checkpoint in (contact_checkpoint, backbone_checkpoint):
        args = checkpoint.get("args", {})
        if isinstance(args, dict):
            value = args.get("posterior_conditioning")
            if value in {"target_film", "full_feature_only"}:
                return str(value)
    return "target_film"


def _make_contact_head(checkpoint: dict[str, Any]) -> ContactMapHead:
    config = dict(checkpoint.get("contact_head_config", {}))
    allowed = {
        "point_dim",
        "condition_dim",
        "latent_dim",
        "hidden_dim",
        "num_layers",
        "dropout",
    }
    return ContactMapHead(**{key: value for key, value in config.items() if key in allowed})


def _denormalize_prediction(
    prediction: Any,
    *,
    target_normalizer: GraspTargetNormalizer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wrist = prediction.wrist_translation[0].detach().cpu().numpy().astype(np.float32)
    mano_orient = prediction.mano_orient[0].detach().cpu().numpy().astype(np.float32)
    hand_pose = prediction.hand_pose[0].detach().cpu().numpy().astype(np.float32)
    return (
        target_normalizer.denormalize_wrist_translation(wrist),
        target_normalizer.denormalize_mano_orient(mano_orient),
        target_normalizer.denormalize_hand_pose(hand_pose),
    )


def _target_normalizer_from_checkpoints(
    backbone_checkpoint: dict[str, Any],
    contact_checkpoint: dict[str, Any],
) -> GraspTargetNormalizer:
    config = backbone_checkpoint.get("target_normalization")
    if isinstance(config, dict):
        return GraspTargetNormalizer.from_config(config)
    config = contact_checkpoint.get("target_normalization")
    if isinstance(config, dict):
        return GraspTargetNormalizer.from_config(config)
    data_config = backbone_checkpoint.get("normalization")
    if isinstance(data_config, dict):
        return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer(**data_config))
    return GraspTargetNormalizer.from_data_normalizer(GraspDataNormalizer())


def _data_normalizer_from_checkpoint(checkpoint: dict[str, Any]) -> GraspDataNormalizer:
    config = checkpoint.get("normalization")
    if isinstance(config, dict):
        allowed = {
            "point_scale_m",
            "wrist_translation_scale_m",
            "mano_pose_scale_rad",
            "hand_joint_scale_rad",
        }
        return GraspDataNormalizer(
            **{key: value for key, value in config.items() if key in allowed}
        )
    return GraspDataNormalizer()


def _point_translation_normalization_from_checkpoint(checkpoint: dict[str, Any]) -> str:
    args = checkpoint.get("args", {})
    if isinstance(args, dict):
        value = args.get("point_translation_normalization")
        if value in {"none", "object_partial_bbox"}:
            return str(value)
    return "none"


def _resolve_runtime_object_center(
    *,
    object_center: np.ndarray | None,
    contract: str,
) -> np.ndarray:
    if contract == "none":
        return np.zeros(3, dtype=np.float32)
    if contract != "object_partial_bbox":
        raise ValueError(f"unsupported point translation normalization: {contract}")
    if object_center is None:
        raise ValueError(
            "runtime object_center is required for object_partial_bbox checkpoints"
        )
    return np.asarray(object_center, dtype=np.float32).reshape(3)


def _translate_runtime_points(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32).reshape(3)
    return (points - center[None, :]).astype(np.float32)


def _mano_translation_for_wrist(
    *,
    mano_model: ManoModel,
    wrist_translation: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
) -> np.ndarray:
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=np.zeros(10, dtype=np.float32),
        transl=np.zeros(3, dtype=np.float32),
    )
    wrist_at_zero = np.asarray(zero_output["joints"][0, 0], dtype=np.float32).reshape(3)
    return (
        np.asarray(wrist_translation, dtype=np.float32).reshape(3) - wrist_at_zero
    ).astype(np.float32)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
