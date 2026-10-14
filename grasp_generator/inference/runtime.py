from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from grasp_generator.inference.prediction import (
    denormalize_prediction as _denormalize_prediction,
    mano_translation_for_wrist as _mano_translation_for_wrist,
)

from grasp_generator.inference.points import (
    segment_points_above_world_z as _segment_points_above_world_z,
    interpolate_object_points as _interpolate_object_points,
    prepare_backbone_points as _prepare_backbone_points,
    validate_points as _validate_points,
    bbox_center as _bbox_center,
)

from grasp_generator.inference.checkpoint import (
    load_checkpoint as _load_checkpoint,
    load_model_weights as _load_model_weights,
    resolve_posterior_conditioning as _resolve_posterior_conditioning,
    make_segmentation_model as _make_segmentation_model,
    target_normalizer_from_checkpoint as _target_normalizer_from_checkpoint,
    data_normalizer_from_checkpoint as _data_normalizer_from_checkpoint,
    partial_points_source as _partial_points_source,
    point_translation_normalization as _point_translation_normalization,
    require_world_contract as _require_world_contract,
    resolve_device as _resolve_device,
)

from grasp_generator.retargeting.hand_registry import HandAdapter
from grasp_generator.models import (
    DDPMSchedule,
    GraspGeneratorModel,
    grasp_generator_ablation_group,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.retargeting import ManoToRobotRetargetConfig, ManoToRobotRetargeter
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    flat_hand_mean_from_contract,
)


@dataclass(frozen=True)
class GeneratorRuntimeConfig:
    generator_checkpoint: Path
    segmentation_checkpoint: Path | None
    generator_weights: str = "ema"
    posterior_conditioning: str = "auto"
    segmentation_threshold: float = 0.5
    segmentation_point_count: int = 2048
    world_z_segmentation_min_m: float = 0.002
    mano_root: Path = Path("data/HandsAndObejects/mano")
    mano_side: str = "right"
    hand_assets_root: Path = Path("data/HandsAndObejects/hands")
    diffusion_steps: int = 100
    retarget_landmark_fit_steps: int = 50
    device: str = "auto"
    seed: int = 0


@dataclass(frozen=True)
class GeneratorRuntimeOutput:
    scene_points: np.ndarray
    object_points: np.ndarray
    segmentation_scores: np.ndarray
    object_center: np.ndarray
    condition_feature: np.ndarray
    partial_sa2_points_world: np.ndarray
    prior_mu: np.ndarray
    prior_logvar: np.ndarray
    normalized_mano_grasp: np.ndarray
    wrist_translation: np.ndarray
    mano_orient: np.ndarray
    mano_hand_pose: np.ndarray
    mano_translation: np.ndarray
    mano_vertices: np.ndarray
    mano_faces: np.ndarray
    robot_trans: np.ndarray
    robot_global_orient: np.ndarray
    robot_joints: np.ndarray
    robot_joint_names: list[str]
    retarget_fit_error: dict[str, float]
    metadata: dict[str, Any]

    @property
    def object_bbox_center_world(self) -> np.ndarray:
        return self.object_center


class GeneratorRuntime:
    """Online prior inference following the packed-dataset validation contracts."""

    def __init__(self, *, config: GeneratorRuntimeConfig, hand_adapter: HandAdapter) -> None:
        self.config = config
        self.hand_adapter = hand_adapter
        self.device = _resolve_device(config.device)
        torch.manual_seed(int(config.seed))

        generator_checkpoint = _load_checkpoint(config.generator_checkpoint, self.device)
        _require_world_contract(generator_checkpoint, "generator")

        self.generator_normalizer = _data_normalizer_from_checkpoint(generator_checkpoint)
        self.target_normalizer = _target_normalizer_from_checkpoint(generator_checkpoint)
        self.mano_flat_hand_mean = flat_hand_mean_from_contract(generator_checkpoint)
        self.generator_source = _partial_points_source(generator_checkpoint)
        self.generator_translation = _point_translation_normalization(generator_checkpoint)
        generator_conditioning = _resolve_posterior_conditioning(
            generator_checkpoint,
            requested=config.posterior_conditioning,
        )
        generator_ablation_group = grasp_generator_ablation_group(generator_checkpoint)
        generator_posterior_points = posterior_points_source_from_checkpoint(
            generator_checkpoint
        )
        self.generator = GraspGeneratorModel(
            posterior_conditioning=generator_conditioning,
            posterior_points_source=generator_posterior_points,
        ).to(self.device)
        _load_model_weights(
            self.generator,
            generator_checkpoint,
            weights=config.generator_weights,
        )
        self.generator.eval()

        self.segmentation = None
        self.segmentation_normalizer = None
        if config.segmentation_checkpoint is not None:
            segmentation_checkpoint = _load_checkpoint(
                config.segmentation_checkpoint, self.device
            )
            _require_world_contract(segmentation_checkpoint, "segmentation")
            self.segmentation_normalizer = _data_normalizer_from_checkpoint(
                segmentation_checkpoint
            )
            self.segmentation = _make_segmentation_model(segmentation_checkpoint).to(
                self.device
            )
            self.segmentation.load_state_dict(
                segmentation_checkpoint["model_state_dict"]
            )
            self.segmentation.eval()
            self.segmentation.requires_grad_(False)

        self.diffusion_schedule = DDPMSchedule.create(
            num_steps=int(config.diffusion_steps), device=self.device
        )
        self.mano_model = ManoModel(
            ManoModelConfig(
                mano_root=Path(config.mano_root),
                mano_side=str(config.mano_side),
                flat_hand_mean=self.mano_flat_hand_mean,
            )
        )
        robot_spec = hand_adapter.create_spec(config.hand_assets_root)
        self.retargeter = ManoToRobotRetargeter(
            robot_spec=robot_spec,
            config=ManoToRobotRetargetConfig(
                mano_root=Path(config.mano_root),
                mano_side=str(config.mano_side),
                device=str(config.device),
                landmark_fit_steps=int(config.retarget_landmark_fit_steps),
                flat_hand_mean=self.mano_flat_hand_mean,
            ),
        )
        self.metadata = {
            "generator_checkpoint": Path(config.generator_checkpoint).as_posix(),
            "generator_weights": config.generator_weights,
            "generator_partial_points_source": self.generator_source,
            "generator_point_translation_normalization": self.generator_translation,
            "segmentation_checkpoint": (
                None
                if config.segmentation_checkpoint is None
                else Path(config.segmentation_checkpoint).as_posix()
            ),
            "segmentation_method": (
                "world_z_positive"
                if config.segmentation_checkpoint is None
                else "point_segmentation_model"
            ),
            "segmentation_threshold": float(config.segmentation_threshold),
            "segmentation_point_count": int(config.segmentation_point_count),
            "world_z_segmentation_min_m": float(
                config.world_z_segmentation_min_m
            ),
            "generator_normalization": self.generator_normalizer.config(),
            "segmentation_normalization": (
                None
                if self.segmentation_normalizer is None
                else self.segmentation_normalizer.config()
            ),
            "target_normalization": self.target_normalizer.config(),
            "mano_flat_hand_mean": self.mano_flat_hand_mean,
            "generator_posterior_conditioning": generator_conditioning,
            "generator_ablation_group": generator_ablation_group,
            "generator_posterior_points_source": generator_posterior_points,
            "diffusion_steps": int(config.diffusion_steps),
            "sample_latent": False,
            "seed": int(config.seed),
            "hand_type": hand_adapter.hand_type,
            "device": str(self.device),
            "frame": "robodex_world_z_up",
        }

    @property
    def robot_model(self):
        """Differentiable robot geometry used by retargeting and refinement."""
        return self.retargeter.robot_model

    @torch.no_grad()
    def run(
        self,
        scene_points_world: np.ndarray,
        *,
        segmentation_callback: Callable[[np.ndarray, np.ndarray, np.ndarray], None]
        | None = None,
    ) -> GeneratorRuntimeOutput:
        """Run online grasp generation.

        ``segmentation_callback`` is invoked after object segmentation/resizing
        and before the generator network is evaluated.  It is intentionally a
        callback so callers can persist the
        exact object points consumed by the network even when inference or a
        later refinement stage fails.
        """
        scene_raw = _validate_points(scene_points_world, "scene_points_world")
        if self.segmentation is None:
            object_raw, segmentation_scores = _segment_points_above_world_z(
                scene_raw,
                point_count=int(self.config.segmentation_point_count),
                min_world_z_m=float(self.config.world_z_segmentation_min_m),
                device=self.device,
            )
            segmentation_selected_count = int(
                np.count_nonzero(
                    scene_raw[:, 2] > float(self.config.world_z_segmentation_min_m)
                )
            )
        else:
            assert self.segmentation_normalizer is not None
            scene_segmentation = self.segmentation_normalizer.normalize_points(scene_raw)
            scene_segmentation_t = torch.as_tensor(
                scene_segmentation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            segmentation_output = self.segmentation(scene_segmentation_t)
            object_segmentation_t = _interpolate_object_points(
                scene_segmentation_t,
                segmentation_output.scores,
                point_count=int(self.config.segmentation_point_count),
                threshold=float(self.config.segmentation_threshold),
            )
            object_raw = self.segmentation_normalizer.denormalize_points(
                object_segmentation_t[0].detach().cpu().numpy()
            ).astype(np.float32)
            segmentation_scores = (
                segmentation_output.scores[0].detach().cpu().numpy().astype(np.float32)
            )
            segmentation_selected_count = int(
                np.count_nonzero(
                    segmentation_scores >= float(self.config.segmentation_threshold)
                )
            )
        if segmentation_callback is not None:
            segmentation_callback(scene_raw, object_raw, segmentation_scores)
        object_center = _bbox_center(object_raw)

        generator_points = _prepare_backbone_points(
            scene_points=scene_raw,
            object_points=object_raw,
            normalizer=self.generator_normalizer,
            source=self.generator_source,
            translation=self.generator_translation,
            object_center=object_center,
        )
        generator_points_t = torch.as_tensor(
            generator_points, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        prediction = self.generator.sample(
            generator_points_t,
            diffusion_schedule=self.diffusion_schedule,
            sample_latent=False,
        )
        wrist, mano_orient, mano_hand_pose = _denormalize_prediction(
            prediction, target_normalizer=self.target_normalizer
        )
        partial_sa2_points_world = self.generator_normalizer.denormalize_points(
            prediction.partial_sa2_points[0].detach().cpu().numpy()
        ).astype(np.float32)
        if self.generator_translation == "object_partial_bbox":
            wrist = wrist + object_center
            partial_sa2_points_world = partial_sa2_points_world + object_center[None, :]

        init_orient = None
        if self.hand_adapter.orient_seed_from_mano_frame is not None:
            init_orient = self.hand_adapter.orient_seed_from_mano_frame(mano_orient)
        mano_transl = _mano_translation_for_wrist(
            mano_model=self.mano_model,
            wrist_translation=wrist,
            global_orient=mano_orient,
            hand_pose=mano_hand_pose,
        )
        mano_output = self.mano_model.forward(
            global_orient=mano_orient,
            hand_pose=mano_hand_pose,
            betas=np.zeros(10, dtype=np.float32),
            transl=mano_transl,
        )
        with torch.enable_grad():
            robot = self.retargeter.retarget_sample(
                mano_global_orient=mano_orient,
                mano_hand_pose=mano_hand_pose,
                mano_transl=mano_transl,
                init_robot_global_orient=init_orient,
            )
        return GeneratorRuntimeOutput(
            scene_points=scene_raw,
            object_points=object_raw,
            segmentation_scores=segmentation_scores,
            object_center=object_center,
            condition_feature=prediction.condition_feature[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            partial_sa2_points_world=partial_sa2_points_world,
            prior_mu=prediction.prior_mu[0].detach().cpu().numpy().astype(np.float32),
            prior_logvar=prediction.prior_logvar[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            normalized_mano_grasp=prediction.grasp_target[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            wrist_translation=wrist.astype(np.float32),
            mano_orient=mano_orient,
            mano_hand_pose=mano_hand_pose,
            mano_translation=mano_transl,
            mano_vertices=mano_output["vertices"][0],
            mano_faces=self.mano_model.faces,
            robot_trans=robot.robot_trans,
            robot_global_orient=robot.robot_global_orient,
            robot_joints=robot.robot_joints,
            robot_joint_names=robot.robot_joint_names,
            retarget_fit_error=dict(robot.fit_error),
            metadata={
                **self.metadata,
                "segmentation_input_point_count": int(scene_raw.shape[0]),
                "segmentation_selected_point_count": segmentation_selected_count,
                "segmentation_output_unique_point_count": int(
                    np.unique(object_raw, axis=0).shape[0]
                ),
            },
        )
