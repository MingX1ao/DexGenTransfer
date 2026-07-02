from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.mano_data_generation.force_closure import (
    ForceClosureRefineConfig,
    ManoForceClosureRefiner,
)
from grasp_generator.mano_data_generation.mano_landmark_fit import (
    ManoLandmarkFitConfig,
    ManoLandmarkFitter,
)
from grasp_generator.retargeting.mano_landmarks import (
    MANO_LANDMARK_NAMES,
    select_mano_landmarks,
)
from grasp_generator.retargeting.mano_model import ManoFitResult, ManoModel, ManoModelConfig


@dataclass(frozen=True)
class ShadowToManoRetargetConfig:
    mano_root: Path = Path("data/HandsAndObejects/mano")
    mano_side: str = "right"
    dexgraspnet_root: Path = Path("data/githubRepo/DexGraspNet")
    device: str = "auto"
    landmark_fit_steps: int = 200
    force_closure_steps: int = 0
    skip_force_closure: bool = False


@dataclass(frozen=True)
class ShadowToManoRetargetResult:
    mano_root_translation: np.ndarray
    mano_root_rotation_6d: np.ndarray
    mano_init_joint_vector: np.ndarray
    mano_global_orient: np.ndarray
    mano_hand_pose: np.ndarray
    mano_pose: np.ndarray
    mano_betas: np.ndarray
    mano_mapping: dict[str, Any]
    force_closure_error: dict[str, float]
    fit_error: dict[str, float]


class ShadowHandToManoRetargeter:
    """Minimal Shadow Hand to MANO initial retargeter.

    This first-stage retargeter is intentionally hand-tuned rather than
    universal. It extracts a MANO pose from the mapped Shadow Hand finger
    chains and semantic FK landmarks. Static force-closure is evaluated after
    fitting, but it does not optimize the pose by default.
    """

    def __init__(self, config: ShadowToManoRetargetConfig | None = None) -> None:
        self.config = ShadowToManoRetargetConfig() if config is None else config
        self._validate_config()
        self._joint_mapping = _shadow_to_mano_joint_mapping()
        self._hand_builder = ShadowHandMeshBuilder(self.config.dexgraspnet_root)
        self._mano_model = ManoModel(
            ManoModelConfig(
                mano_root=self.config.mano_root,
                mano_side=self.config.mano_side,
            )
        )
        self._force_closure_refiner = (
            None
            if self.config.skip_force_closure
            else ManoForceClosureRefiner(
                ForceClosureRefineConfig(
                    mano_root=self.config.mano_root,
                    mano_side=self.config.mano_side,
                    device=self.config.device,
                    steps=int(self.config.force_closure_steps),
                )
            )
        )
        self._landmark_fitter = ManoLandmarkFitter(
                ManoLandmarkFitConfig(
                    mano_root=self.config.mano_root,
                    mano_side=self.config.mano_side,
                    device=self.config.device,
                    steps=int(self.config.landmark_fit_steps),
                )
            )

    def retarget_sample(self, sample: dict[str, Any]) -> ShadowToManoRetargetResult:
        return self.retarget_samples([sample])[0]

    def retarget_samples(self, samples: list[dict[str, Any]]) -> list[ShadowToManoRetargetResult]:
        if not samples:
            return []
        hand_poses = np.stack(
            [_validate_hand_pose(sample["hand_pose"]) for sample in samples],
            axis=0,
        )
        joint_positions = np.stack(
            [_validate_joint_positions(sample["hand_joint_positions"]) for sample in samples],
            axis=0,
        )
        wrist_translations = np.stack(
            [
                np.asarray(sample["wrist_translation"], dtype=np.float32).reshape(3)
                for sample in samples
            ],
            axis=0,
        )
        wrist_rotation_matrices = np.stack(
            [
                np.asarray(sample["wrist_rotation_matrix"], dtype=np.float32).reshape(3, 3)
                for sample in samples
            ],
            axis=0,
        )
        mano_root_rotation_6d = np.stack(
            [_rotation_matrix_to_6d(rotation) for rotation in wrist_rotation_matrices],
            axis=0,
        )
        mano_init_joint_vectors = np.stack(
            [
                _build_initial_mano_joint_vector(joints, self._joint_mapping)
                for joints in joint_positions
            ],
            axis=0,
        )
        shadow_landmarks = self._hand_builder.landmarks_from_hand_poses(hand_poses)
        init_global_orient = []
        init_hand_pose = []
        for index in range(len(samples)):
            orient, pose = self._select_initial_mano_pose(
                mano_init_joint_vector=mano_init_joint_vectors[index],
                target_landmarks=_landmark_dict_from_array(shadow_landmarks[index]),
                wrist_rotation_matrix=wrist_rotation_matrices[index],
                init_transl=wrist_translations[index],
            )
            init_global_orient.append(orient)
            init_hand_pose.append(pose)
        mano_landmark_fit = self._landmark_fitter.fit_batch(
            target_landmarks=shadow_landmarks,
            init_global_orient=np.stack(init_global_orient, axis=0),
            init_hand_pose=np.stack(init_hand_pose, axis=0),
            init_transl=wrist_translations,
        )
        mano_mapping = {
            "mano_side": self.config.mano_side,
            "shadow_to_mano_joint_mapping": self._joint_mapping,
        }
        results = []
        for index, sample in enumerate(samples):
            mano_global_orient = mano_landmark_fit.global_orient[index].astype(np.float32)
            mano_hand_pose = mano_landmark_fit.hand_pose[index].astype(np.float32)
            mano_pose = np.concatenate([mano_global_orient, mano_hand_pose], axis=0).astype(
                np.float32
            )
            mano_betas = mano_landmark_fit.betas[index].astype(np.float32)
            mano_root_translation = mano_landmark_fit.transl[index].astype(np.float32)
            mano_fit = ManoFitResult(
                global_orient=mano_global_orient,
                hand_pose=mano_hand_pose,
                betas=mano_betas,
                transl=mano_root_translation,
                vertices=np.zeros((0, 3), dtype=np.float32),
                joints=np.zeros((0, 3), dtype=np.float32),
                loss=float(mano_landmark_fit.loss[index]),
                residual_rms=float(mano_landmark_fit.metadata[index]["landmark_rmse_m"]),
                metadata={
                    "fit_stage": "semantic_landmark_only",
                    **mano_landmark_fit.metadata[index],
                },
            )
            force_closure = (
                None
                if self._force_closure_refiner is None
                else self._force_closure_refiner.refine(
                    object_points=np.asarray(
                        sample["partial_points_object"],
                        dtype=np.float32,
                    ),
                    init_result=mano_fit,
                )
            )
            fit_error = {
                "mapped_joint_count": float(len(self._joint_mapping["mano_joint_names"])),
                "ignored_shadow_dof_count": float(
                    len(self._joint_mapping["ignored_shadow_joint_names"])
                ),
                "angle_seed_delta": float(
                    np.linalg.norm(
                        mano_hand_pose[: mano_init_joint_vectors[index].shape[0]]
                        - mano_init_joint_vectors[index]
                    )
                ),
                "fit_loss": float(mano_fit.loss),
                "residual_rms": float(mano_fit.residual_rms),
                "landmark_fit_loss": float(mano_landmark_fit.loss[index]),
                "landmark_rmse_m": float(mano_landmark_fit.metadata[index]["landmark_rmse_m"]),
            }
            force_closure_error = (
                {"skipped": 1.0, "force_closure_steps": 0.0}
                if force_closure is None
                else _force_closure_error_from_result(force_closure)
            )
            results.append(
                ShadowToManoRetargetResult(
                    mano_root_translation=mano_root_translation,
                    mano_root_rotation_6d=mano_root_rotation_6d[index],
                    mano_init_joint_vector=mano_init_joint_vectors[index],
                    mano_global_orient=mano_global_orient,
                    mano_hand_pose=mano_hand_pose,
                    mano_pose=mano_pose,
                    mano_betas=mano_betas,
                    mano_mapping=mano_mapping,
                    force_closure_error=force_closure_error,
                    fit_error=fit_error,
                )
            )
        return results

    def _mano_result_from_landmark_fit(self, fit: Any) -> ManoFitResult:
        output = self._mano_model.forward(
            global_orient=fit.global_orient,
            hand_pose=fit.hand_pose,
            betas=fit.betas,
            transl=fit.transl,
        )
        return ManoFitResult(
            global_orient=fit.global_orient.astype(np.float32),
            hand_pose=fit.hand_pose.astype(np.float32),
            betas=fit.betas.astype(np.float32),
            transl=fit.transl.astype(np.float32),
            vertices=output["vertices"][0].astype(np.float32),
            joints=output["joints"][0].astype(np.float32),
            loss=float(fit.loss),
            residual_rms=float(fit.metadata["landmark_rmse_m"]),
            metadata={
                "fit_stage": "semantic_landmark_only",
                **fit.metadata,
            },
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
        if self.config.force_closure_steps < 0:
            raise ValueError("force_closure_steps must be non-negative")
        if self.config.landmark_fit_steps <= 0:
            raise ValueError("landmark_fit_steps must be positive")

    def _select_initial_mano_pose(
        self,
        *,
        mano_init_joint_vector: np.ndarray,
        target_landmarks: dict[str, np.ndarray],
        wrist_rotation_matrix: np.ndarray,
        init_transl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        target_landmark_array = np.stack(
            [np.asarray(target_landmarks[name], dtype=np.float32).reshape(3) for name in MANO_LANDMARK_NAMES],
            axis=0,
        )
        best_pose = np.zeros(45, dtype=np.float32)
        best_orient = self._mano_model.fit_initial_orient(wrist_rotation_matrix)
        best_error = float("inf")
        pose_candidates = [np.zeros(45, dtype=np.float32)]
        for axis in range(3):
            for sign in (1.0, -1.0):
                pose_candidates.append(
                    _mano_joint_vector_to_axis_angle(
                        mano_init_joint_vector,
                        axis=axis,
                        sign=sign,
                    )
                )
        orient_candidates = _mano_global_orient_candidates(wrist_rotation_matrix)
        for orient in orient_candidates:
            for pose in pose_candidates:
                output = self._mano_model.forward(
                    global_orient=orient,
                    hand_pose=pose,
                    betas=np.zeros(10, dtype=np.float32),
                    transl=init_transl,
                )
                mano_landmarks = select_mano_landmarks(
                    output["joints"][0],
                    output["vertices"][0],
                ).astype(np.float32)
                error = float(
                    np.sqrt(
                        np.mean(
                            np.square(mano_landmarks - target_landmark_array),
                            dtype=np.float64,
                        )
                    )
                )
                if error < best_error:
                    best_error = error
                    best_orient = orient
                    best_pose = pose
        return best_orient.astype(np.float32), best_pose.astype(np.float32)


def _shadow_to_mano_joint_mapping() -> dict[str, Any]:
    return {
        "shadow_joint_names": (
            "FFJ3",
            "FFJ2",
            "FFJ1",
            "MFJ3",
            "MFJ2",
            "MFJ1",
            "RFJ3",
            "RFJ2",
            "RFJ1",
            "LFJ3",
            "LFJ2",
            "LFJ1",
            "THJ4",
            "THJ3",
            "THJ2",
            "THJ1",
        ),
        "mano_joint_names": (
            "index_joint_0",
            "index_joint_1",
            "index_joint_2",
            "middle_joint_0",
            "middle_joint_1",
            "middle_joint_2",
            "ring_joint_0",
            "ring_joint_1",
            "ring_joint_2",
            "pinky_joint_0",
            "pinky_joint_1",
            "pinky_joint_2",
            "thumb_joint_0",
            "thumb_joint_1",
            "thumb_joint_2",
            "thumb_joint_3",
        ),
        "ignored_shadow_joint_names": (
            "FFJ4",
            "MFJ4",
            "RFJ4",
            "LFJ5",
            "LFJ4",
            "THJ5",
        ),
    }


def _validate_hand_pose(value: Any) -> np.ndarray:
    hand_pose = np.asarray(value, dtype=np.float32).reshape(-1)
    if hand_pose.shape != (31,):
        raise ValueError(f"expected hand_pose shape (31,), got {hand_pose.shape}")
    return hand_pose


def _validate_joint_positions(value: Any) -> np.ndarray:
    joint_positions = np.asarray(value, dtype=np.float32).reshape(-1)
    if joint_positions.shape != (22,):
        raise ValueError(
            f"expected hand_joint_positions shape (22,), got {joint_positions.shape}"
        )
    return joint_positions


def _landmark_dict_from_array(landmarks: np.ndarray) -> dict[str, np.ndarray]:
    landmarks = np.asarray(landmarks, dtype=np.float32).reshape(len(MANO_LANDMARK_NAMES), 3)
    return {
        name: landmarks[index]
        for index, name in enumerate(MANO_LANDMARK_NAMES)
    }


def _force_closure_error_from_result(force_closure: ManoFitResult) -> dict[str, float]:
    output = {
        "skipped": 0.0,
        "force_closure_loss": float(force_closure.loss),
        "force_closure_residual_rms": float(force_closure.residual_rms),
        "force_closure_steps": float(force_closure.metadata.get("steps", 0)),
        "eval_only": float(
            force_closure.metadata.get("refinement_stage")
            == "static_force_closure_eval_only"
        ),
    }
    final_static_metrics = force_closure.metadata.get("final_static_metrics")
    if isinstance(final_static_metrics, dict):
        output.update(
            {
                "qfc_margin": float(final_static_metrics["qfc_margin"]),
                "qfc_loss": float(final_static_metrics["qfc_loss"]),
                "wrench_balance": float(final_static_metrics["wrench_balance"]),
                "contact_count": float(final_static_metrics["contact_count"]),
                "contact_region_count": float(final_static_metrics["contact_region_count"]),
                "mean_contact_distance_m": float(
                    final_static_metrics["mean_contact_distance_m"]
                ),
                "max_contact_distance_m": float(
                    final_static_metrics["max_contact_distance_m"]
                ),
                "contact_feasible": float(final_static_metrics["contact_feasible"]),
                "force_closure": float(final_static_metrics["force_closure"]),
                "admitted_static": float(final_static_metrics["admitted_static"]),
            }
        )
    return output


def _mano_global_orient_candidates(wrist_rotation_matrix: np.ndarray) -> list[np.ndarray]:
    wrist_rotation_matrix = np.asarray(wrist_rotation_matrix, dtype=np.float32).reshape(3, 3)
    fixed_rotations = [
        np.eye(3, dtype=np.float32),
        Rotation.from_euler("z", 90.0, degrees=True).as_matrix().astype(np.float32),
        Rotation.from_euler("z", -90.0, degrees=True).as_matrix().astype(np.float32),
        Rotation.from_euler("x", 90.0, degrees=True).as_matrix().astype(np.float32),
        Rotation.from_euler("x", -90.0, degrees=True).as_matrix().astype(np.float32),
        Rotation.from_euler("y", 90.0, degrees=True).as_matrix().astype(np.float32),
        Rotation.from_euler("y", -90.0, degrees=True).as_matrix().astype(np.float32),
    ]
    return [
        Rotation.from_matrix(wrist_rotation_matrix @ fixed).as_rotvec().astype(np.float32)
        for fixed in fixed_rotations
    ]


def _build_initial_mano_joint_vector(
    shadow_joint_positions: np.ndarray,
    mapping: dict[str, Any],
) -> np.ndarray:
    shadow_joint_positions = np.asarray(shadow_joint_positions, dtype=np.float32).reshape(-1)
    mano_joint_vector = np.zeros(16, dtype=np.float32)
    joint_value_map = {name: float(value) for name, value in zip(
        (
            "FFJ3",
            "FFJ2",
            "FFJ1",
            "MFJ3",
            "MFJ2",
            "MFJ1",
            "RFJ3",
            "RFJ2",
            "RFJ1",
            "LFJ3",
            "LFJ2",
            "LFJ1",
            "THJ4",
            "THJ3",
            "THJ2",
            "THJ1",
        ),
        shadow_joint_positions[
            [
                1, 2, 3,
                5, 6, 7,
                9, 10, 11,
                13, 14, 15,
                18, 19, 20, 21,
            ]
        ],
    )}
    for index, mano_name in enumerate(mapping["mano_joint_names"]):
        value = _mano_joint_value_from_shadow_name(mano_name, joint_value_map)
        mano_joint_vector[index] = value
    return mano_joint_vector


def build_initial_mano_axis_angle_pose(shadow_joint_positions: np.ndarray) -> np.ndarray:
    joint_vector = _build_initial_mano_joint_vector(
        shadow_joint_positions,
        _shadow_to_mano_joint_mapping(),
    )
    return _mano_joint_vector_to_axis_angle(joint_vector)


def _mano_joint_vector_to_axis_angle(
    joint_vector: np.ndarray,
    *,
    axis: int = 2,
    sign: float = 1.0,
) -> np.ndarray:
    joint_vector = np.asarray(joint_vector, dtype=np.float32).reshape(16)
    pose = np.zeros(45, dtype=np.float32)
    # Local MANO hand_pose order in this smplx asset:
    # index, middle, pinky, ring, thumb. Shadow flexion values are mapped onto
    # one local axis as a first-order seed. The thumb has four mapped Shadow
    # values, so the last two are merged into the distal MANO thumb joint.
    pose[axis:9:3] = sign * joint_vector[0:3]
    pose[9 + axis:18:3] = sign * joint_vector[3:6]
    pose[18 + axis:27:3] = sign * joint_vector[9:12]
    pose[27 + axis:36:3] = sign * joint_vector[6:9]
    pose[36 + axis] = sign * joint_vector[12]
    pose[39 + axis] = sign * joint_vector[13]
    pose[42 + axis] = sign * 0.5 * (joint_vector[14] + joint_vector[15])
    return pose


def _mano_joint_value_from_shadow_name(mano_name: str, joint_value_map: dict[str, float]) -> float:
    if mano_name.startswith("index_"):
        return joint_value_map["FFJ3"] if mano_name.endswith("_0") else joint_value_map["FFJ2"] if mano_name.endswith("_1") else joint_value_map["FFJ1"]
    if mano_name.startswith("middle_"):
        return joint_value_map["MFJ3"] if mano_name.endswith("_0") else joint_value_map["MFJ2"] if mano_name.endswith("_1") else joint_value_map["MFJ1"]
    if mano_name.startswith("ring_"):
        return joint_value_map["RFJ3"] if mano_name.endswith("_0") else joint_value_map["RFJ2"] if mano_name.endswith("_1") else joint_value_map["RFJ1"]
    if mano_name.startswith("pinky_"):
        return joint_value_map["LFJ3"] if mano_name.endswith("_0") else joint_value_map["LFJ2"] if mano_name.endswith("_1") else joint_value_map["LFJ1"]
    if mano_name.startswith("thumb_"):
        if mano_name.endswith("_0"):
            return joint_value_map["THJ4"]
        if mano_name.endswith("_1"):
            return joint_value_map["THJ3"]
        if mano_name.endswith("_2"):
            return joint_value_map["THJ2"]
        return joint_value_map["THJ1"]
    raise ValueError(f"unsupported MANO joint name: {mano_name}")


def _rotation_matrix_to_6d(rotation_matrix: np.ndarray) -> np.ndarray:
    rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32).reshape(3, 3)
    return rotation_matrix[:, :2].T.reshape(-1).astype(np.float32)
