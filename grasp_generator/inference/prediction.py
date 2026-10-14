"""MANO geometry and prediction denormalization for point-cloud inference."""
from __future__ import annotations

from typing import Any

import numpy as np

from grasp_generator.datasets.packed_mano_dataset import GraspTargetNormalizer
from grasp_generator.retargeting.mano_model import ManoModel


def denormalize_prediction(
    prediction: Any, *, target_normalizer: GraspTargetNormalizer
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wrist = prediction.wrist_translation[0].detach().cpu().numpy().astype(np.float32)
    orient = prediction.mano_orient[0].detach().cpu().numpy().astype(np.float32)
    hand_pose = prediction.hand_pose[0].detach().cpu().numpy().astype(np.float32)
    return (
        target_normalizer.denormalize_wrist_translation(wrist),
        target_normalizer.denormalize_mano_orient(orient),
        target_normalizer.denormalize_hand_pose(hand_pose),
    )

def mano_translation_for_wrist(
    *,
    mano_model: ManoModel,
    wrist_translation: np.ndarray,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray | None = None,
) -> np.ndarray:
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=np.zeros(10, dtype=np.float32) if betas is None else betas,
        transl=np.zeros(3, dtype=np.float32),
    )
    wrist_at_zero = np.asarray(zero_output["joints"][0, 0], dtype=np.float32).reshape(3)
    return (np.asarray(wrist_translation, dtype=np.float32).reshape(3) - wrist_at_zero).astype(
        np.float32
    )
