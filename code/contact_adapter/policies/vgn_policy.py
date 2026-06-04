from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from contact_adapter.interfaces.policy import (
    FloatArray,
    GraspCandidate,
    PolicyObservation,
    PolicyPrediction,
)


VGN_STATE_METADATA_KEY = "vgn_state"
VGN_NATIVE_FRAME_CONVENTION = "vgn_tcp_z_approach_y_closing"
CONTACT_ADAPTER_FRAME_CONVENTION = "x_forward_y_left_z_up"

_VGN_TCP_T_CONTACT_ADAPTER = np.eye(4, dtype=np.float64)
_VGN_TCP_T_CONTACT_ADAPTER[:3, :3] = np.asarray(
    [
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


class VGNPolicy:
    """PolicyInterface adapter for VGN.

    VGN plans from its native `State(tsdf, pc)`, so callers must attach that
    object to `PolicyObservation.metadata[VGN_STATE_METADATA_KEY]`.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        policy_id: str | None = None,
        rviz: bool = False,
        pregrasp_approach_m: float = 0.05,
        finger_depth_m: float = 0.05,
    ) -> None:
        self.model_path = Path(model_path)
        self.rviz = rviz
        self.pregrasp_approach_m = float(pregrasp_approach_m)
        self.finger_depth_m = float(finger_depth_m)
        self._policy_id = policy_id or f"vgn:{self.model_path.as_posix()}"
        self._planner: Any | None = None

    @property
    def policy_id(self) -> str:
        return self._policy_id

    def reset(self, *, seed: int | None = None) -> None:
        if seed is None:
            return
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    def predict(
        self,
        observation: PolicyObservation,
        *,
        num_candidates: int = 16,
    ) -> PolicyPrediction:
        state = observation.metadata.get(VGN_STATE_METADATA_KEY)
        if state is None:
            raise ValueError(
                f"VGNPolicy requires observation.metadata[{VGN_STATE_METADATA_KEY!r}]"
            )

        grasps, scores, inference_time_s = self._get_planner()(state)
        scores_array = np.asarray(scores, dtype=np.float64)
        order = np.argsort(-scores_array)[:num_candidates]

        candidates = tuple(
            candidate_from_vgn_grasp(
                grasps[int(native_index)],
                score=float(scores_array[int(native_index)]),
                rank=rank,
                object_id=observation.object_id,
                pregrasp_approach_m=self.pregrasp_approach_m,
                finger_depth_m=self.finger_depth_m,
                metadata={"native_index": int(native_index)},
            )
            for rank, native_index in enumerate(order)
        )
        return PolicyPrediction(
            policy_id=self.policy_id,
            candidates=candidates,
            selected_index=0 if candidates else None,
            inference_time_s=float(inference_time_s),
            diagnostics={
                "model_path": self.model_path.as_posix(),
                "num_raw_candidates": int(len(grasps)),
                "native_frame_convention": VGN_NATIVE_FRAME_CONVENTION,
                "normalized_frame_convention": CONTACT_ADAPTER_FRAME_CONVENTION,
            },
        )

    def _get_planner(self) -> Any:
        if self._planner is None:
            from vgn.detection import VGN

            self._planner = VGN(self.model_path, rviz=self.rviz)
        return self._planner


def candidate_from_vgn_grasp(
    grasp: Any,
    *,
    score: float,
    rank: int | None = None,
    object_id: str | None = None,
    pregrasp_approach_m: float = 0.05,
    finger_depth_m: float = 0.05,
    metadata: Mapping[str, Any] | None = None,
) -> GraspCandidate:
    return candidate_from_vgn_pose(
        world_T_vgn_tcp=vgn_transform_to_matrix(grasp.pose),
        width_m=float(grasp.width),
        score=score,
        rank=rank,
        object_id=object_id,
        pregrasp_approach_m=pregrasp_approach_m,
        finger_depth_m=finger_depth_m,
        metadata=metadata,
    )


def candidate_from_vgn_pose(
    *,
    world_T_vgn_tcp: FloatArray,
    width_m: float,
    score: float,
    rank: int | None = None,
    object_id: str | None = None,
    pregrasp_approach_m: float = 0.05,
    finger_depth_m: float = 0.05,
    metadata: Mapping[str, Any] | None = None,
) -> GraspCandidate:
    native_pose = np.asarray(world_T_vgn_tcp, dtype=np.float64)
    world_T_gripper = native_pose @ _VGN_TCP_T_CONTACT_ADAPTER
    return GraspCandidate(
        world_T_gripper=world_T_gripper,
        width_m=float(width_m),
        score=float(score),
        rank=rank,
        gripper_frame_convention=CONTACT_ADAPTER_FRAME_CONVENTION,
        pregrasp_approach_m=float(pregrasp_approach_m),
        grasp_depth_m=float(finger_depth_m),
        gripper_height_m=float(finger_depth_m),
        source_frame_id="vgn_task",
        source_T_gripper=native_pose,
        object_id=object_id,
        metadata={
            "native_frame_convention": VGN_NATIVE_FRAME_CONVENTION,
            **dict(metadata or {}),
        },
    )


def contact_adapter_pose_to_vgn_matrix(world_T_gripper: FloatArray) -> np.ndarray:
    return np.asarray(world_T_gripper, dtype=np.float64) @ np.linalg.inv(
        _VGN_TCP_T_CONTACT_ADAPTER
    )


def vgn_transform_to_matrix(transform: Any) -> np.ndarray:
    return np.asarray(transform.as_matrix(), dtype=np.float64)


def matrix_from_quat_xyzw_translation(
    quaternion_xyzw: FloatArray,
    translation: FloatArray,
) -> np.ndarray:
    qx, qy, qz, qw = np.asarray(quaternion_xyzw, dtype=np.float64)
    norm = np.linalg.norm([qx, qy, qz, qw])
    if norm == 0.0:
        raise ValueError("quaternion norm must be non-zero")
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    rotation = np.asarray(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix
