from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import torch


@dataclass(frozen=True)
class ManoModelConfig:
    mano_root: Path
    mano_side: str = "right"


@dataclass(frozen=True)
class ManoFitResult:
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    transl: np.ndarray
    vertices: np.ndarray
    joints: np.ndarray
    loss: float
    residual_rms: float
    metadata: dict[str, Any]


class ManoModel:
    def __init__(self, config: ManoModelConfig) -> None:
        self.config = config
        self._validate_config()
        self._mano = self._create_mano_model()

    def forward(
        self,
        *,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        betas: np.ndarray,
        transl: np.ndarray,
    ) -> dict[str, np.ndarray]:
        global_orient_t = torch.as_tensor(
            np.asarray(global_orient, dtype=np.float32).reshape(1, 3)
        )
        hand_pose_t = torch.as_tensor(
            np.asarray(hand_pose, dtype=np.float32).reshape(1, 45)
        )
        betas_t = torch.as_tensor(np.asarray(betas, dtype=np.float32).reshape(1, 10))
        transl_t = torch.as_tensor(np.asarray(transl, dtype=np.float32).reshape(1, 3))
        output = self._mano(
            global_orient=global_orient_t,
            hand_pose=hand_pose_t,
            betas=betas_t,
            transl=transl_t,
        )
        return {
            "vertices": output.vertices.detach().cpu().numpy().astype(np.float32),
            "joints": output.joints.detach().cpu().numpy().astype(np.float32),
        }

    def fit_initial_orient(self, rotation_matrix: np.ndarray) -> np.ndarray:
        rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32).reshape(3, 3)
        return Rotation.from_matrix(rotation_matrix).as_rotvec().astype(np.float32)

    @property
    def faces(self) -> np.ndarray:
        return np.asarray(self._mano.faces, dtype=np.int64)

    def _create_mano_model(self) -> Any:
        patch_numpy_for_chumpy()
        try:
            import smplx
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on env
            raise ModuleNotFoundError(
                "smplx is required for MANO retargeting; install the grasp-generator environment"
            ) from exc

        return smplx.MANO(
            model_path=(self.config.mano_root / "models").as_posix(),
            is_rhand=self.config.mano_side == "right",
            use_pca=False,
            flat_hand_mean=False,
            batch_size=1,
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


def patch_numpy_for_chumpy() -> None:
    aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)
