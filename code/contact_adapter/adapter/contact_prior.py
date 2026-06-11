from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ContactPriorPrediction:
    points_gripper: np.ndarray
    scores: np.ndarray
    topk_indices: np.ndarray
    metadata: dict[str, Any]


class ContactCVAEPrior:
    """Runtime wrapper for the trained ContactCVAE contact-map generator."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        decode_mode: str = "prior-mean",
        topk_ratio: float = 0.05,
        topk_min_count: int = 32,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = _resolve_device(device)
        self.decode_mode = decode_mode
        self.topk_ratio = float(topk_ratio)
        self.topk_min_count = int(topk_min_count)
        if self.topk_ratio <= 0.0:
            raise ValueError("topk_ratio must be positive")
        if self.topk_min_count <= 0:
            raise ValueError("topk_min_count must be positive")
        if decode_mode not in {"prior-mean", "prior-sample"}:
            raise ValueError(f"unsupported decode_mode: {decode_mode}")

        from dense_contact.utils.models import ContactCVAEPointNet

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        model_config = dict(checkpoint.get("model_config") or {})
        self.model = ContactCVAEPointNet(**model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.metadata = {
            "checkpoint_path": self.checkpoint_path.as_posix(),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_metrics": checkpoint.get("metrics", {}),
            "model_config": model_config,
            "decode_mode": decode_mode,
            "device": str(self.device),
        }

    @torch.no_grad()
    def predict(self, points_gripper: np.ndarray) -> ContactPriorPrediction:
        points = np.asarray(points_gripper, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points_gripper must have shape (N, 3), got {points.shape}")
        tensor = torch.as_tensor(points[None, :, :], dtype=torch.float32, device=self.device)
        logits = self.model.decode_prior(
            tensor,
            sample_latent=self.decode_mode == "prior-sample",
        )
        scores = torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float32)
        topk_count = max(self.topk_min_count, int(np.ceil(points.shape[0] * self.topk_ratio)))
        topk_count = min(topk_count, points.shape[0])
        topk = np.argsort(scores)[::-1][:topk_count].astype(np.int32)
        metadata = {
            **self.metadata,
            "score_min": float(np.min(scores)),
            "score_mean": float(np.mean(scores)),
            "score_max": float(np.max(scores)),
            "topk_count": int(topk_count),
            "topk_ratio": self.topk_ratio,
            "topk_min_count": self.topk_min_count,
        }
        return ContactPriorPrediction(
            points_gripper=points,
            scores=scores,
            topk_indices=topk,
            metadata=metadata,
        )


def _resolve_device(device: str) -> torch.device:
    request = str(device).strip().lower()
    if request in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={device} requested but CUDA is not available")
    return torch.device(request)
