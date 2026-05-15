from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import torch

from utils.loss_module import LossWeights


def make_timestamped_run_dir(output_root: Path, sample_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"{timestamp}_{sample_id}"


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def parse_loss_weights(loss_weights_arg: str | None) -> LossWeights:
    if loss_weights_arg is None:
        return LossWeights(
            contact=1.0,
            penetration=1.0,
            self_collision=1.0,
            joint_limit=0.1,
            joint_prior=0.01,
            pose_prior=0.01,
        )

    try:
        raw_values = json.loads(loss_weights_arg)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "--loss-weights must be a JSON-style array like "
            "[1.0, 1.0, 1.0, 0.1, 0.01, 0.01]"
        ) from exc

    if not isinstance(raw_values, list):
        raise ValueError("--loss-weights must decode to a list")
    if len(raw_values) != 6:
        raise ValueError(
            "--loss-weights must contain exactly 6 values in this order: "
            "[contact, penetration, self_collision, joint_limit, joint_prior, pose_prior]"
        )

    values: list[float] = []
    for index, value in enumerate(raw_values):
        if not isinstance(value, (int, float)):
            raise TypeError(
                f"--loss-weights[{index}] must be numeric, got {type(value).__name__}"
            )
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"--loss-weights[{index}] must be finite, got {value}")
        values.append(value)

    return LossWeights(
        contact=values[0],
        penetration=values[1],
        self_collision=values[2],
        joint_limit=values[3],
        joint_prior=values[4],
        pose_prior=values[5],
    )


def parse_csv_tuple(arg: str | None, *, default: tuple[str, ...]) -> tuple[str, ...]:
    if arg is None:
        return default
    values = tuple(item.strip() for item in arg.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one comma-separated value")
    return values
