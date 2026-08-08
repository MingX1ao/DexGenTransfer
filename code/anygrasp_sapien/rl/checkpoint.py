from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import random
import subprocess
from typing import Any

import numpy as np
import torch


CHECKPOINT_SCHEMA_VERSION = 2

# These fields describe where and how a policy was trained, but they do not
# affect whether the policy can run in an otherwise compatible environment.
RUNTIME_PROVENANCE_FIELDS = frozenset({"object_split", "source_git_commit"})
RESUME_PROVENANCE_FIELDS = frozenset({"source_git_commit"})


class CheckpointContractError(ValueError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, str]:
    resolved = Path(path).expanduser().resolve()
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def build_contract(
    *,
    observation_dim: int,
    action_dim: int,
    observation_fields: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    action_transform_version: int,
    action_group_limits: Mapping[str, Any],
    joint_names: list[str] | tuple[str, ...],
    joint_limits: Any,
    hand_type: str,
    robot_uid: str,
    normalization: Mapping[str, Any],
    reward: Mapping[str, Any],
    environment: Mapping[str, Any],
    source_generator_checkpoint: str | Path,
    source_segmentation_checkpoint: str | Path,
    source_contact_checkpoint: str | Path | None = None,
    generator_weights: str = "ema",
    object_split: Mapping[str, Any] | None = None,
    source_git_commit: str | None = None,
) -> dict[str, Any]:
    """Create the immutable compatibility section of an RL checkpoint."""

    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "observation_dim": int(observation_dim),
        "action_dim": int(action_dim),
        "observation_fields": _json_value(observation_fields),
        "action_transform_version": int(action_transform_version),
        "action_group_limits": _json_value(action_group_limits),
        "joint_names": list(joint_names),
        "joint_limits": _json_value(joint_limits),
        "hand_type": str(hand_type),
        "robot_uid": str(robot_uid),
        "normalization": _json_value(normalization),
        "reward": _json_value(reward),
        "environment": _json_value(environment),
        "generator_weights": str(generator_weights),
        "generator_checkpoint": file_identity(source_generator_checkpoint),
        "segmentation_checkpoint": file_identity(source_segmentation_checkpoint),
        "contact_checkpoint": (
            None
            if source_contact_checkpoint is None
            else file_identity(source_contact_checkpoint)
        ),
        "object_split": _json_value(object_split or {}),
        "source_git_commit": source_git_commit or git_commit(),
    }


def save_checkpoint(
    path: str | Path,
    *,
    policy: torch.nn.Module,
    contract: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    normalizer: torch.nn.Module | None = None,
    step: int = 0,
    update: int = 0,
    rng_state: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write model and training state without mutating the source generator."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "contract": _json_value(contract),
        "policy_state_dict": policy.state_dict(),
        "actor_state_dict": (
            policy.actor.state_dict() if hasattr(policy, "actor") else None
        ),
        "critic_state_dict": (
            policy.critic.state_dict() if hasattr(policy, "critic") else None
        ),
        "optimizer_state_dict": (
            None if optimizer is None else optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            None if scheduler is None else scheduler.state_dict()
        ),
        "normalizer_state_dict": (
            None if normalizer is None else normalizer.state_dict()
        ),
        "step": int(step),
        "update": int(update),
        "rng_state": dict(capture_rng_state() if rng_state is None else rng_state),
        "metadata": _json_value(metadata or {}),
    }
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    *,
    policy: torch.nn.Module | None = None,
    expected_contract: Mapping[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    normalizer: torch.nn.Module | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise CheckpointContractError("checkpoint payload must be a mapping")
    if int(payload.get("schema_version", -1)) != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointContractError(
            f"unsupported checkpoint schema: {payload.get('schema_version')!r}"
        )
    actual_contract = payload.get("contract")
    if not isinstance(actual_contract, Mapping):
        raise CheckpointContractError("checkpoint has no contract")
    if expected_contract is not None:
        validate_contract(expected_contract, actual_contract)
    if policy is not None:
        state = payload.get("policy_state_dict", payload.get("model_state_dict"))
        if state is None:
            raise CheckpointContractError("checkpoint has no policy state")
        policy.load_state_dict(state)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if normalizer is not None and payload.get("normalizer_state_dict") is not None:
        normalizer.load_state_dict(payload["normalizer_state_dict"])
    if restore_rng and payload.get("rng_state") is not None:
        restore_rng_state(payload["rng_state"])
    return dict(payload)


def validate_contract(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> None:
    """Validate an expected contract as a recursive subset of a checkpoint."""

    for key, expected_value in expected.items():
        if key not in actual:
            raise CheckpointContractError(f"checkpoint contract is missing {key!r}")
        actual_value = actual[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                raise CheckpointContractError(f"contract field {key!r} is not a mapping")
            validate_contract(expected_value, actual_value)
        elif _json_value(expected_value) != _json_value(actual_value):
            raise CheckpointContractError(
                f"checkpoint contract mismatch for {key!r}: "
                f"expected {expected_value!r}, got {actual_value!r}"
            )


def runtime_compatibility_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Return contract fields that must match when running a saved policy."""

    return _without_contract_fields(contract, RUNTIME_PROVENANCE_FIELDS)


def resume_compatibility_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Return contract fields that must match when resuming policy training."""

    return _without_contract_fields(contract, RESUME_PROVENANCE_FIELDS)


def _without_contract_fields(
    contract: Mapping[str, Any], fields: frozenset[str]
) -> dict[str, Any]:
    return {
        str(key): _json_value(value)
        for key, value in contract.items()
        if key not in fields
    }


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    try:
        json.dumps(value)
    except TypeError as error:
        raise TypeError(f"contract value is not serializable: {value!r}") from error
    return value
