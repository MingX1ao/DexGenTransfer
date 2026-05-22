from __future__ import annotations

import math

import numpy as np
import torch


def validate_torch_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    ndim: int | None = None,
    last_dim: int | None = None,
    floating: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {tuple(tensor.shape)}")
    if last_dim is not None and tensor.shape[-1] != last_dim:
        raise ValueError(
            f"{name} must have last dimension {last_dim}, got shape {tuple(tensor.shape)}"
        )
    if floating and not torch.is_floating_point(tensor):
        raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")


def validate_numpy_array(
    name: str,
    array: np.ndarray,
    *,
    dtype: np.dtype | type[np.generic] | None = None,
    ndim: int | None = None,
) -> None:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be an ndarray, got {type(array).__name__}")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {array.shape}")
    if dtype is not None and array.dtype != np.dtype(dtype):
        raise RuntimeError(f"{name} has dtype {array.dtype}, expected {np.dtype(dtype)}")


def validate_finite_scalar(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}")

