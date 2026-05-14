from __future__ import annotations

import math

import numpy as np
import torch


def validate_finite_scalar(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}")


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


def validate_same_shape(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    lhs_name: str,
    rhs_name: str,
) -> None:
    validate_torch_tensor(lhs_name, lhs)
    validate_torch_tensor(rhs_name, rhs)
    if lhs.shape != rhs.shape:
        raise ValueError(
            f"{lhs_name} and {rhs_name} must have the same shape, got "
            f"{tuple(lhs.shape)} and {tuple(rhs.shape)}"
        )
    if lhs.device != rhs.device:
        raise ValueError(f"{lhs_name} and {rhs_name} must be on the same device")


def validate_same_device(*named_tensors: tuple[str, torch.Tensor]) -> None:
    if not named_tensors:
        raise ValueError("validate_same_device requires at least one tensor")
    base_name, base_tensor = named_tensors[0]
    validate_torch_tensor(base_name, base_tensor)
    base_device = base_tensor.device
    for name, tensor in named_tensors[1:]:
        validate_torch_tensor(name, tensor)
        if tensor.device != base_device:
            raise ValueError(
                f"{base_name} and {name} must be on the same device, got "
                f"{base_device} and {tensor.device}"
            )


def validate_batched_points(name: str, tensor: torch.Tensor) -> None:
    validate_torch_tensor(name, tensor, ndim=3, last_dim=3)


def validate_heatmap(name: str, tensor: torch.Tensor) -> None:
    validate_torch_tensor(name, tensor, ndim=2)


def validate_vector_batch_pair(
    batch_tensor: torch.Tensor,
    vector_tensor: torch.Tensor,
    batch_name: str,
    vector_name: str,
) -> None:
    validate_torch_tensor(batch_name, batch_tensor, ndim=2)
    validate_torch_tensor(vector_name, vector_tensor, ndim=1)
    if batch_tensor.shape[1] != vector_tensor.shape[0]:
        raise ValueError(
            f"{batch_name} width and {vector_name} length must match, got "
            f"{batch_tensor.shape[1]} and {vector_tensor.shape[0]}"
        )
    if batch_tensor.device != vector_tensor.device:
        raise ValueError(f"{batch_name} and {vector_name} must be on the same device")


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
