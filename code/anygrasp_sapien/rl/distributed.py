from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize_distributed(
    requested: bool | None,
    *,
    backend: str = "nccl",
) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    enabled = world_size > 1 if requested is None else requested
    if not enabled:
        return DistributedContext()
    if world_size <= 1:
        raise ValueError("distributed mode must be launched with torchrun")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = None
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    dist.init_process_group(backend=backend, device_id=device)
    return DistributedContext(True, rank, local_rank, world_size)


def shard_episode_indices(total: int, context: DistributedContext) -> range:
    return range(context.rank, total, context.world_size)


def gather_objects(value: Any, context: DistributedContext) -> list[Any] | None:
    if not context.enabled:
        return [value]
    gathered = [None] * context.world_size if context.is_main else None
    dist.gather_object(value, gathered, dst=0)
    return gathered


def broadcast_module(module: torch.nn.Module, context: DistributedContext) -> None:
    if not context.enabled:
        return
    for tensor in module.state_dict().values():
        dist.broadcast(tensor, src=0)


def broadcast_int(value: int, context: DistributedContext) -> int:
    if not context.enabled:
        return value
    device = torch.device("cuda", context.local_rank) if dist.get_backend() == "nccl" else torch.device("cpu")
    tensor = torch.tensor(value, dtype=torch.int64, device=device)
    dist.broadcast(tensor, src=0)
    return int(tensor.item())


def broadcast_object(value: Any, context: DistributedContext) -> Any:
    if not context.enabled:
        return value
    values = [value]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def close_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()
