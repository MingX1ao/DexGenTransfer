from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, *, decay: float = 0.999) -> None:
        if decay <= 0.0 or decay >= 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.decay = float(decay)
        self.shadow = OrderedDict(
            (name, param.detach().clone())
            for name, param in model.state_dict().items()
            if torch.is_floating_point(param)
        )

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for name, shadow_value in self.shadow.items():
            value = state[name]
            shadow_value.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "shadow": OrderedDict((name, value.clone()) for name, value in self.shadow.items()),
        }

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        state = model.state_dict()
        backup = OrderedDict((name, state[name].detach().clone()) for name in self.shadow)
        try:
            state.update(self.shadow)
            model.load_state_dict(state)
            yield
        finally:
            state = model.state_dict()
            state.update(backup)
            model.load_state_dict(state)

