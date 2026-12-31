"""Exponential Moving Average (EMA) parameter tracker with warmup decay."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator

import torch
import torch.nn as nn


class EMA:
    """Maintains an exponential moving average shadow copy of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.clone().detach() for k, v in model.state_dict().items()
        }
        self.best_shadow_state: Dict[str, torch.Tensor] = {}
        self.best_loss: float = float("inf")

    @property
    def current_decay(self) -> float:
        """Warmup-adjusted decay rate to prevent cold-start lag at early steps."""
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    def update(self) -> None:
        self.num_updates += 1
        d = self.current_decay
        with torch.no_grad():
            for name, param in self.model.state_dict().items():
                if param.dtype.is_floating_point:
                    self.shadow[name].mul_(d).add_(param, alpha=1.0 - d)
                else:
                    self.shadow[name].copy_(param)

    def apply_shadow(self) -> None:
        self.model.load_state_dict(self.shadow)

    @contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Temporarily swap EMA shadow parameters into `self.model`."""
        backup = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
        self.apply_shadow()
        try:
            yield
        finally:
            self.model.load_state_dict(backup)

    def save_current_shadow_as_best(self, loss: float, force: bool = False) -> bool:
        if force or loss < self.best_loss:
            self.best_loss = loss
            self.best_shadow_state = {k: v.clone().detach() for k, v in self.shadow.items()}
            return True
        return False

    def apply_best_shadow(self) -> bool:
        """Load the best recorded EMA checkpoint; falls back to current shadow if unset."""
        if not self.best_shadow_state:
            self.apply_shadow()
            return False
        self.model.load_state_dict(self.best_shadow_state)
        return True
