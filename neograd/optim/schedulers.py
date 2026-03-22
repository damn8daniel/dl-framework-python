"""Learning rate schedulers."""

from __future__ import annotations

import math
from typing import Optional


class _LRScheduler:
    def __init__(self, optimizer, last_epoch: int = -1):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = last_epoch

    def step(self, *args, **kwargs):
        raise NotImplementedError

    def get_lr(self) -> float:
        raise NotImplementedError


class StepLR(_LRScheduler):
    """Decay LR by gamma every step_size epochs."""

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1):
        super().__init__(optimizer, last_epoch)
        self.step_size = step_size
        self.gamma = gamma

    def step(self):
        self.last_epoch += 1
        self.optimizer.lr = self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))

    def get_lr(self) -> float:
        return self.optimizer.lr


class CosineAnnealingLR(_LRScheduler):
    """Cosine annealing schedule."""

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0, last_epoch: int = -1):
        super().__init__(optimizer, last_epoch)
        self.T_max = T_max
        self.eta_min = eta_min

    def step(self):
        self.last_epoch += 1
        self.optimizer.lr = self.eta_min + (self.base_lr - self.eta_min) * (
            1 + math.cos(math.pi * self.last_epoch / self.T_max)
        ) / 2

    def get_lr(self) -> float:
        return self.optimizer.lr


class ReduceLROnPlateau:
    """Reduce LR when a metric has stopped improving."""

    def __init__(
        self,
        optimizer,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        min_lr: float = 0.0,
    ):
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.min_lr = min_lr
        self.best: Optional[float] = None
        self.num_bad_epochs = 0

    def step(self, metric: float):
        if self.best is None:
            self.best = metric
            return

        if self.mode == "min":
            improved = metric < self.best - self.threshold
        else:
            improved = metric > self.best + self.threshold

        if improved:
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.num_bad_epochs > self.patience:
            new_lr = max(self.optimizer.lr * self.factor, self.min_lr)
            self.optimizer.lr = new_lr
            self.num_bad_epochs = 0

    def get_lr(self) -> float:
        return self.optimizer.lr
