"""Dropout regularization layer."""

import numpy as np
from .module import Module
from ..tensor import Tensor


class Dropout(Module):
    """During training, randomly zeroes elements with probability p.

    Args:
        p: probability of an element to be zeroed
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self._training or self.p == 0.0:
            return x
        mask = (np.random.rand(*x.shape) > self.p).astype(x.dtype)
        scale = 1.0 / (1.0 - self.p)
        return x * Tensor(mask * scale)

    def __repr__(self):
        return f"Dropout(p={self.p})"
