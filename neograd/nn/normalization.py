"""Normalization layers: BatchNorm and LayerNorm."""

import numpy as np
from .module import Module, Parameter
from ..tensor import Tensor


class BatchNorm1d(Module):
    """Batch Normalization over a 2D input (N, C).

    Args:
        num_features: C from an expected input of size (N, C)
        eps: value added for numerical stability
        momentum: value used for running_mean / running_var computation
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        self.weight = Parameter(np.ones(num_features))   # gamma
        self.bias = Parameter(np.zeros(num_features))     # beta
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.num_batches_tracked = 0

    def forward(self, x: Tensor) -> Tensor:
        if self._training:
            mean = x.data.mean(axis=0)
            var = x.data.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            self.num_batches_tracked += 1
        else:
            mean = self.running_mean
            var = self.running_var

        x_norm = (x - Tensor(mean)) * Tensor(1.0 / np.sqrt(var + self.eps))
        return x_norm * self.weight + self.bias

    def __repr__(self):
        return f"BatchNorm1d({self.num_features}, eps={self.eps}, momentum={self.momentum})"


class BatchNorm2d(Module):
    """Batch Normalization over a 4D input (N, C, H, W).

    Args:
        num_features: C from an expected input of size (N, C, H, W)
        eps: value added for numerical stability
        momentum: value used for running_mean / running_var computation
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        self.weight = Parameter(np.ones(num_features))
        self.bias = Parameter(np.zeros(num_features))
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.num_batches_tracked = 0

    def forward(self, x: Tensor) -> Tensor:
        # x: (N, C, H, W)
        if self._training:
            mean = x.data.mean(axis=(0, 2, 3))
            var = x.data.var(axis=(0, 2, 3))
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            self.num_batches_tracked += 1
        else:
            mean = self.running_mean
            var = self.running_var

        mean_t = Tensor(mean.reshape(1, -1, 1, 1))
        inv_std = Tensor((1.0 / np.sqrt(var + self.eps)).reshape(1, -1, 1, 1))
        gamma = self.weight.reshape(1, -1, 1, 1)
        beta = self.bias.reshape(1, -1, 1, 1)

        x_norm = (x - mean_t) * inv_std
        return x_norm * gamma + beta

    def __repr__(self):
        return f"BatchNorm2d({self.num_features}, eps={self.eps}, momentum={self.momentum})"


class LayerNorm(Module):
    """Layer Normalization.

    Args:
        normalized_shape: input shape from an expected input
        eps: value added for numerical stability
    """

    def __init__(self, normalized_shape, eps: float = 1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps

        self.weight = Parameter(np.ones(self.normalized_shape))
        self.bias = Parameter(np.zeros(self.normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        dims = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))
        mean = x.mean(dim=dims, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=dims, keepdim=True)
        x_norm = diff * (var + Tensor(self.eps)) ** (-0.5)
        return x_norm * self.weight + self.bias

    def __repr__(self):
        return f"LayerNorm({self.normalized_shape}, eps={self.eps})"
