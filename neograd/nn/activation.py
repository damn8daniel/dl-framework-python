"""Activation function modules."""

import numpy as np
from .module import Module
from ..tensor import Tensor, _apply_op, Function


class ReLU(Module):
    """Applies ReLU activation: max(0, x)."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self):
        return "ReLU()"


class LeakyReLU(Module):
    """Applies Leaky ReLU: max(negative_slope * x, x)."""

    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        return _apply_op(_LeakyReluOp, x, negative_slope=self.negative_slope)

    def __repr__(self):
        return f"LeakyReLU(negative_slope={self.negative_slope})"


class _LeakyReluOp(Function):
    def forward(self, a, negative_slope=0.01):
        self.save_for_backward(a=a, negative_slope=negative_slope)
        return np.where(a > 0, a, a * negative_slope)

    def backward(self, grad):
        a = self.saved["a"]
        ns = self.saved["negative_slope"]
        return (np.where(a > 0, grad, grad * ns),)


class GELU(Module):
    """Gaussian Error Linear Unit activation."""

    def forward(self, x: Tensor) -> Tensor:
        return _apply_op(_GELUOp, x)

    def __repr__(self):
        return "GELU()"


class _GELUOp(Function):
    def forward(self, a):
        # GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        self.save_for_backward(a=a)
        c = np.sqrt(2.0 / np.pi)
        self._inner = c * (a + 0.044715 * a ** 3)
        self._tanh = np.tanh(self._inner)
        return 0.5 * a * (1.0 + self._tanh)

    def backward(self, grad):
        a = self.saved["a"]
        c = np.sqrt(2.0 / np.pi)
        tanh_val = self._tanh
        sech2 = 1.0 - tanh_val ** 2
        d_inner = c * (1.0 + 3 * 0.044715 * a ** 2)
        dgelu = 0.5 * (1.0 + tanh_val) + 0.5 * a * sech2 * d_inner
        return (grad * dgelu,)


class Sigmoid(Module):
    """Applies sigmoid activation: 1 / (1 + exp(-x))."""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self):
        return "Sigmoid()"


class Softmax(Module):
    """Applies softmax activation along a dimension.

    Args:
        dim: dimension along which to compute softmax
    """

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return _apply_op(_SoftmaxOp, x, dim=self.dim)

    def __repr__(self):
        return f"Softmax(dim={self.dim})"


class _SoftmaxOp(Function):
    def forward(self, a, dim=-1):
        self.save_for_backward(dim=dim)
        shifted = a - np.max(a, axis=dim, keepdims=True)
        exp_vals = np.exp(shifted)
        result = exp_vals / np.sum(exp_vals, axis=dim, keepdims=True)
        self.save_for_backward(dim=dim, result=result)
        return result

    def backward(self, grad):
        s = self.saved["result"]
        dim = self.saved["dim"]
        # ds_i/da_j = s_i * (delta_ij - s_j)
        sum_grad = np.sum(grad * s, axis=dim, keepdims=True)
        return (s * (grad - sum_grad),)


class Tanh(Module):
    """Applies tanh activation."""

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def __repr__(self):
        return "Tanh()"


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Functional softmax."""
    return _apply_op(_SoftmaxOp, x, dim=dim)


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Functional log_softmax."""
    shifted = x - x.max(dim=dim, keepdim=True)
    log_sum_exp = shifted.exp().sum(dim=dim, keepdim=True).log()
    return shifted - log_sum_exp
