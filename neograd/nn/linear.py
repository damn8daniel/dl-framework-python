"""Linear (fully-connected) layer."""

import numpy as np
from .module import Module, Parameter
from ..tensor import Tensor


class Linear(Module):
    """Applies a linear transformation: y = xW^T + b

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: if True, adds a learnable bias
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform initialization
        k = 1.0 / in_features
        self.weight = Parameter(
            np.random.uniform(-np.sqrt(k), np.sqrt(k), (out_features, in_features))
        )
        if bias:
            self.bias = Parameter(
                np.random.uniform(-np.sqrt(k), np.sqrt(k), (out_features,))
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., in_features) -> (..., out_features)
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self):
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
