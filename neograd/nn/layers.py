"""Neural network layers."""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Union

from neograd.tensor import Tensor
from neograd.nn.module import Module, Parameter
from neograd.nn import functional as F


class Linear(Module):
    """Fully connected layer: y = x @ W^T + b"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Kaiming uniform init
        k = 1.0 / in_features
        self.weight = Parameter(np.random.uniform(-np.sqrt(k), np.sqrt(k), (out_features, in_features)))
        self.bias = Parameter(np.random.uniform(-np.sqrt(k), np.sqrt(k), (out_features,))) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"


class Conv2d(Module):
    """2D convolution layer using im2col for efficiency."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding

        kh, kw = self.kernel_size
        k = 1.0 / (in_channels * kh * kw)
        self.weight = Parameter(np.random.uniform(-np.sqrt(k), np.sqrt(k), (out_channels, in_channels, kh, kw)))
        self.bias = Parameter(np.zeros(out_channels)) if bias else None

    def _im2col(self, x: np.ndarray) -> Tuple[np.ndarray, int, int]:
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        if ph > 0 or pw > 0:
            x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode='constant')

        H_out = (x.shape[2] - kh) // sh + 1
        W_out = (x.shape[3] - kw) // sw + 1

        cols = np.zeros((N, C, kh, kw, H_out, W_out))
        for i in range(kh):
            i_max = i + sh * H_out
            for j in range(kw):
                j_max = j + sw * W_out
                cols[:, :, i, j, :, :] = x[:, :, i:i_max:sh, j:j_max:sw]

        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * H_out * W_out, -1)
        return cols, H_out, W_out

    def _col2im(self, cols: np.ndarray, x_shape: tuple) -> np.ndarray:
        N, C, H, W = x_shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        H_padded = H + 2 * ph
        W_padded = W + 2 * pw
        H_out = (H_padded - kh) // sh + 1
        W_out = (W_padded - kw) // sw + 1

        cols_reshaped = cols.reshape(N, H_out, W_out, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)

        x_padded = np.zeros((N, C, H_padded, W_padded))
        for i in range(kh):
            i_max = i + sh * H_out
            for j in range(kw):
                j_max = j + sw * W_out
                x_padded[:, :, i:i_max:sh, j:j_max:sw] += cols_reshaped[:, :, i, j, :, :]

        if ph > 0 or pw > 0:
            return x_padded[:, :, ph:-ph, pw:-pw]
        return x_padded

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        cols, H_out, W_out = self._im2col(x.data)

        w_flat = self.weight.data.reshape(self.out_channels, -1)
        out_data = cols @ w_flat.T  # (N*H_out*W_out, out_channels)
        out_data = out_data.reshape(N, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)

        if self.bias is not None:
            out_data = out_data + self.bias.data.reshape(1, -1, 1, 1)

        out = Tensor(out_data, requires_grad=x.requires_grad or self.weight.requires_grad, _children=(x, self.weight), _op="conv2d")

        layer = self

        def _backward():
            if layer.weight.requires_grad:
                dout_flat = out.grad.transpose(0, 2, 3, 1).reshape(-1, layer.out_channels)
                dw = dout_flat.T @ cols
                layer.weight._accumulate_grad(dw.reshape(layer.weight.shape))

            if layer.bias is not None and layer.bias.requires_grad:
                layer.bias._accumulate_grad(out.grad.sum(axis=(0, 2, 3)))

            if x.requires_grad:
                dout_flat = out.grad.transpose(0, 2, 3, 1).reshape(-1, layer.out_channels)
                dcols = dout_flat @ w_flat
                dx = layer._col2im(dcols, x.shape)
                x._accumulate_grad(dx)

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return (f"Conv2d({self.in_channels}, {self.out_channels}, "
                f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})")


class BatchNorm1d(Module):
    """Batch normalization for 2D inputs (N, C)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = Parameter(np.ones(num_features))
        self.beta = Parameter(np.zeros(num_features))
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.data.mean(axis=0)
            var = x.data.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean = self.running_mean
            var = self.running_var

        x_norm_data = (x.data - mean) / np.sqrt(var + self.eps)
        out_data = self.gamma.data * x_norm_data + self.beta.data
        out = Tensor(out_data, requires_grad=x.requires_grad or self.gamma.requires_grad, _children=(x, self.gamma, self.beta), _op="batchnorm1d")

        layer = self

        def _backward():
            N = x.shape[0]
            dx_norm = out.grad * layer.gamma.data
            dvar = np.sum(dx_norm * (x.data - mean) * (-0.5) * (var + layer.eps) ** (-1.5), axis=0)
            dmean = np.sum(dx_norm * (-1.0 / np.sqrt(var + layer.eps)), axis=0) + dvar * np.mean(-2.0 * (x.data - mean), axis=0)
            dx = dx_norm / np.sqrt(var + layer.eps) + dvar * 2.0 * (x.data - mean) / N + dmean / N

            if x.requires_grad:
                x._accumulate_grad(dx)
            if layer.gamma.requires_grad:
                layer.gamma._accumulate_grad(np.sum(out.grad * x_norm_data, axis=0))
            if layer.beta.requires_grad:
                layer.beta._accumulate_grad(np.sum(out.grad, axis=0))

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"BatchNorm1d({self.num_features})"


class BatchNorm2d(Module):
    """Batch normalization for 4D inputs (N, C, H, W)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = Parameter(np.ones((1, num_features, 1, 1)))
        self.beta = Parameter(np.zeros((1, num_features, 1, 1)))
        self.running_mean = np.zeros((1, num_features, 1, 1))
        self.running_var = np.ones((1, num_features, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.data.mean(axis=(0, 2, 3), keepdims=True)
            var = x.data.var(axis=(0, 2, 3), keepdims=True)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean = self.running_mean
            var = self.running_var

        x_norm_data = (x.data - mean) / np.sqrt(var + self.eps)
        out_data = self.gamma.data * x_norm_data + self.beta.data
        out = Tensor(out_data, requires_grad=x.requires_grad or self.gamma.requires_grad, _children=(x, self.gamma, self.beta), _op="batchnorm2d")

        layer = self

        def _backward():
            N, C, H, W = x.shape
            M = N * H * W
            dx_norm = out.grad * layer.gamma.data
            dvar = np.sum(dx_norm * (x.data - mean) * (-0.5) * (var + layer.eps) ** (-1.5), axis=(0, 2, 3), keepdims=True)
            dmean = np.sum(dx_norm * (-1.0 / np.sqrt(var + layer.eps)), axis=(0, 2, 3), keepdims=True)
            dmean += dvar * np.mean(-2.0 * (x.data - mean), axis=(0, 2, 3), keepdims=True)
            dx = dx_norm / np.sqrt(var + layer.eps) + dvar * 2.0 * (x.data - mean) / M + dmean / M

            if x.requires_grad:
                x._accumulate_grad(dx)
            if layer.gamma.requires_grad:
                layer.gamma._accumulate_grad(np.sum(out.grad * x_norm_data, axis=(0, 2, 3), keepdims=True))
            if layer.beta.requires_grad:
                layer.beta._accumulate_grad(np.sum(out.grad, axis=(0, 2, 3), keepdims=True))

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"BatchNorm2d({self.num_features})"


class LayerNorm(Module):
    """Layer normalization."""

    def __init__(self, normalized_shape, eps: float = 1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.gamma = Parameter(np.ones(self.normalized_shape))
        self.beta = Parameter(np.zeros(self.normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        dims = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))
        mean = x.data.mean(axis=dims, keepdims=True)
        var = x.data.var(axis=dims, keepdims=True)
        x_norm_data = (x.data - mean) / np.sqrt(var + self.eps)
        out_data = self.gamma.data * x_norm_data + self.beta.data
        out = Tensor(out_data, requires_grad=x.requires_grad or self.gamma.requires_grad, _children=(x, self.gamma, self.beta), _op="layernorm")

        layer = self

        def _backward():
            n = 1
            for d in dims:
                n *= x.shape[d]
            dx_norm = out.grad * layer.gamma.data
            dvar = np.sum(dx_norm * (x.data - mean) * (-0.5) * (var + layer.eps) ** (-1.5), axis=dims, keepdims=True)
            dmean = np.sum(dx_norm * (-1.0 / np.sqrt(var + layer.eps)), axis=dims, keepdims=True)
            dmean += dvar * np.mean(-2.0 * (x.data - mean), axis=dims, keepdims=True)
            dx = dx_norm / np.sqrt(var + layer.eps) + dvar * 2.0 * (x.data - mean) / n + dmean / n

            if x.requires_grad:
                x._accumulate_grad(dx)
            if layer.gamma.requires_grad:
                # Sum over batch dimensions
                batch_dims = tuple(range(x.ndim - len(layer.normalized_shape)))
                if batch_dims:
                    layer.gamma._accumulate_grad(np.sum(out.grad * x_norm_data, axis=batch_dims))
                else:
                    layer.gamma._accumulate_grad(out.grad * x_norm_data)
            if layer.beta.requires_grad:
                batch_dims = tuple(range(x.ndim - len(layer.normalized_shape)))
                if batch_dims:
                    layer.beta._accumulate_grad(np.sum(out.grad, axis=batch_dims))
                else:
                    layer.beta._accumulate_grad(out.grad)

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"LayerNorm({self.normalized_shape})"


class Dropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        return F.dropout(x, self.p, self.training)

    def __repr__(self) -> str:
        return f"Dropout(p={self.p})"


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()

    def __repr__(self) -> str:
        return "GELU()"


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Softmax(Module):
    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.softmax(x, dim=self.dim)

    def __repr__(self) -> str:
        return f"Softmax(dim={self.dim})"


class Embedding(Module):
    """Lookup table for embeddings."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim) * 0.01)

    def forward(self, x: Tensor) -> Tensor:
        return F.embedding(self.weight, x)

    def __repr__(self) -> str:
        return f"Embedding({self.num_embeddings}, {self.embedding_dim})"


class Flatten(Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(self.start_dim, self.end_dim)

    def __repr__(self) -> str:
        return f"Flatten(start_dim={self.start_dim}, end_dim={self.end_dim})"
