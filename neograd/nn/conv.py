"""Convolutional layers."""

import numpy as np
from .module import Module, Parameter
from ..tensor import Tensor


class Conv2d(Module):
    """2D convolution layer.

    Args:
        in_channels: number of channels in the input
        out_channels: number of channels produced by the convolution
        kernel_size: size of the convolving kernel
        stride: stride of the convolution
        padding: zero-padding added to both sides
        bias: if True, adds a learnable bias
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        # Kaiming initialization
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        std = np.sqrt(2.0 / fan_in)
        self.weight = Parameter(
            np.random.randn(out_channels, in_channels, *self.kernel_size) * std
        )
        if bias:
            self.bias = Parameter(np.zeros(out_channels))
        else:
            self.bias = None

    def _im2col(self, x: np.ndarray) -> np.ndarray:
        """Convert image patches to columns for efficient convolution."""
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        oh = (H - kh) // sh + 1
        ow = (W - kw) // sw + 1

        # Use stride tricks for efficiency
        shape = (N, C, kh, kw, oh, ow)
        strides = (
            x.strides[0],
            x.strides[1],
            x.strides[2],
            x.strides[3],
            x.strides[2] * sh,
            x.strides[3] * sw,
        )
        cols = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
        cols = cols.reshape(N, C * kh * kw, oh * ow)
        return cols

    def _pad_input(self, x: np.ndarray) -> np.ndarray:
        if self.padding[0] == 0 and self.padding[1] == 0:
            return x
        return np.pad(
            x,
            ((0, 0), (0, 0), (self.padding[0], self.padding[0]), (self.padding[1], self.padding[1])),
            mode="constant",
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: input tensor of shape (N, C_in, H, W)

        Returns:
            output tensor of shape (N, C_out, H_out, W_out)
        """
        x_data = x.data
        N, C, H, W = x_data.shape
        x_padded = self._pad_input(x_data)
        _, _, Hp, Wp = x_padded.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        oh = (Hp - kh) // sh + 1
        ow = (Wp - kw) // sw + 1

        # im2col
        cols = self._im2col(x_padded)  # (N, C*kh*kw, oh*ow)
        w_reshaped = self.weight.data.reshape(self.out_channels, -1)  # (C_out, C*kh*kw)

        # convolve
        out_data = np.einsum("ij,njk->nik", w_reshaped, cols)  # (N, C_out, oh*ow)
        out_data = out_data.reshape(N, self.out_channels, oh, ow)

        if self.bias is not None:
            out_data = out_data + self.bias.data.reshape(1, -1, 1, 1)

        out = Tensor(out_data, requires_grad=x.requires_grad or self.weight.requires_grad)

        if out.requires_grad:
            from ..tensor import Function

            class Conv2dBackward(Function):
                def __init__(self_fn, conv_layer, x_tensor, x_padded_np, cols_np):
                    parents = [t for t in [x_tensor, conv_layer.weight] if t.requires_grad]
                    if conv_layer.bias is not None and conv_layer.bias.requires_grad:
                        parents.append(conv_layer.bias)
                    super().__init__(*parents)
                    self_fn.conv = conv_layer
                    self_fn.x_tensor = x_tensor
                    self_fn.x_padded = x_padded_np
                    self_fn.cols = cols_np

                def backward(self_fn, grad_output):
                    conv = self_fn.conv
                    grad_out = grad_output  # (N, C_out, oh, ow)
                    N_b = grad_out.shape[0]
                    grad_out_reshaped = grad_out.reshape(N_b, conv.out_channels, -1)

                    grads = []
                    parent_idx = 0

                    # grad w.r.t. input
                    if self_fn.x_tensor.requires_grad:
                        w_reshaped = conv.weight.data.reshape(conv.out_channels, -1)
                        dcols = np.einsum("ij,nik->njk", w_reshaped, grad_out_reshaped)
                        # col2im
                        dx_padded = np.zeros_like(self_fn.x_padded)
                        _, _, Hp, Wp = dx_padded.shape
                        kh_b, kw_b = conv.kernel_size
                        sh_b, sw_b = conv.stride
                        oh_b = (Hp - kh_b) // sh_b + 1
                        ow_b = (Wp - kw_b) // sw_b + 1

                        dcols_reshaped = dcols.reshape(N_b, conv.in_channels, kh_b, kw_b, oh_b, ow_b)
                        for i in range(kh_b):
                            for j in range(kw_b):
                                dx_padded[:, :, i:i + oh_b * sh_b:sh_b, j:j + ow_b * sw_b:sw_b] += dcols_reshaped[:, :, i, j, :, :]

                        if conv.padding[0] > 0 or conv.padding[1] > 0:
                            ph, pw = conv.padding
                            dx = dx_padded[:, :, ph:-ph if ph > 0 else None, pw:-pw if pw > 0 else None]
                        else:
                            dx = dx_padded
                        grads.append(dx)
                        parent_idx += 1

                    # grad w.r.t. weight
                    if conv.weight.requires_grad:
                        dw = np.einsum("nik,njk->nij", grad_out_reshaped, self_fn.cols)
                        dw = dw.sum(axis=0)
                        dw = dw.reshape(conv.weight.shape)
                        grads.append(dw)
                        parent_idx += 1

                    # grad w.r.t. bias
                    if conv.bias is not None and conv.bias.requires_grad:
                        db = grad_out.sum(axis=(0, 2, 3))
                        grads.append(db)

                    return tuple(grads)

            fn = Conv2dBackward(self, x, x_padded, cols)
            out._grad_fn = fn
            out._is_leaf = False

        return out

    def __repr__(self):
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding})"
        )
