"""
Core Tensor class with autograd support.
Implements reverse-mode automatic differentiation over n-dimensional arrays.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Union, List

Shape = Tuple[int, ...]
Arrayable = Union[float, int, list, np.ndarray]


def _ensure_array(data: Arrayable) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data.astype(np.float64) if data.dtype != np.float64 else data
    return np.array(data, dtype=np.float64)


def _unbroadcast(grad: np.ndarray, shape: Shape) -> np.ndarray:
    """Sum out dimensions that were broadcast to match shape."""
    if shape == ():
        return np.array(grad.sum(), dtype=np.float64)
    ndims_added = grad.ndim - len(shape)
    for _ in range(ndims_added):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """N-dimensional tensor with automatic differentiation."""

    def __init__(
        self,
        data: Arrayable,
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ):
        self.data = _ensure_array(data)
        self.requires_grad = requires_grad
        self.grad: Optional[np.ndarray] = None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self) -> Shape:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def size(self, dim: Optional[int] = None):
        if dim is None:
            return self.shape
        return self.shape[dim]

    def numel(self) -> int:
        return self.data.size

    def item(self) -> float:
        return float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False)

    def zero_grad(self):
        self.grad = None

    def clone(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=self.requires_grad)

    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(self.data.reshape(shape), requires_grad=self.requires_grad, _children=(self,), _op="reshape")
        orig_shape = self.data.shape

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad.reshape(orig_shape))

        out._backward = _backward
        return out

    def view(self, *shape) -> "Tensor":
        return self.reshape(*shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        if end_dim < 0:
            end_dim = self.ndim + end_dim
        new_shape = self.shape[:start_dim] + (-1,) + self.shape[end_dim + 1:]
        return self.reshape(new_shape)

    def unsqueeze(self, dim: int) -> "Tensor":
        out = Tensor(
            np.expand_dims(self.data, axis=dim),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="unsqueeze",
        )
        parent = self

        def _backward():
            if parent.requires_grad:
                parent._accumulate_grad(out.grad.squeeze(axis=dim))

        out._backward = _backward
        return out

    def squeeze(self, dim: Optional[int] = None) -> "Tensor":
        new_data = np.squeeze(self.data, axis=dim) if dim is not None else np.squeeze(self.data)
        out = Tensor(new_data, requires_grad=self.requires_grad, _children=(self,), _op="squeeze")
        parent = self

        def _backward():
            if parent.requires_grad:
                parent._accumulate_grad(out.grad.reshape(parent.shape))

        out._backward = _backward
        return out

    def transpose(self, dim0: int = -2, dim1: int = -1) -> "Tensor":
        axes = list(range(self.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        out = Tensor(
            np.transpose(self.data, axes),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="transpose",
        )
        parent = self

        def _backward():
            if parent.requires_grad:
                inv_axes = [0] * len(axes)
                for i, a in enumerate(axes):
                    inv_axes[a] = i
                parent._accumulate_grad(np.transpose(out.grad, inv_axes))

        out._backward = _backward
        return out

    def permute(self, *dims) -> "Tensor":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        out = Tensor(
            np.transpose(self.data, dims),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="permute",
        )
        parent = self

        def _backward():
            if parent.requires_grad:
                inv = [0] * len(dims)
                for i, d in enumerate(dims):
                    inv[d] = i
                parent._accumulate_grad(np.transpose(out.grad, inv))

        out._backward = _backward
        return out

    def _accumulate_grad(self, grad: np.ndarray):
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad = self.grad + grad

    # ---- Arithmetic ----

    def __add__(self, other) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad, _children=(self, other), _op="+")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad, self.shape))
            if other.requires_grad:
                other._accumulate_grad(_unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __radd__(self, other) -> "Tensor":
        return self + other

    def __neg__(self) -> "Tensor":
        return self * (-1.0)

    def __sub__(self, other) -> "Tensor":
        return self + (-other)

    def __rsub__(self, other) -> "Tensor":
        return (-self) + other

    def __mul__(self, other) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad, _children=(self, other), _op="*")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad * other.data, self.shape))
            if other.requires_grad:
                other._accumulate_grad(_unbroadcast(out.grad * self.data, other.shape))

        out._backward = _backward
        return out

    def __rmul__(self, other) -> "Tensor":
        return self * other

    def __truediv__(self, other) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data / other.data, requires_grad=self.requires_grad or other.requires_grad, _children=(self, other), _op="/")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad / other.data, self.shape))
            if other.requires_grad:
                other._accumulate_grad(_unbroadcast(-out.grad * self.data / (other.data ** 2), other.shape))

        out._backward = _backward
        return out

    def __rtruediv__(self, other) -> "Tensor":
        return Tensor(other) / self

    def __pow__(self, power: Union[int, float]) -> "Tensor":
        out = Tensor(self.data ** power, requires_grad=self.requires_grad, _children=(self,), _op=f"**{power}")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    def matmul(self, other: "Tensor") -> "Tensor":
        out = Tensor(self.data @ other.data, requires_grad=self.requires_grad or other.requires_grad, _children=(self, other), _op="@")

        def _backward():
            if self.requires_grad:
                g = out.grad @ np.swapaxes(other.data, -2, -1)
                self._accumulate_grad(_unbroadcast(g, self.shape))
            if other.requires_grad:
                g = np.swapaxes(self.data, -2, -1) @ out.grad
                other._accumulate_grad(_unbroadcast(g, other.shape))

        out._backward = _backward
        return out

    # ---- Reductions ----

    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad, _children=(self,), _op="sum")

        def _backward():
            if self.requires_grad:
                g = out.grad
                if axis is not None and not keepdims:
                    if isinstance(axis, int):
                        g = np.expand_dims(g, axis=axis)
                    else:
                        for ax in sorted(axis):
                            g = np.expand_dims(g, axis=ax)
                self._accumulate_grad(np.broadcast_to(g, self.shape).copy())

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.mean(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad, _children=(self,), _op="mean")
        n = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int)
            else np.prod([self.data.shape[a] for a in axis])
        )

        def _backward():
            if self.requires_grad:
                g = out.grad / n
                if axis is not None and not keepdims:
                    if isinstance(axis, int):
                        g = np.expand_dims(g, axis=axis)
                    else:
                        for ax in sorted(axis):
                            g = np.expand_dims(g, axis=ax)
                self._accumulate_grad(np.broadcast_to(g, self.shape).copy())

        out._backward = _backward
        return out

    def var(self, axis=None, keepdims: bool = False, unbiased: bool = True) -> "Tensor":
        m = self.mean(axis=axis, keepdims=True)
        diff = self - m
        sq = diff ** 2
        n = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int)
            else np.prod([self.data.shape[a] for a in axis])
        )
        denom = (n - 1) if unbiased else n
        return sq.sum(axis=axis, keepdims=keepdims) / denom

    def max(self, axis=None, keepdims: bool = False) -> "Tensor":
        out_data = self.data.max(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="max")

        def _backward():
            if self.requires_grad:
                g = out.grad
                max_vals = self.data.max(axis=axis, keepdims=True)
                mask = (self.data == max_vals).astype(np.float64)
                mask = mask / mask.sum(axis=axis, keepdims=True)
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                self._accumulate_grad(np.broadcast_to(g, self.shape) * mask)

        out._backward = _backward
        return out

    # ---- Activations / elementwise ----

    def relu(self) -> "Tensor":
        out = Tensor(np.maximum(self.data, 0), requires_grad=self.requires_grad, _children=(self,), _op="relu")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * (self.data > 0).astype(np.float64))

        out._backward = _backward
        return out

    def gelu(self) -> "Tensor":
        c = np.sqrt(2.0 / np.pi)
        inner = c * (self.data + 0.044715 * self.data ** 3)
        tanh_inner = np.tanh(inner)
        out_data = 0.5 * self.data * (1.0 + tanh_inner)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="gelu")

        def _backward():
            if self.requires_grad:
                sech2 = 1.0 - tanh_inner ** 2
                d_inner = c * (1.0 + 3 * 0.044715 * self.data ** 2)
                grad = 0.5 * (1.0 + tanh_inner) + 0.5 * self.data * sech2 * d_inner
                self._accumulate_grad(out.grad * grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        out = Tensor(s, requires_grad=self.requires_grad, _children=(self,), _op="sigmoid")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * s * (1.0 - s))

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, requires_grad=self.requires_grad, _children=(self,), _op="tanh")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * (1.0 - t ** 2))

        out._backward = _backward
        return out

    def exp(self) -> "Tensor":
        e = np.exp(np.clip(self.data, -500, 500))
        out = Tensor(e, requires_grad=self.requires_grad, _children=(self,), _op="exp")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * e)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = Tensor(np.log(self.data + 1e-12), requires_grad=self.requires_grad, _children=(self,), _op="log")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad / (self.data + 1e-12))

        out._backward = _backward
        return out

    def sqrt(self) -> "Tensor":
        return self ** 0.5

    def abs(self) -> "Tensor":
        out = Tensor(np.abs(self.data), requires_grad=self.requires_grad, _children=(self,), _op="abs")

        def _backward():
            if self.requires_grad:
                self._accumulate_grad(out.grad * np.sign(self.data))

        out._backward = _backward
        return out

    def clamp(self, min_val: Optional[float] = None, max_val: Optional[float] = None) -> "Tensor":
        out_data = self.data.copy()
        if min_val is not None:
            out_data = np.maximum(out_data, min_val)
        if max_val is not None:
            out_data = np.minimum(out_data, max_val)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="clamp")

        def _backward():
            if self.requires_grad:
                mask = np.ones_like(self.data)
                if min_val is not None:
                    mask *= (self.data >= min_val).astype(np.float64)
                if max_val is not None:
                    mask *= (self.data <= max_val).astype(np.float64)
                self._accumulate_grad(out.grad * mask)

        out._backward = _backward
        return out

    # ---- Indexing ----

    def __getitem__(self, idx) -> "Tensor":
        out = Tensor(self.data[idx], requires_grad=self.requires_grad, _children=(self,), _op="getitem")
        parent = self

        def _backward():
            if parent.requires_grad:
                g = np.zeros_like(parent.data)
                np.add.at(g, idx, out.grad)
                parent._accumulate_grad(g)

        out._backward = _backward
        return out

    # ---- Backward ----

    def backward(self, grad: Optional[np.ndarray] = None):
        if grad is None:
            assert self.data.size == 1, "backward() requires grad for non-scalar tensors"
            grad = np.ones_like(self.data)

        self.grad = grad

        topo: List[Tensor] = []
        visited = set()

        def build_topo(v: Tensor):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        for node in reversed(topo):
            node._backward()

    # ---- Repr ----

    def __repr__(self) -> str:
        grad_info = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data}{grad_info})"

    def __len__(self) -> int:
        return self.shape[0]

    def __hash__(self):
        return id(self)


# ---- Factory functions ----

def zeros(*shape, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def ones(*shape, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.ones(shape), requires_grad=requires_grad)


def randn(*shape, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.random.randn(*shape), requires_grad=requires_grad)


def rand(*shape, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(np.random.rand(*shape), requires_grad=requires_grad)


def arange(start, stop=None, step=1, requires_grad: bool = False) -> Tensor:
    if stop is None:
        return Tensor(np.arange(start, step=step), requires_grad=requires_grad)
    return Tensor(np.arange(start, stop, step), requires_grad=requires_grad)


def eye(n: int, requires_grad: bool = False) -> Tensor:
    return Tensor(np.eye(n), requires_grad=requires_grad)


def from_numpy(arr: np.ndarray, requires_grad: bool = False) -> Tensor:
    return Tensor(arr.copy(), requires_grad=requires_grad)


def cat(tensors: List[Tensor], dim: int = 0) -> Tensor:
    data = np.concatenate([t.data for t in tensors], axis=dim)
    req_grad = any(t.requires_grad for t in tensors)
    out = Tensor(data, requires_grad=req_grad, _children=tuple(tensors), _op="cat")
    sizes = [t.shape[dim] for t in tensors]

    def _backward():
        splits = np.cumsum(sizes)[:-1]
        grads = np.split(out.grad, splits, axis=dim)
        for t, g in zip(tensors, grads):
            if t.requires_grad:
                t._accumulate_grad(g)

    out._backward = _backward
    return out


def stack(tensors: List[Tensor], dim: int = 0) -> Tensor:
    expanded = [t.unsqueeze(dim) for t in tensors]
    return cat(expanded, dim=dim)
