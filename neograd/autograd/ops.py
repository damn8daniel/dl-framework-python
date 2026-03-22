"""
Functional interface to differentiable operations.
"""

from ..tensor import Tensor, _ensure_tensor


def add(a: Tensor, b: Tensor) -> Tensor:
    return a + b

def sub(a: Tensor, b: Tensor) -> Tensor:
    return a - b

def mul(a: Tensor, b: Tensor) -> Tensor:
    return a * b

def div(a: Tensor, b: Tensor) -> Tensor:
    return a / b

def matmul(a: Tensor, b: Tensor) -> Tensor:
    return a @ b

def exp(a: Tensor) -> Tensor:
    return a.exp()

def log(a: Tensor) -> Tensor:
    return a.log()

def relu(a: Tensor) -> Tensor:
    return a.relu()

def sigmoid(a: Tensor) -> Tensor:
    return a.sigmoid()

def tanh(a: Tensor) -> Tensor:
    return a.tanh()

def sum_op(a: Tensor, dim=None, keepdim=False) -> Tensor:
    return a.sum(dim=dim, keepdim=keepdim)

def mean_op(a: Tensor, dim=None, keepdim=False) -> Tensor:
    return a.mean(dim=dim, keepdim=keepdim)

def reshape_op(a: Tensor, shape) -> Tensor:
    return a.reshape(shape)

def transpose_op(a: Tensor, dim0=-2, dim1=-1) -> Tensor:
    return a.transpose(dim0, dim1)
