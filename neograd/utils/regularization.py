"""Regularization utilities."""

import numpy as np
from typing import List

from neograd.tensor import Tensor
from neograd.nn.module import Parameter


def l1_regularization(params: List[Parameter], lambda_: float = 0.01) -> Tensor:
    """L1 regularization penalty."""
    total = Tensor(0.0)
    for p in params:
        total = total + Tensor(np.abs(p.data).sum()) * lambda_
    return total


def l2_regularization(params: List[Parameter], lambda_: float = 0.01) -> Tensor:
    """L2 regularization penalty."""
    total = Tensor(0.0)
    for p in params:
        total = total + Tensor((p.data ** 2).sum()) * lambda_
    return total


def clip_grad_norm(params: List[Parameter], max_norm: float) -> float:
    """Clip gradients by global norm. Returns the total norm before clipping."""
    total_norm_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_norm_sq += float(np.sum(p.grad ** 2))
    total_norm = np.sqrt(total_norm_sq)

    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale

    return float(total_norm)


def clip_grad_value(params: List[Parameter], clip_value: float):
    """Clip gradients element-wise to [-clip_value, clip_value]."""
    for p in params:
        if p.grad is not None:
            p.grad = np.clip(p.grad, -clip_value, clip_value)
