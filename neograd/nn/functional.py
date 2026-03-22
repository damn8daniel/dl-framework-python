"""Functional interface for neural network operations."""

import numpy as np
from neograd.tensor import Tensor


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Numerically stable softmax."""
    shifted = x.data - x.data.max(axis=dim, keepdims=True)
    e = np.exp(shifted)
    s = e / e.sum(axis=dim, keepdims=True)
    out = Tensor(s, requires_grad=x.requires_grad, _children=(x,), _op="softmax")

    def _backward():
        if x.requires_grad:
            # Jacobian-vector product for softmax
            g = out.grad
            dot = (g * s).sum(axis=dim, keepdims=True)
            x._accumulate_grad(s * (g - dot))

    out._backward = _backward
    return out


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    shifted = x.data - x.data.max(axis=dim, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=dim, keepdims=True))
    out_data = shifted - log_sum_exp
    out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op="log_softmax")

    def _backward():
        if x.requires_grad:
            s = np.exp(out_data)
            x._accumulate_grad(out.grad - s * out.grad.sum(axis=dim, keepdims=True))

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, targets: Tensor, reduction: str = "mean") -> Tensor:
    """Cross entropy loss from raw logits (combines log_softmax + nll_loss)."""
    batch_size = logits.shape[0]
    num_classes = logits.shape[-1]

    # Stable log-softmax
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp

    # Targets as integer indices
    tgt = targets.data.astype(int).flatten()
    # NLL loss
    losses = -log_probs[np.arange(batch_size), tgt]

    if reduction == "mean":
        loss_val = losses.mean()
    elif reduction == "sum":
        loss_val = losses.sum()
    else:
        loss_val = losses

    out = Tensor(loss_val, requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _backward():
        if logits.requires_grad:
            probs = np.exp(log_probs)
            grad = probs.copy()
            grad[np.arange(batch_size), tgt] -= 1.0
            if reduction == "mean":
                grad /= batch_size
            g = out.grad if np.isscalar(out.grad) or out.grad.ndim == 0 else out.grad
            logits._accumulate_grad(grad * float(g))

    out._backward = _backward
    return out


def mse_loss(pred: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    diff = pred - target
    sq = diff ** 2
    if reduction == "mean":
        return sq.mean()
    elif reduction == "sum":
        return sq.sum()
    return sq


def binary_cross_entropy(pred: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Binary cross entropy (pred should be after sigmoid)."""
    eps = 1e-12
    loss = -(target * (pred + eps).log() + (1.0 - target) * (1.0 - pred + eps).log())
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def huber_loss(pred: Tensor, target: Tensor, delta: float = 1.0, reduction: str = "mean") -> Tensor:
    diff = pred - target
    abs_diff_data = np.abs(diff.data)
    quadratic = np.minimum(abs_diff_data, delta)
    linear = abs_diff_data - quadratic
    loss_data = 0.5 * quadratic ** 2 + delta * linear
    loss = Tensor(loss_data, requires_grad=pred.requires_grad, _children=(pred, target), _op="huber")

    def _backward():
        if pred.requires_grad:
            g = diff.data.copy()
            mask = abs_diff_data > delta
            g[mask] = delta * np.sign(diff.data[mask])
            if reduction == "mean":
                g /= pred.data.size
            elif reduction == "sum":
                pass
            pred._accumulate_grad(g * (out.grad if 'out' in dir() else 1.0))

    # Re-reduce
    if reduction == "mean":
        out = Tensor(loss_data.mean(), requires_grad=pred.requires_grad, _children=(pred,), _op="huber")
    elif reduction == "sum":
        out = Tensor(loss_data.sum(), requires_grad=pred.requires_grad, _children=(pred,), _op="huber")
    else:
        out = loss

    def _backward2():
        if pred.requires_grad:
            g = diff.data.copy()
            mask = abs_diff_data > delta
            g[mask] = delta * np.sign(diff.data[mask])
            if reduction == "mean":
                g /= pred.data.size
            pred._accumulate_grad(g * float(np.sum(out.grad) if isinstance(out.grad, np.ndarray) else out.grad))

    out._backward = _backward2
    return out


def dropout(x: Tensor, p: float = 0.5, training: bool = True) -> Tensor:
    if not training or p == 0.0:
        return x
    mask = (np.random.rand(*x.shape) > p).astype(np.float64) / (1.0 - p)
    out = Tensor(x.data * mask, requires_grad=x.requires_grad, _children=(x,), _op="dropout")

    def _backward():
        if x.requires_grad:
            x._accumulate_grad(out.grad * mask)

    out._backward = _backward
    return out


def relu(x: Tensor) -> Tensor:
    return x.relu()


def gelu(x: Tensor) -> Tensor:
    return x.gelu()


def sigmoid(x: Tensor) -> Tensor:
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    return x.tanh()


def embedding(weight: Tensor, indices: Tensor) -> Tensor:
    """Lookup embedding vectors by integer indices."""
    idx = indices.data.astype(int)
    out = Tensor(weight.data[idx], requires_grad=weight.requires_grad, _children=(weight,), _op="embedding")

    def _backward():
        if weight.requires_grad:
            g = np.zeros_like(weight.data)
            np.add.at(g, idx, out.grad)
            weight._accumulate_grad(g)

    out._backward = _backward
    return out
