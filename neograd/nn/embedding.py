"""Embedding layer for lookup tables."""

import numpy as np
from .module import Module, Parameter
from ..tensor import Tensor


class Embedding(Module):
    """A lookup table that stores embeddings of a fixed dictionary.

    Args:
        num_embeddings: size of the dictionary
        embedding_dim: size of each embedding vector
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim) * 0.01)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: LongTensor of indices

        Returns:
            Tensor of shape (*x.shape, embedding_dim)
        """
        indices = x.data.astype(int)
        out_data = self.weight.data[indices]
        out = Tensor(out_data, requires_grad=self.weight.requires_grad)

        if self.weight.requires_grad:
            from ..tensor import Function

            class EmbeddingBackward(Function):
                def __init__(self_fn, weight_param, idx):
                    super().__init__(weight_param)
                    self_fn.indices = idx
                    self_fn.num_embeddings = weight_param.data.shape[0]

                def backward(self_fn, grad):
                    dw = np.zeros((self_fn.num_embeddings, grad.shape[-1]))
                    idx_flat = self_fn.indices.flatten()
                    grad_flat = grad.reshape(-1, grad.shape[-1])
                    np.add.at(dw, idx_flat, grad_flat)
                    return (dw,)

            fn = EmbeddingBackward(self.weight, indices)
            out._grad_fn = fn
            out._is_leaf = False

        return out

    def __repr__(self):
        return f"Embedding({self.num_embeddings}, {self.embedding_dim})"
