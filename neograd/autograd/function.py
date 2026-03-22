"""
Base class for custom autograd functions.
"""

import numpy as np
from typing import Any, Tuple


class AutogradFunction:
    """Base class for implementing custom differentiable operations.

    Subclasses must implement forward() and backward() as static methods.

    Example:
        class MyReLU(AutogradFunction):
            @staticmethod
            def forward(ctx, input):
                ctx.save_for_backward(input)
                return np.maximum(input, 0)

            @staticmethod
            def backward(ctx, grad_output):
                input, = ctx.saved_tensors
                return grad_output * (input > 0)
    """

    class Context:
        """Stores information for backward pass."""

        def __init__(self):
            self.saved_tensors = []
            self.metadata = {}

        def save_for_backward(self, *tensors):
            self.saved_tensors = list(tensors)

    @staticmethod
    def forward(ctx: "AutogradFunction.Context", *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def backward(ctx: "AutogradFunction.Context", grad_output: np.ndarray):
        raise NotImplementedError

    @classmethod
    def apply(cls, *args, **kwargs):
        from ..tensor import Tensor, _ensure_tensor

        ctx = cls.Context()
        tensor_args = []
        np_args = []
        for a in args:
            if isinstance(a, Tensor):
                tensor_args.append(a)
                np_args.append(a.data)
            else:
                np_args.append(a)

        result_data = cls.forward(ctx, *np_args, **kwargs)
        requires_grad = any(t.requires_grad for t in tensor_args)
        result = Tensor(result_data, requires_grad=requires_grad)

        if requires_grad:
            from ..tensor import Function as TensorFunction

            class _Wrapper(TensorFunction):
                def backward(self_inner, grad):
                    grads = cls.backward(ctx, grad)
                    if not isinstance(grads, tuple):
                        grads = (grads,)
                    return grads

            wrapper = _Wrapper(*tensor_args)
            result._grad_fn = wrapper
            result._is_leaf = False

        return result
