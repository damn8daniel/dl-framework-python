"""
Computation graph engine for reverse-mode automatic differentiation.
"""

import numpy as np
from typing import Optional


class ComputationGraph:
    """Manages the computation graph for automatic differentiation.

    Tracks operations and their dependencies for backpropagation.
    """

    def __init__(self):
        self.nodes = []

    def add_node(self, tensor):
        self.nodes.append(tensor)

    def clear(self):
        self.nodes.clear()

    def topological_sort(self, root):
        """Build topological ordering of the computation graph."""
        topo = []
        visited = set()

        def _visit(node):
            if id(node) in visited:
                return
            visited.add(id(node))
            if node._grad_fn is not None:
                for parent in node._grad_fn.parents:
                    _visit(parent)
            topo.append(node)

        _visit(root)
        return topo


class _NoGradContext:
    """Context manager that disables gradient computation."""

    _enabled = False

    def __enter__(self):
        _NoGradContext._enabled = True
        return self

    def __exit__(self, *args):
        _NoGradContext._enabled = False


def no_grad():
    """Context manager to disable gradient computation.

    Usage:
        with no_grad():
            y = model(x)
    """
    return _NoGradContext()


def is_grad_enabled() -> bool:
    return not _NoGradContext._enabled
