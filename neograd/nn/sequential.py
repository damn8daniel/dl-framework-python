"""Sequential container module."""

from .module import Module
from ..tensor import Tensor
from typing import List, Union


class Sequential(Module):
    """A sequential container that passes input through layers in order.

    Example:
        model = Sequential(
            Linear(784, 128),
            ReLU(),
            Linear(128, 10),
        )
    """

    def __init__(self, *layers: Module):
        super().__init__()
        for i, layer in enumerate(layers):
            self._modules[str(i)] = layer
            self.__dict__[str(i)] = layer

    def forward(self, x: Tensor) -> Tensor:
        for module in self._modules.values():
            x = module(x)
        return x

    def add_module(self, name: str, module: Module):
        self._modules[name] = module
        self.__dict__[name] = module

    def append(self, module: Module) -> "Sequential":
        idx = str(len(self._modules))
        self._modules[idx] = module
        self.__dict__[idx] = module
        return self

    def __getitem__(self, idx: Union[int, slice]):
        if isinstance(idx, slice):
            modules = list(self._modules.values())[idx]
            return Sequential(*modules)
        return list(self._modules.values())[idx]

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())
