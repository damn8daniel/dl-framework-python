"""Module base class and Sequential container."""

from __future__ import annotations

import numpy as np
from typing import Iterator, Tuple, List, Optional
from collections import OrderedDict

from neograd.tensor import Tensor


class Parameter(Tensor):
    """A tensor that is automatically registered as a module parameter."""

    def __init__(self, data, requires_grad: bool = True):
        if isinstance(data, Tensor):
            super().__init__(data.data, requires_grad=requires_grad)
        else:
            super().__init__(data, requires_grad=requires_grad)

    def __repr__(self) -> str:
        return f"Parameter({self.shape})"


class Module:
    """Base class for all neural network modules."""

    _training: bool = True

    def __init__(self):
        self._modules: OrderedDict[str, Module] = OrderedDict()
        self._parameters: OrderedDict[str, Parameter] = OrderedDict()

    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def __setattr__(self, name: str, value):
        if isinstance(value, Parameter):
            self.__dict__[name] = value
            if hasattr(self, '_parameters'):
                self._parameters[name] = value
        elif isinstance(value, Module):
            self.__dict__[name] = value
            if hasattr(self, '_modules'):
                self._modules[name] = value
        else:
            self.__dict__[name] = value

    def parameters(self) -> List[Parameter]:
        """Return all parameters in this module and submodules."""
        params = []
        seen = set()
        for p in self._parameters.values():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        for m in self._modules.values():
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Parameter]]:
        result = []
        for name, p in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            result.append((full_name, p))
        for name, m in self._modules.items():
            full_name = f"{prefix}.{name}" if prefix else name
            result.extend(m.named_parameters(full_name))
        return result

    def children(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def modules(self) -> Iterator[Module]:
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def train(self, mode: bool = True) -> "Module":
        self._training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    @property
    def training(self) -> bool:
        return self._training

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> OrderedDict:
        state = OrderedDict()
        for name, p in self.named_parameters():
            state[name] = p.data.copy()
        return state

    def load_state_dict(self, state_dict: OrderedDict):
        params = dict(self.named_parameters())
        for name, data in state_dict.items():
            if name in params:
                params[name].data = data.copy()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        lines = [f"{self.__class__.__name__}("]
        for name, m in self._modules.items():
            mod_str = repr(m).replace("\n", "\n  ")
            lines.append(f"  ({name}): {mod_str}")
        lines.append(")")
        return "\n".join(lines)


class Sequential(Module):
    """Sequential container that chains modules."""

    def __init__(self, *modules):
        super().__init__()
        for idx, module in enumerate(modules):
            self._modules[str(idx)] = module
            self.__dict__[str(idx)] = module

    def forward(self, x: Tensor) -> Tensor:
        for module in self._modules.values():
            x = module(x)
        return x

    def __getitem__(self, idx: int) -> Module:
        return list(self._modules.values())[idx]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())
