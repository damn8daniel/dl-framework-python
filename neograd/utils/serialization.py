"""Model serialization: save/load weights."""

import pickle
from collections import OrderedDict
from typing import Union
from pathlib import Path


def save(state_dict: OrderedDict, path: Union[str, Path]):
    """Save a state dict to a file."""
    path = Path(path)
    with open(path, "wb") as f:
        pickle.dump({k: v.copy() for k, v in state_dict.items()}, f)


def load(path: Union[str, Path]) -> OrderedDict:
    """Load a state dict from a file."""
    path = Path(path)
    with open(path, "rb") as f:
        return pickle.load(f)
