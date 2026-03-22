"""Dataset and DataLoader for batched data iteration."""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, List

from neograd.tensor import Tensor


class Dataset:
    """Base dataset class. Subclass and implement __len__ and __getitem__."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    """Dataset wrapping tensors."""

    def __init__(self, *tensors: Tensor):
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors), \
            "All tensors must have the same first dimension"
        self.tensors = tensors

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def __getitem__(self, index):
        return tuple(Tensor(t.data[index]) for t in self.tensors)


class DataLoader:
    """Iterable DataLoader with batching and shuffling."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        indices = np.arange(n)
        if self.shuffle:
            np.random.shuffle(indices)

        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            if end > n and self.drop_last:
                break
            batch_indices = indices[start:min(end, n)]

            # Collect batch
            items = [self.dataset[i] for i in batch_indices]

            if isinstance(items[0], tuple):
                # Multiple tensors per sample
                batch = []
                for j in range(len(items[0])):
                    data = np.stack([item[j].data if isinstance(item[j], Tensor) else np.array(item[j]) for item in items])
                    batch.append(Tensor(data))
                yield tuple(batch)
            else:
                data = np.stack([item.data if isinstance(item, Tensor) else np.array(item) for item in items])
                yield Tensor(data)
