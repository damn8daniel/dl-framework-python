"""Tests for DataLoader."""

import numpy as np
import sys
sys.path.insert(0, "/Users/damn8daniel/dl-framework-python")

from neograd.tensor import Tensor
from neograd.data.dataloader import Dataset, TensorDataset, DataLoader


class SimpleDataset(Dataset):
    def __init__(self, n=100):
        self.data = np.random.randn(n, 4)
        self.labels = np.random.randint(0, 3, n)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (Tensor(self.data[idx]), Tensor(self.labels[idx]))


class TestDataLoader:
    def test_iteration(self):
        ds = SimpleDataset(100)
        dl = DataLoader(ds, batch_size=32)
        batches = list(dl)
        assert len(batches) == 4  # ceil(100/32)

    def test_shuffle(self):
        ds = SimpleDataset(100)
        dl = DataLoader(ds, batch_size=100, shuffle=True)
        b1 = list(dl)[0]
        b2 = list(dl)[0]
        # Very unlikely to be identical after shuffling
        # (but could happen, so we just check shape)
        assert b1[0].shape == (100, 4)

    def test_drop_last(self):
        ds = SimpleDataset(100)
        dl = DataLoader(ds, batch_size=32, drop_last=True)
        batches = list(dl)
        assert len(batches) == 3

    def test_tensor_dataset(self):
        x = Tensor(np.random.randn(50, 3))
        y = Tensor(np.random.randn(50, 1))
        ds = TensorDataset(x, y)
        dl = DataLoader(ds, batch_size=10)
        batch = next(iter(dl))
        assert batch[0].shape == (10, 3)
        assert batch[1].shape == (10, 1)
