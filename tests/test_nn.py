"""Tests for neural network layers and loss functions."""

import numpy as np
import pytest
import sys
sys.path.insert(0, "/Users/damn8daniel/dl-framework-python")

from neograd.tensor import Tensor
from neograd.nn.module import Module, Sequential, Parameter
from neograd.nn.layers import Linear, Conv2d, BatchNorm1d, BatchNorm2d, LayerNorm, Dropout, ReLU, Embedding, Flatten
from neograd.nn.loss import MSELoss, CrossEntropyLoss, BCELoss, HuberLoss
from neograd.nn import functional as F


class TestLinear:
    def test_forward(self):
        layer = Linear(4, 3)
        x = Tensor(np.random.randn(2, 4), requires_grad=True)
        y = layer(x)
        assert y.shape == (2, 3)

    def test_backward(self):
        layer = Linear(4, 3)
        x = Tensor(np.random.randn(2, 4), requires_grad=True)
        y = layer(x).sum()
        y.backward()
        assert x.grad is not None
        assert layer.weight.grad is not None

    def test_no_bias(self):
        layer = Linear(4, 3, bias=False)
        assert layer.bias is None
        x = Tensor(np.random.randn(2, 4))
        y = layer(x)
        assert y.shape == (2, 3)


class TestConv2d:
    def test_forward(self):
        conv = Conv2d(3, 16, kernel_size=3, padding=1)
        x = Tensor(np.random.randn(2, 3, 8, 8), requires_grad=True)
        y = conv(x)
        assert y.shape == (2, 16, 8, 8)

    def test_forward_no_pad(self):
        conv = Conv2d(1, 4, kernel_size=3)
        x = Tensor(np.random.randn(1, 1, 5, 5), requires_grad=True)
        y = conv(x)
        assert y.shape == (1, 4, 3, 3)

    def test_stride(self):
        conv = Conv2d(1, 4, kernel_size=3, stride=2, padding=1)
        x = Tensor(np.random.randn(1, 1, 8, 8))
        y = conv(x)
        assert y.shape == (1, 4, 4, 4)

    def test_backward(self):
        conv = Conv2d(1, 2, kernel_size=3, padding=1)
        x = Tensor(np.random.randn(1, 1, 4, 4), requires_grad=True)
        y = conv(x).sum()
        y.backward()
        assert x.grad is not None
        assert conv.weight.grad is not None


class TestBatchNorm:
    def test_batchnorm1d(self):
        bn = BatchNorm1d(4)
        x = Tensor(np.random.randn(8, 4), requires_grad=True)
        y = bn(x)
        assert y.shape == (8, 4)

    def test_batchnorm2d(self):
        bn = BatchNorm2d(3)
        x = Tensor(np.random.randn(4, 3, 8, 8), requires_grad=True)
        y = bn(x)
        assert y.shape == (4, 3, 8, 8)

    def test_eval_mode(self):
        bn = BatchNorm1d(4)
        x = Tensor(np.random.randn(8, 4))
        _ = bn(x)  # train forward to set running stats
        bn.eval()
        y = bn(x)
        assert y.shape == (8, 4)


class TestLayerNorm:
    def test_forward(self):
        ln = LayerNorm(4)
        x = Tensor(np.random.randn(2, 3, 4), requires_grad=True)
        y = ln(x)
        assert y.shape == (2, 3, 4)
        # Check roughly normalized
        y_np = y.data.reshape(-1, 4)
        assert np.allclose(y_np.mean(axis=-1), 0.0, atol=1e-5)


class TestEmbedding:
    def test_forward(self):
        emb = Embedding(100, 32)
        idx = Tensor(np.array([0, 5, 10, 99]))
        y = emb(idx)
        assert y.shape == (4, 32)

    def test_backward(self):
        emb = Embedding(10, 4)
        idx = Tensor(np.array([1, 3]))
        y = emb(idx).sum()
        y.backward()
        assert emb.weight.grad is not None


class TestLossFunctions:
    def test_mse(self):
        pred = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
        target = Tensor(np.array([1.5, 2.5, 3.5]))
        loss = MSELoss()(pred, target)
        assert loss.data.shape == ()
        assert np.allclose(loss.data, 0.25)

    def test_cross_entropy(self):
        logits = Tensor(np.array([[2.0, 1.0, 0.1]]), requires_grad=True)
        target = Tensor(np.array([0]))
        loss = CrossEntropyLoss()(logits, target)
        loss.backward()
        assert loss.data.shape == ()
        assert logits.grad is not None

    def test_bce(self):
        pred = Tensor(np.array([0.9, 0.1, 0.8]), requires_grad=True)
        target = Tensor(np.array([1.0, 0.0, 1.0]))
        loss = BCELoss()(pred, target)
        assert loss.data.shape == ()

    def test_huber(self):
        pred = Tensor(np.array([1.0, 5.0]), requires_grad=True)
        target = Tensor(np.array([1.5, 2.0]))
        loss = HuberLoss(delta=1.0)(pred, target)
        assert loss.data.shape == ()


class TestSoftmax:
    def test_softmax(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        y = F.softmax(x)
        assert np.allclose(y.data.sum(), 1.0)
        y.sum().backward()
        assert x.grad is not None


class TestSequential:
    def test_forward(self):
        model = Sequential(
            Linear(10, 20),
            ReLU(),
            Linear(20, 5),
        )
        x = Tensor(np.random.randn(4, 10))
        y = model(x)
        assert y.shape == (4, 5)

    def test_parameters(self):
        model = Sequential(
            Linear(10, 20),
            ReLU(),
            Linear(20, 5),
        )
        params = model.parameters()
        # 2 Linear layers * 2 (weight + bias) = 4
        assert len(params) == 4

    def test_state_dict(self):
        model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
        sd = model.state_dict()
        assert len(sd) > 0

    def test_num_parameters(self):
        model = Sequential(Linear(10, 20), Linear(20, 5))
        n = model.num_parameters()
        assert n == 10 * 20 + 20 + 20 * 5 + 5


class TestDropout:
    def test_train_mode(self):
        drop = Dropout(0.5)
        x = Tensor(np.ones((100, 100)))
        y = drop(x)
        # Some values should be zero
        assert np.any(y.data == 0.0)

    def test_eval_mode(self):
        drop = Dropout(0.5)
        drop.eval()
        x = Tensor(np.ones((10, 10)))
        y = drop(x)
        assert np.allclose(y.data, 1.0)


class TestFlatten:
    def test_flatten(self):
        x = Tensor(np.random.randn(2, 3, 4, 5))
        fl = Flatten()
        y = fl(x)
        assert y.shape == (2, 60)
