"""Tests for Tensor operations and autograd."""

import numpy as np
import pytest
import sys
sys.path.insert(0, "/Users/damn8daniel/dl-framework-python")

from neograd.tensor import Tensor, zeros, ones, randn, cat, stack


class TestTensorOps:
    def test_creation(self):
        t = Tensor([1.0, 2.0, 3.0])
        assert t.shape == (3,)
        assert t.ndim == 1

    def test_add(self):
        a = Tensor([1.0, 2.0], requires_grad=True)
        b = Tensor([3.0, 4.0], requires_grad=True)
        c = a + b
        assert np.allclose(c.data, [4.0, 6.0])

    def test_mul(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0], requires_grad=True)
        c = a * b
        assert np.allclose(c.data, [8.0, 15.0])

    def test_matmul(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
        c = a @ b
        expected = np.array([[1, 2], [3, 4]]) @ np.array([[5, 6], [7, 8]])
        assert np.allclose(c.data, expected)

    def test_sum(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        s = a.sum()
        assert np.allclose(s.data, 10.0)

    def test_mean(self):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        m = a.mean()
        assert np.allclose(m.data, 2.5)

    def test_broadcast_add(self):
        a = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        b = Tensor([[10.0], [20.0]], requires_grad=True)
        c = a + b
        assert c.shape == (2, 3)

    def test_reshape(self):
        a = Tensor(np.arange(6.0), requires_grad=True)
        b = a.reshape(2, 3)
        assert b.shape == (2, 3)

    def test_transpose(self):
        a = Tensor(np.ones((2, 3)), requires_grad=True)
        b = a.T
        assert b.shape == (3, 2)

    def test_cat(self):
        a = Tensor([[1.0, 2.0]], requires_grad=True)
        b = Tensor([[3.0, 4.0]], requires_grad=True)
        c = cat([a, b], dim=0)
        assert c.shape == (2, 2)

    def test_stack(self):
        a = Tensor([1.0, 2.0])
        b = Tensor([3.0, 4.0])
        c = stack([a, b], dim=0)
        assert c.shape == (2, 2)


class TestAutograd:
    def test_add_backward(self):
        a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0, 6.0], requires_grad=True)
        c = (a + b).sum()
        c.backward()
        assert np.allclose(a.grad, [1.0, 1.0, 1.0])
        assert np.allclose(b.grad, [1.0, 1.0, 1.0])

    def test_mul_backward(self):
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0], requires_grad=True)
        c = (a * b).sum()
        c.backward()
        assert np.allclose(a.grad, [4.0, 5.0])
        assert np.allclose(b.grad, [2.0, 3.0])

    def test_matmul_backward(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(4, 5), requires_grad=True)
        c = (a @ b).sum()
        c.backward()
        assert a.grad.shape == (3, 4)
        assert b.grad.shape == (4, 5)

    def test_chain_rule(self):
        x = Tensor([2.0], requires_grad=True)
        y = x * x * x  # x^3
        y.backward()
        # dy/dx = 3x^2 = 12
        assert np.allclose(x.grad, [12.0])

    def test_relu_backward(self):
        x = Tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
        y = x.relu().sum()
        y.backward()
        assert np.allclose(x.grad, [0.0, 0.0, 1.0, 1.0])

    def test_sigmoid_backward(self):
        x = Tensor([0.0], requires_grad=True)
        y = x.sigmoid()
        y.backward()
        # sigmoid'(0) = 0.25
        assert np.allclose(x.grad, [0.25])

    def test_exp_backward(self):
        x = Tensor([1.0], requires_grad=True)
        y = x.exp()
        y.backward()
        assert np.allclose(x.grad, [np.e])

    def test_log_backward(self):
        x = Tensor([1.0], requires_grad=True)
        y = x.log()
        y.backward()
        assert np.allclose(x.grad, [1.0], atol=1e-6)

    def test_broadcast_backward(self):
        a = Tensor(np.ones((3, 1)), requires_grad=True)
        b = Tensor(np.ones((1, 4)), requires_grad=True)
        c = (a * b).sum()
        c.backward()
        assert a.grad.shape == (3, 1)
        assert b.grad.shape == (1, 4)
        assert np.allclose(a.grad, np.full((3, 1), 4.0))
        assert np.allclose(b.grad, np.full((1, 4), 3.0))

    def test_div_backward(self):
        a = Tensor([6.0], requires_grad=True)
        b = Tensor([3.0], requires_grad=True)
        c = a / b
        c.backward()
        assert np.allclose(a.grad, [1.0 / 3.0])
        assert np.allclose(b.grad, [-6.0 / 9.0])

    def test_pow_backward(self):
        x = Tensor([3.0], requires_grad=True)
        y = x ** 2
        y.backward()
        assert np.allclose(x.grad, [6.0])

    def test_complex_graph(self):
        """Test a more complex computation graph."""
        x = Tensor(np.random.randn(5, 3), requires_grad=True)
        w = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(4), requires_grad=True)
        y = ((x @ w + b).relu()).sum()
        y.backward()
        assert x.grad.shape == (5, 3)
        assert w.grad.shape == (3, 4)
        assert b.grad.shape == (4,)
