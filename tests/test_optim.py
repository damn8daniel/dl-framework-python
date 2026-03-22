"""Tests for optimizers and schedulers."""

import numpy as np
import pytest
import sys
sys.path.insert(0, "/Users/damn8daniel/dl-framework-python")

from neograd.tensor import Tensor
from neograd.nn.module import Parameter
from neograd.nn.layers import Linear
from neograd.optim.optimizers import SGD, Adam, AdamW, RMSprop
from neograd.optim.schedulers import StepLR, CosineAnnealingLR, ReduceLROnPlateau


def _make_simple_problem():
    """Create x^2 minimization problem."""
    p = Parameter(np.array([5.0]))
    return p


class TestSGD:
    def test_step(self):
        p = _make_simple_problem()
        opt = SGD([p], lr=0.1)
        for _ in range(100):
            loss = p ** 2
            p.grad = None
            loss.backward()
            opt.step()
        assert abs(p.data[0]) < 0.01

    def test_momentum(self):
        p = _make_simple_problem()
        opt = SGD([p], lr=0.01, momentum=0.9)
        for _ in range(100):
            loss = p ** 2
            p.grad = None
            loss.backward()
            opt.step()
        assert abs(p.data[0]) < 0.1


class TestAdam:
    def test_step(self):
        p = Parameter(np.array([5.0]))
        opt = Adam([p], lr=0.1)
        for _ in range(200):
            loss = p ** 2
            p.grad = None
            loss.backward()
            opt.step()
        assert abs(p.data[0]) < 0.1


class TestAdamW:
    def test_step(self):
        p = Parameter(np.array([5.0]))
        opt = AdamW([p], lr=0.1, weight_decay=0.01)
        for _ in range(200):
            loss = p ** 2
            p.grad = None
            loss.backward()
            opt.step()
        assert abs(p.data[0]) < 0.1


class TestRMSprop:
    def test_step(self):
        p = Parameter(np.array([5.0]))
        opt = RMSprop([p], lr=0.1)
        for _ in range(500):
            loss = p ** 2
            p.grad = None
            loss.backward()
            opt.step()
        assert abs(p.data[0]) < 0.5


class TestSchedulers:
    def test_step_lr(self):
        p = Parameter(np.array([1.0]))
        opt = SGD([p], lr=0.1)
        sched = StepLR(opt, step_size=10, gamma=0.5)
        for _ in range(30):
            sched.step()
        # After 30 steps: last_epoch=29, 29 // 10 = 2, lr = 0.1 * 0.5^2 = 0.025
        assert abs(opt.lr - 0.025) < 1e-8

    def test_cosine_annealing(self):
        p = Parameter(np.array([1.0]))
        opt = SGD([p], lr=0.1)
        sched = CosineAnnealingLR(opt, T_max=100)
        for _ in range(50):
            sched.step()
        # At T_max/2, lr should be ~half of base_lr
        assert 0.04 < opt.lr < 0.06

    def test_reduce_on_plateau(self):
        p = Parameter(np.array([1.0]))
        opt = SGD([p], lr=0.1)
        sched = ReduceLROnPlateau(opt, patience=2, factor=0.5)
        for _ in range(5):
            sched.step(1.0)  # No improvement
        assert opt.lr < 0.1
