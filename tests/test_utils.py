"""Tests for utilities."""

import numpy as np
import tempfile
import sys
sys.path.insert(0, "/Users/damn8daniel/dl-framework-python")

from neograd.nn.module import Parameter, Sequential
from neograd.nn.layers import Linear, ReLU
from neograd.utils.serialization import save, load
from neograd.utils.init import xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal
from neograd.utils.regularization import clip_grad_norm, clip_grad_value


class TestSerialization:
    def test_save_load(self):
        model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
        sd = model.state_dict()

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
        save(sd, path)
        loaded = load(path)

        for key in sd:
            assert np.allclose(sd[key], loaded[key])


class TestInit:
    def test_xavier_uniform(self):
        p = Parameter(np.zeros((10, 20)))
        xavier_uniform(p)
        assert p.data.std() > 0

    def test_xavier_normal(self):
        p = Parameter(np.zeros((10, 20)))
        xavier_normal(p)
        assert p.data.std() > 0

    def test_kaiming_uniform(self):
        p = Parameter(np.zeros((10, 20)))
        kaiming_uniform(p)
        assert p.data.std() > 0

    def test_kaiming_normal(self):
        p = Parameter(np.zeros((10, 20)))
        kaiming_normal(p)
        assert p.data.std() > 0


class TestGradClipping:
    def test_clip_grad_norm(self):
        p = Parameter(np.ones((10,)))
        p.grad = np.ones((10,)) * 10.0
        norm = clip_grad_norm([p], max_norm=1.0)
        assert norm > 1.0
        new_norm = float(np.sqrt(np.sum(p.grad ** 2)))
        assert new_norm <= 1.0 + 1e-6

    def test_clip_grad_value(self):
        p = Parameter(np.ones((10,)))
        p.grad = np.array([5.0, -5.0, 0.5, -0.5, 10.0, -10.0, 0.0, 1.0, -1.0, 2.0])
        clip_grad_value([p], clip_value=1.0)
        assert np.all(p.grad <= 1.0)
        assert np.all(p.grad >= -1.0)
