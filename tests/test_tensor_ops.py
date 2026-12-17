import math
import numpy as np
import pytest
from native_engine import Tensor


def np_softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def np_rmsnorm(x, g, eps=1e-6):
    x = np.asarray(x, dtype=float)
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * np.asarray(g)


def test_softmax_matches_numpy_2d():
    x = np.random.default_rng(0).normal(size=(3, 5))
    out = Tensor(x.tolist()).softmax()
    assert np.allclose(out.tolist(), np_softmax(x), atol=1e-12)


def test_softmax_rows_sum_to_one():
    out = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 5.0]]).softmax()
    for row in out.tolist():
        assert abs(sum(row) - 1.0) < 1e-12


def test_softmax_1d():
    out = Tensor([1.0, 2.0, 3.0]).softmax()
    assert np.allclose(out.tolist(), np_softmax([1, 2, 3]))


def test_softmax_numerical_stability():
    out = Tensor([[1000.0, 1001.0, 1002.0]]).softmax()
    assert np.allclose(out.tolist(), np_softmax([[1000, 1001, 1002]]), atol=1e-12)
    assert all(math.isfinite(v) for v in out.data)


def test_softmax_gradient_numeric():
    x_np = np.random.default_rng(1).normal(size=(2, 4))
    w = np.random.default_rng(2).normal(size=(2, 4))
    x = Tensor(x_np.tolist(), requires_grad=True)
    (x.softmax() * Tensor(w.tolist())).sum().backward()
    eps = 1e-6
    for i in range(2):
        for j in range(4):
            xp = x_np.copy(); xp[i, j] += eps
            xm = x_np.copy(); xm[i, j] -= eps
            num = ((np_softmax(xp) * w).sum() - (np_softmax(xm) * w).sum()) / (2 * eps)
            assert abs(x.grad.tolist()[i][j] - num) < 1e-6


def test_rmsnorm_matches_numpy():
    x = np.random.default_rng(3).normal(size=(3, 6))
    g = np.random.default_rng(4).normal(size=6)
    out = Tensor(x.tolist()).rmsnorm(Tensor(g.tolist()))
    assert np.allclose(out.tolist(), np_rmsnorm(x, g), atol=1e-12)


def test_rmsnorm_unit_rms_with_ones():
    out = Tensor([[3.0, 4.0]]).rmsnorm(Tensor([1.0, 1.0]))
    rms = math.sqrt(sum(v * v for v in out.data) / 2)
    assert abs(rms - 1.0) < 1e-5


def test_rmsnorm_gradient_numeric_x_and_gamma():
    x_np = np.random.default_rng(5).normal(size=(2, 4))
    g_np = np.random.default_rng(6).normal(size=4)
    w = np.random.default_rng(7).normal(size=(2, 4))
    x = Tensor(x_np.tolist(), requires_grad=True)
    g = Tensor(g_np.tolist(), requires_grad=True)
    (x.rmsnorm(g) * Tensor(w.tolist())).sum().backward()
    eps = 1e-6

    def loss(xv, gv):
        return (np_rmsnorm(xv, gv) * w).sum()

    for i in range(2):
        for j in range(4):
            xp = x_np.copy(); xp[i, j] += eps
            xm = x_np.copy(); xm[i, j] -= eps
            num = (loss(xp, g_np) - loss(xm, g_np)) / (2 * eps)
            assert abs(x.grad.tolist()[i][j] - num) < 1e-6
    for j in range(4):
        gp = g_np.copy(); gp[j] += eps
        gm = g_np.copy(); gm[j] -= eps
        num = (loss(x_np, gp) - loss(x_np, gm)) / (2 * eps)
        assert abs(g.grad.tolist()[j] - num) < 1e-6


def test_rmsnorm_wrong_gamma_shape():
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0, 3.0]]).rmsnorm(Tensor([1.0, 1.0]))


def test_operators_reject_3d():
    t = Tensor([[[1.0, 2.0]]])
    with pytest.raises(ValueError):
        t.softmax()
