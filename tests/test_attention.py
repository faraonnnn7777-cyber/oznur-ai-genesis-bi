import math
import numpy as np
import pytest
from native_engine import Tensor, MultiHeadAttention, concat_cols


def np_mha(x, Wq, Wk, Wv, Wo, H, causal=True):
    T, D = x.shape
    Dh = D // H
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    outs = []
    for h in range(H):
        sl = slice(h * Dh, (h + 1) * Dh)
        s = q[:, sl] @ k[:, sl].T / math.sqrt(Dh)
        if causal:
            s = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, s)
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s); a /= a.sum(-1, keepdims=True)
        outs.append(a @ v[:, sl])
    return np.concatenate(outs, -1) @ Wo


def to_np(m):
    return [np.array(t.tolist()) for t in (m.Wq, m.Wk, m.Wv, m.Wo)]


def test_slice_and_concat_roundtrip():
    x = Tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    a, b = x.slice_cols(0, 2), x.slice_cols(2, 4)
    assert concat_cols([a, b]).tolist() == x.tolist()


def test_slice_gradient():
    x = Tensor([[1, 2, 3, 4], [5, 6, 7, 8]], requires_grad=True)
    x.slice_cols(1, 3).sum().backward()
    assert x.grad.tolist() == [[0, 1, 1, 0], [0, 1, 1, 0]]


def test_concat_gradient():
    a = Tensor([[1.0, 2.0]], requires_grad=True)
    b = Tensor([[3.0]], requires_grad=True)
    (concat_cols([a, b]) * Tensor([[1.0, 2.0, 3.0]])).sum().backward()
    assert a.grad.tolist() == [[1.0, 2.0]] and b.grad.tolist() == [[3.0]]


def test_output_shape_and_param_count():
    m = MultiHeadAttention(8, 2)
    out = m(Tensor(np.random.default_rng(0).normal(size=(5, 8)).tolist()))
    assert out.shape == (5, 8)
    assert m.parameter_count() == 4 * 8 * 8


def test_matches_numpy_reference_causal():
    m = MultiHeadAttention(8, 2, seed=1)
    x = np.random.default_rng(1).normal(size=(5, 8))
    got = np.array(m(Tensor(x.tolist())).tolist())
    ref = np_mha(x, *to_np(m), H=2)
    assert np.allclose(got, ref, atol=1e-10)


def test_matches_numpy_reference_non_causal():
    m = MultiHeadAttention(8, 4, seed=2)
    x = np.random.default_rng(2).normal(size=(4, 8))
    got = np.array(m(Tensor(x.tolist()), causal=False).tolist())
    ref = np_mha(x, *to_np(m), H=4, causal=False)
    assert np.allclose(got, ref, atol=1e-10)


def test_causality_future_does_not_leak():
    m = MultiHeadAttention(8, 2, seed=3)
    x = np.random.default_rng(3).normal(size=(5, 8))
    y = x.copy(); y[4] += 5.0
    a = np.array(m(Tensor(x.tolist())).tolist())
    b = np.array(m(Tensor(y.tolist())).tolist())
    assert np.allclose(a[:4], b[:4], atol=1e-12)
    assert not np.allclose(a[4], b[4])


def test_attention_rows_sum_to_one_and_are_lower_triangular():
    m = MultiHeadAttention(8, 2, seed=4)
    m(Tensor(np.random.default_rng(4).normal(size=(5, 8)).tolist()))
    assert len(m.last_attention) == 2
    for att in m.last_attention:
        A = np.array(att.tolist())
        assert np.allclose(A.sum(-1), 1.0)
        assert np.allclose(np.triu(A, 1), 0.0, atol=1e-12)


def test_gradient_wq_and_x_numeric():
    m = MultiHeadAttention(4, 2, seed=5)
    x_np = np.random.default_rng(5).normal(size=(3, 4))
    w = np.random.default_rng(6).normal(size=(3, 4))
    x = Tensor(x_np.tolist(), requires_grad=True)
    (m(x) * Tensor(w.tolist())).sum().backward()
    Wq, Wk, Wv, Wo = to_np(m)
    eps = 1e-6

    def loss(xv, Wqv):
        return (np_mha(xv, Wqv, Wk, Wv, Wo, 2) * w).sum()

    for (i, j) in [(0, 1), (2, 3)]:
        Wp = Wq.copy(); Wp[i, j] += eps
        Wm = Wq.copy(); Wm[i, j] -= eps
        num = (loss(x_np, Wp) - loss(x_np, Wm)) / (2 * eps)
        assert abs(m.Wq.grad.tolist()[i][j] - num) < 1e-6
    for (i, j) in [(0, 0), (1, 2), (2, 3)]:
        xp = x_np.copy(); xp[i, j] += eps
        xm = x_np.copy(); xm[i, j] -= eps
        num = (loss(xp, Wq) - loss(xm, Wq)) / (2 * eps)
        assert abs(x.grad.tolist()[i][j] - num) < 1e-6


def test_invalid_configuration_and_input():
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 4)
    with pytest.raises(ValueError):
        MultiHeadAttention(8, 2)(Tensor([[1.0] * 6]))
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0]]).slice_cols(1, 5)
