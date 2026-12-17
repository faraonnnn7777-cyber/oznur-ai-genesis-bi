import numpy as np
import pytest
from genesis_model import GenesisBI, rmsnorm_forward, rope_tables, rope_forward, rope_backward


def test_target_parameter_count():
    m = GenesisBI()
    assert m.parameter_count() == 1_901_696


def test_forward_shape():
    m = GenesisBI(vocab_size=64, d_model=16, n_heads=2, n_layers=1, ff_dim=32, max_seq=8)
    ids = np.array([[2, 4, 5, 3]])
    logits, _, _ = m.forward(ids)
    assert logits.shape == (1, 4, 64)


def test_rmsnorm_normalizes():
    x = np.array([[3.0, 4.0]])
    y, _ = rmsnorm_forward(x, np.ones(2))
    assert np.allclose(np.mean(y * y), 1.0, atol=1e-5)


def test_rope_inverse():
    cos, sin = rope_tables(4, 8)
    x = np.random.default_rng(1).normal(size=(2, 2, 4, 8))
    assert np.allclose(rope_backward(rope_forward(x, cos, sin), cos, sin), x)


def test_causal_independence():
    m = GenesisBI(vocab_size=64, d_model=16, n_heads=2, n_layers=1, ff_dim=32, max_seq=8, seed=3)
    a = np.array([[2, 4, 5, 3]])
    b = np.array([[2, 4, 5, 9]])
    la, _, _ = m.forward(a)
    lb, _, _ = m.forward(b)
    assert np.allclose(la[0, :3], lb[0, :3], atol=1e-9)


def test_gradient_matches_numeric():
    m = GenesisBI(vocab_size=32, d_model=16, n_heads=2, n_layers=1, ff_dim=32, max_seq=8, seed=1, dtype=np.float64)
    ids = np.array([[2, 5, 6, 3]])
    tgt = np.array([[5, 6, 3, -100]])
    _, cache, _ = m.forward(ids, tgt)
    g = m.backward(cache)
    eps = 1e-5
    key, idx = "l0_Wg", (2, 3)
    orig = m.p[key][idx]
    m.p[key][idx] = orig + eps; lp = m.forward(ids, tgt)[2]
    m.p[key][idx] = orig - eps; lm = m.forward(ids, tgt)[2]
    m.p[key][idx] = orig
    assert abs(g[key][idx] - (lp - lm) / (2 * eps)) < 1e-6


def test_save_load(tmp_path):
    m = GenesisBI(vocab_size=64, d_model=16, n_heads=2, n_layers=1, ff_dim=32, max_seq=8)
    p = tmp_path / "m.npz"
    m.save(str(p), {"model": "test"})
    m2 = GenesisBI.load(str(p), vocab_size=64, d_model=16, n_heads=2, n_layers=1, ff_dim=32, max_seq=8)
    ids = np.array([[2, 4, 5, 3]])
    assert np.allclose(m.forward(ids)[0], m2.forward(ids)[0])
