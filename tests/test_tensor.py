import numpy as np
import pytest
from native_engine import Tensor


def test_shape_and_tolist():
    t = Tensor([[1, 2, 3], [4, 5, 6]])
    assert t.shape == (2, 3)
    assert t.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_scalar():
    t = Tensor(3.5)
    assert t.shape == () and t.item() == 3.5


def test_broadcast_add():
    a = Tensor([[1], [2]])
    b = Tensor([10, 20, 30])
    assert (a + b).tolist() == [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]


def test_broadcast_gradient():
    a = Tensor([[1], [2]], requires_grad=True)
    b = Tensor([10, 20, 30], requires_grad=True)
    (a * b).sum().backward()
    assert a.grad.tolist() == [[60.0], [60.0]]
    assert b.grad.tolist() == [3.0, 3.0, 3.0]


def test_matmul_forward():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])
    out = a @ b
    assert out.tolist() == [[19.0, 22.0], [43.0, 50.0]]


def test_matmul_gradient():
    a = Tensor([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor([[5, 6], [7, 8]], requires_grad=True)
    (a @ b).sum().backward()
    assert a.grad.tolist() == [[11.0, 15.0], [11.0, 15.0]]
    assert b.grad.tolist() == [[4.0, 4.0], [6.0, 6.0]]


def test_numeric_gradient_mul():
    x = Tensor([1.5, -2.0, 3.0], requires_grad=True)
    y = Tensor([0.5, 4.0, -1.0], requires_grad=True)
    (x * y).sum().backward()
    assert x.grad.tolist() == y.tolist()
    assert y.grad.tolist() == x.tolist()


def test_chain_rule():
    x = Tensor(2.0, requires_grad=True)
    y = x * x + x * 3.0
    y.backward()
    assert y.item() == 10.0
    assert x.grad.item() == 7.0


def test_sum_mean():
    x = Tensor([[1, 2], [3, 4]], requires_grad=True)
    assert x.sum().item() == 10.0
    assert x.sum(axis=0).tolist() == [4.0, 6.0]
    assert x.sum(axis=1).tolist() == [3.0, 7.0]
    m = x.mean()
    m.backward()
    assert m.item() == 2.5
    assert x.grad.tolist() == [[0.25, 0.25], [0.25, 0.25]]


def test_relu():
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    y = x.relu()
    assert y.tolist() == [0.0, 0.0, 2.0]
    y.sum().backward()
    assert x.grad.tolist() == [0.0, 0.0, 1.0]


def test_reshape_transpose():
    x = Tensor([[1, 2, 3], [4, 5, 6]])
    assert x.reshape((3, 2)).tolist() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert x.T.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]


def test_matmul_numpy_reference():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 4)); b = rng.normal(size=(4, 2))
    out = Tensor(a.tolist()) @ Tensor(b.tolist())
    assert np.allclose(out.tolist(), a @ b, atol=1e-12)


def test_numeric_gradient_matmul():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[0.5, -1.0], [2.0, 3.0]], requires_grad=True)
    (a @ b).sum().backward()
    eps = 1e-6
    for idx in [(0, 0), (1, 1)]:
        orig = a.data[idx[0]*2+idx[1]]
        def loss(v):
            a.data[idx[0]*2+idx[1]] = v
            return (a @ b).sum().item()
        num = (loss(orig+eps) - loss(orig-eps)) / (2*eps)
        a.data[idx[0]*2+idx[1]] = orig
        assert abs(a.grad.data[idx[0]*2+idx[1]] - num) < 1e-5


def test_unsupported_shape():
    with pytest.raises(ValueError):
        _ = Tensor([[1, 2], [3, 4], [5, 6]]) + Tensor([[1, 2], [3, 4]])
