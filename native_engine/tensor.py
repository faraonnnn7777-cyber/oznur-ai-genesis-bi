"""Native Tensor + Autograd engine.

Saf Python ile tensor depolama, şekil yönetimi, yayınlama (broadcasting),
matris çarpımı, indirgeme ve ters yayılım uygular. NumPy çekirdek içinde
kullanılmaz; yalnızca testlerde referans doğrulama için kullanılır.
"""

from __future__ import annotations

import math


def _prod(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _infer_shape(data):
    if isinstance(data, list):
        if not data:
            return (0,)
        inner = _infer_shape(data[0])
        for row in data[1:]:
            if _infer_shape(row) != inner:
                raise ValueError("Düzensiz iç içe liste")
        return (len(data),) + inner
    return ()


def _flatten(data):
    if isinstance(data, list):
        out = []
        for x in data:
            out.extend(_flatten(x))
        return out
    return [float(data)]


def _unravel(index, shape):
    if not shape:
        return ()
    idx = []
    for s in reversed(shape):
        idx.append(index % s)
        index //= s
    return tuple(reversed(idx))


def _ravel(index, shape):
    if not shape:
        return 0
    flat = 0
    for i, s in zip(index, shape):
        flat = flat * s + i
    return flat


def _broadcast_shape(a, b):
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + tuple(a)
    pb = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(pa, pb):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise ValueError(f"Yayınlanamayan şekiller: {a} ve {b}")
    return tuple(out)


def _broadcast_to(t, shape):
    if t.shape == shape:
        return t
    if t.shape == ():
        return Tensor([t.data[0]] * _prod(shape), shape, t.requires_grad, (t,), "broadcast")
    out = [0.0] * _prod(shape)
    for i in range(len(out)):
        idx = _unravel(i, shape)
        offset = len(shape) - len(t.shape)
        src_idx = tuple(0 if dim == 1 else idx[j + offset] for j, dim in enumerate(t.shape))
        out[i] = t.data[_ravel(src_idx, t.shape)]
    return Tensor(out, shape, t.requires_grad, (t,), "broadcast")


def _unbroadcast(grad, shape):
    if grad.shape == shape:
        return grad
    out = [0.0] * _prod(shape)
    for i in range(_prod(grad.shape)):
        idx = _unravel(i, grad.shape)
        offset = len(grad.shape) - len(shape)
        src = tuple(0 if shape[j] == 1 else idx[j + offset] for j in range(len(shape)))
        out[_ravel(src, shape)] += grad.data[i]
    return Tensor(out, shape, False)


class Tensor:
    def __init__(self, data, shape=None, requires_grad=False, _children=(), _op=""):
        if shape is None:
            if isinstance(data, list):
                shape = _infer_shape(data)
            else:
                shape = ()
        self.shape = tuple(shape)
        if isinstance(data, Tensor):
            data = data.data
        flat = _flatten(data) if isinstance(data, list) else [float(data)]
        expected = _prod(self.shape)
        if len(flat) != expected:
            raise ValueError(f"Veri boyutu {len(flat)} != beklenen {expected}")
        self.data = flat
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    @property
    def ndim(self):
        return len(self.shape)

    def item(self):
        if self.shape != ():
            raise ValueError("Sadece skaler tensor")
        return self.data[0]

    def tolist(self):
        if not self.shape:
            return self.data[0]
        if len(self.shape) == 1:
            return list(self.data)
        rows = []
        step = _prod(self.shape[1:])
        for i in range(self.shape[0]):
            rows.append(Tensor(self.data[i*step:(i+1)*step], self.shape[1:]).tolist())
        return rows

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.tolist()}, grad={self.requires_grad})"

    def _binary(self, other, op):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_shape = _broadcast_shape(self.shape, other.shape)
        a = _broadcast_to(self, out_shape)
        b = _broadcast_to(other, out_shape)
        if op == "add":
            data = [x + y for x, y in zip(a.data, b.data)]
        elif op == "sub":
            data = [x - y for x, y in zip(a.data, b.data)]
        elif op == "mul":
            data = [x * y for x, y in zip(a.data, b.data)]
        elif op == "div":
            data = [x / y for x, y in zip(a.data, b.data)]
        else:
            raise ValueError(op)
        out = Tensor(data, out_shape, self.requires_grad or other.requires_grad, (self, other), op)

        def backward():
            g = out.grad
            if op == "add":
                ga, gb = g, g
            elif op == "sub":
                ga, gb = g, Tensor([-x for x in g.data], g.shape)
            elif op == "mul":
                ga = Tensor([gi * yi for gi, yi in zip(g.data, b.data)], out_shape)
                gb = Tensor([gi * xi for gi, xi in zip(g.data, a.data)], out_shape)
            else:
                ga = Tensor([gi / yi for gi, yi in zip(g.data, b.data)], out_shape)
                gb = Tensor([-gi * xi / (yi * yi) for gi, xi, yi in zip(g.data, a.data, b.data)], out_shape)
            if self.requires_grad:
                _accumulate(self, _unbroadcast(ga, self.shape))
            if other.requires_grad:
                _accumulate(other, _unbroadcast(gb, other.shape))
        out._backward = backward
        return out

    def __add__(self, other): return self._binary(other, "add")
    def __radd__(self, other): return self._binary(other, "add")
    def __sub__(self, other): return self._binary(other, "sub")
    def __rsub__(self, other): return Tensor(other)._binary(self, "sub")
    def __mul__(self, other): return self._binary(other, "mul")
    def __rmul__(self, other): return self._binary(other, "mul")
    def __truediv__(self, other): return self._binary(other, "div")
    def __rtruediv__(self, other): return Tensor(other)._binary(self, "div")
    def __neg__(self): return self * -1.0

    def matmul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        a, b = self, other
        if a.ndim == 2 and b.ndim == 2:
            m, n, p = a.shape[0], a.shape[1], b.shape[1]
            if a.shape[1] != b.shape[0]:
                raise ValueError("Matmul şekilleri uyumsuz")
            data = []
            for i in range(m):
                for j in range(p):
                    s = 0.0
                    for k in range(n):
                        s += a.data[i*n+k] * b.data[k*p+j]
                    data.append(s)
            out = Tensor(data, (m, p), a.requires_grad or b.requires_grad, (a, b), "matmul")
            def backward():
                g = out.grad
                ga = [0.0] * (m*n); gb = [0.0] * (n*p)
                for i in range(m):
                    for j in range(p):
                        gij = g.data[i*p+j]
                        for k in range(n):
                            ga[i*n+k] += gij * b.data[k*p+j]
                            gb[k*p+j] += gij * a.data[i*n+k]
                if a.requires_grad: _accumulate(a, Tensor(ga, (m,n)))
                if b.requires_grad: _accumulate(b, Tensor(gb, (n,p)))
            out._backward = backward
            return out
        if a.ndim == 2 and b.ndim == 1:
            return a.matmul(b.reshape((b.shape[0], 1))).reshape((a.shape[0],))
        if a.ndim == 1 and b.ndim == 2:
            return a.reshape((1, a.shape[0])).matmul(b).reshape((b.shape[1],))
        if a.ndim == 1 and b.ndim == 1:
            return (a.reshape((1, a.shape[0])).matmul(b.reshape((b.shape[0], 1)))).reshape(())
        raise ValueError("Desteklenmeyen matmul şekli")

    def __matmul__(self, other): return self.matmul(other)

    def transpose(self):
        if self.ndim != 2:
            raise ValueError("transpose sadece 2D")
        m, n = self.shape
        data = [self.data[i*n+j] for j in range(n) for i in range(m)]
        out = Tensor(data, (n, m), self.requires_grad, (self,), "transpose")
        def backward():
            _accumulate(self, out.grad.transpose())
        out._backward = backward
        return out

    @property
    def T(self): return self.transpose()

    def reshape(self, shape):
        if _prod(shape) != _prod(self.shape):
            raise ValueError("reshape boyutu uyuşmuyor")
        out = Tensor(list(self.data), shape, self.requires_grad, (self,), "reshape")
        def backward():
            _accumulate(self, out.grad.reshape(self.shape))
        out._backward = backward
        return out

    def sum(self, axis=None):
        if axis is None:
            out = Tensor(sum(self.data), (), self.requires_grad, (self,), "sum")
            def backward():
                _accumulate(self, Tensor([out.grad.item()] * len(self.data), self.shape))
            out._backward = backward
            return out
        if self.ndim == 1 and axis == 0:
            return self.sum()
        if self.ndim != 2:
            raise ValueError("sum ekseni 2D için")
        m, n = self.shape
        if axis == 0:
            data = [sum(self.data[i*n+j] for i in range(m)) for j in range(n)]
            out = Tensor(data, (n,), self.requires_grad, (self,), "sum0")
            def backward():
                g = out.grad
                _accumulate(self, Tensor([g.data[j] for i in range(m) for j in range(n)], (m,n)))
            out._backward = backward
            return out
        if axis == 1:
            data = [sum(self.data[i*n:(i+1)*n]) for i in range(m)]
            out = Tensor(data, (m,), self.requires_grad, (self,), "sum1")
            def backward():
                g = out.grad
                _accumulate(self, Tensor([g.data[i] for i in range(m) for j in range(n)], (m,n)))
            out._backward = backward
            return out
        raise ValueError("Geçersiz eksen")

    def mean(self):
        return self.sum() / float(len(self.data))

    def relu(self):
        data = [max(0.0, x) for x in self.data]
        out = Tensor(data, self.shape, self.requires_grad, (self,), "relu")
        def backward():
            _accumulate(self, Tensor([g if x > 0 else 0.0 for g, x in zip(out.grad.data, self.data)], self.shape))
        out._backward = backward
        return out

    def exp(self):
        data = [math.exp(x) for x in self.data]
        out = Tensor(data, self.shape, self.requires_grad, (self,), "exp")
        def backward():
            _accumulate(self, Tensor([g * y for g, y in zip(out.grad.data, data)], self.shape))
        out._backward = backward
        return out

    def log(self):
        data = [math.log(x) for x in self.data]
        out = Tensor(data, self.shape, self.requires_grad, (self,), "log")
        def backward():
            _accumulate(self, Tensor([g / x for g, x in zip(out.grad.data, self.data)], self.shape))
        out._backward = backward
        return out

    def _rows(self):
        if self.ndim == 1:
            return 1, self.shape[0]
        if self.ndim == 2:
            return self.shape[0], self.shape[1]
        raise ValueError("Bu operator 1D veya 2D tensor icin")

    def softmax(self):
        """Son eksen uzerinde sayisal olarak kararli softmax."""
        rows, cols = self._rows()
        data = []
        for r in range(rows):
            row = self.data[r*cols:(r+1)*cols]
            m = max(row)
            e = [math.exp(x - m) for x in row]
            z = sum(e)
            data.extend(v / z for v in e)
        out = Tensor(data, self.shape, self.requires_grad, (self,), "softmax")

        def backward():
            g = out.grad.data
            grad = []
            for r in range(rows):
                y = data[r*cols:(r+1)*cols]
                gr = g[r*cols:(r+1)*cols]
                dot = sum(a * b for a, b in zip(gr, y))
                grad.extend(yi * (gi - dot) for yi, gi in zip(y, gr))
            _accumulate(self, Tensor(grad, self.shape))
        out._backward = backward
        return out

    def rmsnorm(self, gamma, eps=1e-6):
        """y = x / sqrt(mean(x^2) + eps) * gamma, son eksen uzerinde."""
        gamma = gamma if isinstance(gamma, Tensor) else Tensor(gamma)
        rows, cols = self._rows()
        if gamma.shape != (cols,):
            raise ValueError(f"gamma sekli {(cols,)} olmali, gelen {gamma.shape}")
        inv = []
        data = []
        for r in range(rows):
            row = self.data[r*cols:(r+1)*cols]
            ms = sum(x * x for x in row) / cols
            iv = 1.0 / math.sqrt(ms + eps)
            inv.append(iv)
            data.extend(x * iv * gm for x, gm in zip(row, gamma.data))
        out = Tensor(data, self.shape, self.requires_grad or gamma.requires_grad,
                     (self, gamma), "rmsnorm")

        def backward():
            g = out.grad.data
            dx = []
            dgamma = [0.0] * cols
            for r in range(rows):
                xr = self.data[r*cols:(r+1)*cols]
                gr = g[r*cols:(r+1)*cols]
                iv = inv[r]
                s = sum(gi * gm * xi for gi, gm, xi in zip(gr, gamma.data, xr))
                for j in range(cols):
                    dgamma[j] += gr[j] * xr[j] * iv
                    dx.append(gr[j] * gamma.data[j] * iv - xr[j] * (iv ** 3) / cols * s)
            if self.requires_grad:
                _accumulate(self, Tensor(dx, self.shape))
            if gamma.requires_grad:
                _accumulate(gamma, Tensor(dgamma, gamma.shape))
        out._backward = backward
        return out

    def slice_cols(self, start, end):
        """2D tensorun [start:end) sutunlarini dilimler (autograd destekli)."""
        if self.ndim != 2:
            raise ValueError("slice_cols sadece 2D tensor icin")
        rows, cols = self.shape
        if not 0 <= start < end <= cols:
            raise ValueError(f"Gecersiz sutun araligi [{start}, {end}) / {cols}")
        width = end - start
        data = []
        for r in range(rows):
            data.extend(self.data[r*cols+start:r*cols+end])
        out = Tensor(data, (rows, width), self.requires_grad, (self,), "slice_cols")

        def backward():
            g = out.grad.data
            full = [0.0] * (rows * cols)
            for r in range(rows):
                for j in range(width):
                    full[r*cols+start+j] = g[r*width+j]
            _accumulate(self, Tensor(full, (rows, cols)))
        out._backward = backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if id(v) in visited: return
            visited.add(id(v))
            for child in v._prev:
                build(child)
            topo.append(v)
        build(self)
        for v in self._prev:
            if v.grad is None:
                v.grad = Tensor([0.0] * _prod(v.shape), v.shape)
        self.grad = Tensor([1.0], ())
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        self.grad = None


def concat_cols(tensors):
    """2D tensorleri sutun ekseninde birlestirir (autograd destekli)."""
    tensors = list(tensors)
    if not tensors:
        raise ValueError("Bos liste")
    rows = tensors[0].shape[0]
    for t in tensors:
        if t.ndim != 2 or t.shape[0] != rows:
            raise ValueError("concat_cols icin satir sayilari esit 2D tensor gerekli")
    widths = [t.shape[1] for t in tensors]
    total = sum(widths)
    data = []
    for r in range(rows):
        for t, w in zip(tensors, widths):
            data.extend(t.data[r*w:(r+1)*w])
    out = Tensor(data, (rows, total), any(t.requires_grad for t in tensors),
                 tuple(tensors), "concat_cols")

    def backward():
        g = out.grad.data
        offset = 0
        for t, w in zip(tensors, widths):
            if t.requires_grad:
                part = []
                for r in range(rows):
                    part.extend(g[r*total+offset:r*total+offset+w])
                _accumulate(t, Tensor(part, (rows, w)))
            offset += w
    out._backward = backward
    return out


def _accumulate(t, g):
    if t.grad is None:
        t.grad = Tensor(list(g.data), t.shape)
    else:
        t.grad = t.grad + g
