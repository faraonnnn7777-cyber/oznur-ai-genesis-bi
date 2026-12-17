"""Native çok kafalı nedensel dikkat (multi-head causal self-attention).

Yalnızca proje sahipli Tensor/Autograd motorunu kullanır.
Girdi: (T, D) tensor. Çıktı: (T, D) tensor.
"""

from __future__ import annotations

import math
import random

from .tensor import Tensor, concat_cols

NEG_INF = -1e9


def causal_mask(T: int) -> Tensor:
    data = [[NEG_INF if j > i else 0.0 for j in range(T)] for i in range(T)]
    return Tensor(data)


class MultiHeadAttention:
    def __init__(self, d_model: int, n_heads: int, seed: int = 42):
        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model ve n_heads pozitif olmali")
        if d_model % n_heads != 0:
            raise ValueError("d_model, n_heads'e tam bolunmeli")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        rng = random.Random(seed)
        std = 1.0 / math.sqrt(d_model)

        def init():
            return Tensor([[rng.gauss(0.0, std) for _ in range(d_model)]
                           for _ in range(d_model)], requires_grad=True)

        self.Wq, self.Wk, self.Wv, self.Wo = init(), init(), init(), init()
        self.last_attention = None

    def parameters(self) -> dict:
        return {"Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv, "Wo": self.Wo}

    def parameter_count(self) -> int:
        return 4 * self.d_model * self.d_model

    def forward(self, x: Tensor, causal: bool = True) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.d_model:
            raise ValueError(f"Girdi sekli (T, {self.d_model}) olmali, gelen {x.shape}")
        T = x.shape[0]
        q, k, v = x @ self.Wq, x @ self.Wk, x @ self.Wv
        scale = 1.0 / math.sqrt(self.head_dim)
        mask = causal_mask(T) if causal else None
        heads, maps = [], []
        for h in range(self.n_heads):
            a, b = h * self.head_dim, (h + 1) * self.head_dim
            qh, kh, vh = q.slice_cols(a, b), k.slice_cols(a, b), v.slice_cols(a, b)
            scores = (qh @ kh.T) * scale
            if mask is not None:
                scores = scores + mask
            att = scores.softmax()
            maps.append(att)
            heads.append(att @ vh)
        self.last_attention = maps
        return concat_cols(heads) @ self.Wo

    __call__ = forward
