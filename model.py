"""Öznur_ai Titan — NumPy ile sıfırdan decoder-only Transformer.

Bağımlılık: yalnızca NumPy. Forward, backward, causal attention,
LayerNorm, FFN ve dil modelleme kaybı bu dosyada uygulanır.
"""

from __future__ import annotations
import numpy as np


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def layernorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    return xhat * gamma + beta, (xhat, inv, gamma)


def layernorm_backward(dy, cache):
    xhat, inv, gamma = cache
    D = dy.shape[-1]
    dgamma = np.sum(dy * xhat, axis=tuple(range(dy.ndim - 1)))
    dbeta = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    dxhat = dy * gamma
    dx = (inv / D) * (D * dxhat - np.sum(dxhat, -1, keepdims=True)
                      - xhat * np.sum(dxhat * xhat, -1, keepdims=True))
    return dx, dgamma, dbeta


class TinyTransformer:
    def __init__(self, vocab_size: int, d_model: int = 32, n_heads: int = 2,
                 n_layers: int = 1, max_seq: int = 64, seed: int = 42):
        if d_model % n_heads != 0:
            raise ValueError("d_model n_heads'e tam bolunmeli")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq = max_seq
        self.dh = d_model // n_heads
        rng = np.random.default_rng(seed)

        def mat(*shape, scale=None):
            s = scale if scale is not None else 1.0 / np.sqrt(shape[0])
            return rng.normal(0, s, size=shape)

        self.p: dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0, 0.02, (vocab_size, d_model)),
            "pos_emb": rng.normal(0, 0.02, (max_seq, d_model)),
        }
        for l in range(n_layers):
            pre = f"l{l}_"
            self.p[pre+"Wq"] = mat(d_model, d_model)
            self.p[pre+"bq"] = np.zeros(d_model)
            self.p[pre+"Wk"] = mat(d_model, d_model)
            self.p[pre+"bk"] = np.zeros(d_model)
            self.p[pre+"Wv"] = mat(d_model, d_model)
            self.p[pre+"bv"] = np.zeros(d_model)
            self.p[pre+"Wo"] = mat(d_model, d_model)
            self.p[pre+"bo"] = np.zeros(d_model)
            self.p[pre+"ln1_g"] = np.ones(d_model)
            self.p[pre+"ln1_b"] = np.zeros(d_model)
            self.p[pre+"W1"] = mat(d_model, 4 * d_model)
            self.p[pre+"b1"] = np.zeros(4 * d_model)
            self.p[pre+"W2"] = mat(4 * d_model, d_model)
            self.p[pre+"b2"] = np.zeros(d_model)
            self.p[pre+"ln2_g"] = np.ones(d_model)
            self.p[pre+"ln2_b"] = np.zeros(d_model)
        self.p["lnf_g"] = np.ones(d_model)
        self.p["lnf_b"] = np.zeros(d_model)
        self.p["Wout"] = mat(d_model, vocab_size)
        self.p["bout"] = np.zeros(vocab_size)

    def forward(self, ids: np.ndarray, targets: np.ndarray | None = None):
        B, T = ids.shape
        if T > self.max_seq:
            raise ValueError(f"Dizi uzunlugu max_seq={self.max_seq} sinirini asiyor")
        H, Dh, D = self.n_heads, self.dh, self.d_model
        x = self.p["tok_emb"][ids] + self.p["pos_emb"][:T][None, :, :]
        caches = []
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)

        for l in range(self.n_layers):
            pre = f"l{l}_"
            a, ln1 = layernorm_forward(x, self.p[pre+"ln1_g"], self.p[pre+"ln1_b"])
            q = a @ self.p[pre+"Wq"] + self.p[pre+"bq"]
            k = a @ self.p[pre+"Wk"] + self.p[pre+"bk"]
            v = a @ self.p[pre+"Wv"] + self.p[pre+"bv"]
            qh = q.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            scale = 1.0 / np.sqrt(Dh)
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * scale
            scores = np.where(mask[None, None, :, :], -1e9, scores)
            att = softmax(scores, axis=-1)
            ctx = att @ vh
            ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, D)
            y = ctx @ self.p[pre+"Wo"] + self.p[pre+"bo"]
            x1 = x + y
            b, ln2 = layernorm_forward(x1, self.p[pre+"ln2_g"], self.p[pre+"ln2_b"])
            fpre = b @ self.p[pre+"W1"] + self.p[pre+"b1"]
            f = np.maximum(fpre, 0)
            z = f @ self.p[pre+"W2"] + self.p[pre+"b2"]
            x2 = x1 + z
            caches.append({"a": a, "ln1": ln1, "q": q, "k": k, "v": v,
                           "qh": qh, "kh": kh, "vh": vh, "att": att, "ctx": ctx,
                           "b": b, "ln2": ln2, "fpre": fpre, "f": f})
            x = x2

        h, lnf = layernorm_forward(x, self.p["lnf_g"], self.p["lnf_b"])
        logits = h @ self.p["Wout"] + self.p["bout"]
        cache = {"ids": ids, "layers": caches, "h": h, "lnf": lnf, "T": T}
        if targets is None:
            return logits, cache, None

        flat = logits.reshape(-1, self.vocab_size)
        tflat = targets.reshape(-1)
        valid = tflat >= 0
        if not np.any(valid):
            raise ValueError("Gecerli hedef yok")
        probs = softmax(flat[valid], axis=-1)
        loss = -np.mean(np.log(probs[np.arange(probs.shape[0]), tflat[valid]] + 1e-12))
        cache["targets"] = targets
        return logits, cache, float(loss)

    def backward(self, cache):
        ids, layers, T = cache["ids"], cache["layers"], cache["T"]
        B = ids.shape[0]
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        h = cache["h"]

        logits = h @ self.p["Wout"] + self.p["bout"]
        flat = logits.reshape(-1, self.vocab_size)
        probs = softmax(flat, axis=-1)
        tflat = cache["targets"].reshape(-1)
        valid = tflat >= 0
        dflat = np.zeros_like(flat)
        dflat[valid] = probs[valid]
        dflat[valid, tflat[valid]] -= 1
        dflat[valid] /= np.sum(valid)
        dlogits = dflat.reshape(B, T, -1)
        g["Wout"] += h.reshape(-1, self.d_model).T @ dlogits.reshape(-1, self.vocab_size)
        g["bout"] += dlogits.sum((0, 1))
        dh = dlogits @ self.p["Wout"].T
        dx, g["lnf_g"], g["lnf_b"] = layernorm_backward(dh, cache["lnf"])

        for l in reversed(range(self.n_layers)):
            pre = f"l{l}_"
            c = layers[l]
            a, q, k, v = c["a"], c["q"], c["k"], c["v"]
            qh, kh, vh, att, ctx = c["qh"], c["kh"], c["vh"], c["att"], c["ctx"]
            f, fpre, b = c["f"], c["fpre"], c["b"]

            dz = dx
            g[pre+"W2"] += f.reshape(-1, 4 * self.d_model).T @ dz.reshape(-1, self.d_model)
            g[pre+"b2"] += dz.sum((0, 1))
            df = dz @ self.p[pre+"W2"].T
            dfpre = df * (fpre > 0)
            g[pre+"W1"] += b.reshape(-1, self.d_model).T @ dfpre.reshape(-1, 4 * self.d_model)
            g[pre+"b1"] += dfpre.sum((0, 1))
            db = dfpre @ self.p[pre+"W1"].T
            dx1 = dx + layernorm_backward(db, c["ln2"])[0]
            dln2g, dln2b = layernorm_backward(db, c["ln2"])[1:]
            g[pre+"ln2_g"] += dln2g
            g[pre+"ln2_b"] += dln2b

            dy = dx1
            g[pre+"Wo"] += ctx.reshape(-1, self.d_model).T @ dy.reshape(-1, self.d_model)
            g[pre+"bo"] += dy.sum((0, 1))
            dctx = (dy @ self.p[pre+"Wo"].T).reshape(B, T, self.n_heads, self.dh).transpose(0, 2, 1, 3)
            datt = dctx @ vh.transpose(0, 1, 3, 2)
            dvh = att.transpose(0, 1, 3, 2) @ dctx
            dscore = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))
            scale = 1.0 / np.sqrt(self.dh)
            dqh = (dscore * scale) @ kh
            dkh = (dscore * scale).transpose(0, 1, 3, 2) @ qh
            dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            g[pre+"Wq"] += a.reshape(-1, self.d_model).T @ dq.reshape(-1, self.d_model)
            g[pre+"bq"] += dq.sum((0, 1))
            g[pre+"Wk"] += a.reshape(-1, self.d_model).T @ dk.reshape(-1, self.d_model)
            g[pre+"bk"] += dk.sum((0, 1))
            g[pre+"Wv"] += a.reshape(-1, self.d_model).T @ dv.reshape(-1, self.d_model)
            g[pre+"bv"] += dv.sum((0, 1))
            da = dq @ self.p[pre+"Wq"].T + dk @ self.p[pre+"Wk"].T + dv @ self.p[pre+"Wv"].T
            dln1 = layernorm_backward(da, c["ln1"])
            dx = dx1 + dln1[0]
            g[pre+"ln1_g"] += dln1[1]
            g[pre+"ln1_b"] += dln1[2]

        np.add.at(g["tok_emb"], ids.reshape(-1), dx.reshape(-1, self.d_model))
        g["pos_emb"][:T] += dx.sum(0)
        return g

    def save(self, path: str, meta: dict | None = None):
        np.savez(path, **self.p)
        if meta is not None:
            import json
            from pathlib import Path
            Path(path + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str, vocab_size: int, d_model: int, n_heads: int,
             n_layers: int, max_seq: int) -> "TinyTransformer":
        m = cls(vocab_size, d_model, n_heads, n_layers, max_seq)
        data = np.load(path)
        for k in m.p:
            if k in data:
                m.p[k] = data[k]
        return m
