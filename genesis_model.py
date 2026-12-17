"""GENESIS-BI 0.1 — RMSNorm + RoPE + SwiGLU decoder-only Transformer.

Hedef mimari:
- V=8192, D=128, L=4, H=4, FF=384, context=256
- SwiGLU, RMSNorm, RoPE, tied token embedding/output
- Manuel NumPy backward
"""

from __future__ import annotations
import math
import numpy as np


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rmsnorm_forward(x, gamma, eps=1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    inv = 1.0 / rms
    return x * inv * gamma, (x, inv, gamma)


def rmsnorm_backward(dy, cache):
    x, inv, gamma = cache
    D = x.shape[-1]
    dgamma = np.sum(dy * x * inv, axis=tuple(range(dy.ndim - 1)))
    dx = dy * gamma * inv - (x * inv ** 3 / D) * np.sum(dy * gamma * x, axis=-1, keepdims=True)
    return dx, dgamma


def rope_tables(T, Dh, base=10000.0):
    half = Dh // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / Dh))
    pos = np.arange(T, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def rope_forward(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def rope_backward(dy, cos, sin):
    d1, d2 = dy[..., 0::2], dy[..., 1::2]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    out = np.empty_like(dy)
    out[..., 0::2] = d1 * c + d2 * s
    out[..., 1::2] = -d1 * s + d2 * c
    return out


def silu(x):
    return x / (1.0 + np.exp(-x))


def silu_grad(x):
    sig = 1.0 / (1.0 + np.exp(-x))
    return sig * (1.0 + x * (1.0 - sig))


class GenesisBI:
    def __init__(self, vocab_size=8192, d_model=128, n_heads=4, n_layers=4,
                 ff_dim=384, max_seq=256, seed=42, dtype=np.float32):
        if d_model % n_heads:
            raise ValueError("d_model, n_heads'e tam bolunmeli")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ff_dim = ff_dim
        self.max_seq = max_seq
        self.dh = d_model // n_heads
        self.dtype = dtype
        rng = np.random.default_rng(seed)

        def mat(fan_in, fan_out):
            return rng.normal(0, 1.0 / math.sqrt(fan_in), (fan_in, fan_out)).astype(dtype)

        self.p = {"tok_emb": rng.normal(0, 0.02, (vocab_size, d_model)).astype(dtype)}
        for l in range(n_layers):
            q = f"l{l}_"
            self.p[q+"ln1_g"] = np.ones(d_model, dtype=dtype)
            self.p[q+"Wq"] = mat(d_model, d_model)
            self.p[q+"Wk"] = mat(d_model, d_model)
            self.p[q+"Wv"] = mat(d_model, d_model)
            self.p[q+"Wo"] = mat(d_model, d_model)
            self.p[q+"ln2_g"] = np.ones(d_model, dtype=dtype)
            self.p[q+"Wg"] = mat(d_model, ff_dim)
            self.p[q+"Wu"] = mat(d_model, ff_dim)
            self.p[q+"Wd"] = mat(ff_dim, d_model)
        self.p["lnf_g"] = np.ones(d_model, dtype=dtype)

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    def forward(self, ids, targets=None):
        B, T = ids.shape
        if T > self.max_seq:
            raise ValueError("max_seq asildi")
        H, Dh, D, FF = self.n_heads, self.dh, self.d_model, self.ff_dim
        cos, sin = rope_tables(T, Dh)
        cos, sin = cos.astype(self.dtype), sin.astype(self.dtype)
        x = self.p["tok_emb"][ids]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        layers = []

        for l in range(self.n_layers):
            q = f"l{l}_"
            a, ln1 = rmsnorm_forward(x, self.p[q+"ln1_g"])
            qv = a @ self.p[q+"Wq"]
            kv = a @ self.p[q+"Wk"]
            vv = a @ self.p[q+"Wv"]
            qh = qv.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            kh = kv.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            vh = vv.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            qr = rope_forward(qh, cos, sin)
            kr = rope_forward(kh, cos, sin)
            scores = (qr @ kr.transpose(0, 1, 3, 2)) / math.sqrt(Dh)
            scores = np.where(mask[None, None], -1e9, scores)
            att = softmax(scores, -1)
            ctx = (att @ vh).transpose(0, 2, 1, 3).reshape(B, T, D)
            attn_out = ctx @ self.p[q+"Wo"]
            x1 = x + attn_out

            b, ln2 = rmsnorm_forward(x1, self.p[q+"ln2_g"])
            gate = b @ self.p[q+"Wg"]
            up = b @ self.p[q+"Wu"]
            act = silu(gate)
            hidden = act * up
            ffn_out = hidden @ self.p[q+"Wd"]
            x = x1 + ffn_out
            layers.append({"ln1": ln1, "a": a, "qh": qh, "kh": kh, "vh": vh,
                           "qr": qr, "kr": kr, "att": att, "ctx": ctx,
                           "ln2": ln2, "b": b, "gate": gate, "up": up,
                           "act": act, "hidden": hidden})

        h, lnf = rmsnorm_forward(x, self.p["lnf_g"])
        logits = h @ self.p["tok_emb"].T
        cache = {"ids": ids, "layers": layers, "h": h, "lnf": lnf, "cos": cos, "sin": sin}
        if targets is None:
            return logits, cache, None

        flat = logits.reshape(-1, self.vocab_size)
        tf = targets.reshape(-1)
        valid = tf >= 0
        probs = softmax(flat[valid], -1)
        loss = -np.mean(np.log(probs[np.arange(probs.shape[0]), tf[valid]] + 1e-12))
        cache["targets"] = targets
        return logits, cache, float(loss)

    def backward(self, cache):
        ids, layers, H, Dh, D = cache["ids"], cache["layers"], self.n_heads, self.dh, self.d_model
        B, T = ids.shape
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        h = cache["h"]
        logits = h @ self.p["tok_emb"].T
        probs = softmax(logits.reshape(-1, self.vocab_size), -1)
        tf = cache["targets"].reshape(-1)
        valid = tf >= 0
        dflat = np.zeros_like(probs)
        dflat[valid] = probs[valid]
        dflat[valid, tf[valid]] -= 1
        dflat[valid] /= np.sum(valid)
        dlogits = dflat.reshape(B, T, -1)

        g["tok_emb"] += dlogits.reshape(-1, self.vocab_size).T @ h.reshape(-1, D)
        dh = dlogits @ self.p["tok_emb"]
        dx, g["lnf_g"] = rmsnorm_backward(dh, cache["lnf"])

        for l in reversed(range(self.n_layers)):
            q = f"l{l}_"
            c = layers[l]
            # SwiGLU backward
            dffn = dx
            g[q+"Wd"] += c["hidden"].reshape(-1, self.ff_dim).T @ dffn.reshape(-1, D)
            dhidden = dffn @ self.p[q+"Wd"].T
            dact = dhidden * c["up"]
            dup = dhidden * c["act"]
            dgate = dact * silu_grad(c["gate"])
            g[q+"Wg"] += c["b"].reshape(-1, D).T @ dgate.reshape(-1, self.ff_dim)
            g[q+"Wu"] += c["b"].reshape(-1, D).T @ dup.reshape(-1, self.ff_dim)
            db = dgate @ self.p[q+"Wg"].T + dup @ self.p[q+"Wu"].T
            dln2, g[q+"ln2_g"] = rmsnorm_backward(db, c["ln2"])
            dx1 = dx + dln2

            # attention backward
            dattn_out = dx1
            g[q+"Wo"] += c["ctx"].reshape(-1, D).T @ dattn_out.reshape(-1, D)
            dctx = (dattn_out @ self.p[q+"Wo"].T).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            datt = dctx @ c["vh"].transpose(0, 1, 3, 2)
            dvh = c["att"].transpose(0, 1, 3, 2) @ dctx
            dscore = c["att"] * (datt - np.sum(datt * c["att"], -1, keepdims=True))
            dqr = (dscore / math.sqrt(Dh)) @ c["kr"]
            dkr = (dscore / math.sqrt(Dh)).transpose(0, 1, 3, 2) @ c["qr"]
            dqh = rope_backward(dqr, cache["cos"], cache["sin"])
            dkh = rope_backward(dkr, cache["cos"], cache["sin"])
            dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, D)
            g[q+"Wq"] += c["a"].reshape(-1, D).T @ dq.reshape(-1, D)
            g[q+"Wk"] += c["a"].reshape(-1, D).T @ dk.reshape(-1, D)
            g[q+"Wv"] += c["a"].reshape(-1, D).T @ dv.reshape(-1, D)
            da = dq @ self.p[q+"Wq"].T + dk @ self.p[q+"Wk"].T + dv @ self.p[q+"Wv"].T
            dln1, g[q+"ln1_g"] = rmsnorm_backward(da, c["ln1"])
            dx = dx1 + dln1

        np.add.at(g["tok_emb"], ids.reshape(-1), dx.reshape(-1, D))
        return g

    def save(self, path, meta=None):
        np.savez(path, **self.p)
        if meta is not None:
            import json
            from pathlib import Path
            Path(path + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path, vocab_size=8192, d_model=128, n_heads=4, n_layers=4,
             ff_dim=384, max_seq=256):
        m = cls(vocab_size, d_model, n_heads, n_layers, ff_dim, max_seq)
        data = np.load(path)
        for k in m.p:
            if k in data:
                m.p[k] = data[k]
        return m
