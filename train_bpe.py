"""GENESIS BPE eğitim döngüsü.

Gerçek datasets/v1 train/val dosyaları ve gerçek BPE vocabulary üzerinde
NumPy Transformer eğitir. AdamW, warmup + cosine LR, gradient accumulation
ve checkpoint destekler.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from model import TinyTransformer
from native_llm.tokenizer.bpe import BPETokenizer


class AdamW:
    def __init__(self, params: dict, lr: float = 3e-4, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay: float = 0.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float, clip: float = 1.0):
        self.t += 1
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-9))
        for k in params:
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= lr * (mh / (np.sqrt(vh) + self.eps) + self.wd * params[k])


def lr_at(step: int, total: int, base: float, warmup: int = 20) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def load_docs(path: str) -> list[str]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line)["text"])
    return out


def make_blocks(texts: list[str], tok: BPETokenizer, block: int):
    xs, ys = [], []
    for text in texts:
        ids = tok.encode(text, add_bos=True, add_eos=True)
        for i in range(0, len(ids) - block - 1 + 1, block):
            chunk = ids[i:i + block + 1]
            if len(chunk) == block + 1:
                xs.append(chunk[:-1]); ys.append(chunk[1:])
    if not xs:
        raise ValueError("Blok uretilemedi")
    return np.array(xs), np.array(ys)


def evaluate(model, x, y, batch=4):
    losses = []
    for i in range(0, len(x), batch):
        _, _, loss = model.forward(x[i:i+batch], y[i:i+batch])
        losses.append(loss)
    return float(np.mean(losses))


def train_genesis(steps: int = 400, d_model: int = 48, n_heads: int = 4,
                  n_layers: int = 2, block: int = 32, batch: int = 2,
                  accum: int = 8, lr: float = 3e-4, seed: int = 42,
                  checkpoint: str = "checkpoints/genesis_bpe_v1.npz",
                  log_every: int = 25) -> dict:
    tr_texts = load_docs("datasets/v1/train.jsonl")
    va_texts = load_docs("datasets/v1/val.jsonl")
    tok = BPETokenizer.load("native_llm/tokenizer/bpe_v1.json")
    xtr, ytr = make_blocks(tr_texts, tok, block)
    xva, yva = make_blocks(va_texts, tok, block)
    model = TinyTransformer(tok.vocab_size, d_model, n_heads, n_layers, block, seed)
    opt = AdamW(model.p, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt_grads = {k: np.zeros_like(v) for k, v in model.p.items()}
        step_loss = 0.0
        for _ in range(accum):
            idx = rng.integers(0, len(xtr), size=batch)
            _, cache, loss = model.forward(xtr[idx], ytr[idx])
            grads = model.backward(cache)
            for k in opt_grads:
                opt_grads[k] += grads[k] / accum
            step_loss += loss / accum
        opt.step(model.p, opt_grads, lr_at(step, steps, lr))
        if step == 1 or step % log_every == 0 or step == steps:
            val = evaluate(model, xva, yva)
            history.append({"step": step, "train_loss": round(step_loss, 4),
                            "val_loss": round(val, 4),
                            "lr": round(lr_at(step, steps, lr), 6)})
            print(f"step {step:4d} train {step_loss:.4f} val {val:.4f} lr {lr_at(step, steps, lr):.6f}")
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    elapsed = time.perf_counter() - t0
    model.save(checkpoint, meta={
        "model": "GENESIS-BPE-v1", "step": steps, "block": block,
        "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers,
        "vocab_size": tok.vocab_size, "batch": batch, "accum": accum,
        "base_lr": lr, "history": history, "elapsed_s": round(elapsed, 3),
        "train_blocks": len(xtr), "val_blocks": len(xva),
    })
    return {"steps": steps, "final_train_loss": history[-1]["train_loss"],
            "final_val_loss": history[-1]["val_loss"], "elapsed_s": round(elapsed, 3),
            "train_blocks": len(xtr), "val_blocks": len(xva), "history": history,
            "parameters": int(sum(v.size for v in model.p.values()))}
