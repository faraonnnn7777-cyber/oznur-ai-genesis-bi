"""Titan eğitim motoru: gerçek NumPy Transformer eğitimi."""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np

from model import TinyTransformer
from tokenizer import Tokenizer


class Adam:
    def __init__(self, params: dict, lr: float = 3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, clip: float = 1.0):
        self.t += 1
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-9))
        for k in params:
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def build_dataset(texts: list[str], tokenizer: Tokenizer, block_size: int):
    stream = []
    for text in texts:
        stream.extend(tokenizer.encode(text, add_bos=True, add_eos=True))
    xs, ys = [], []
    for i in range(0, len(stream) - block_size - 1, block_size):
        chunk = stream[i:i + block_size + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    if not xs:
        raise ValueError("Veri cok kucuk")
    return np.array(xs), np.array(ys)


def evaluate(model: TinyTransformer, x: np.ndarray, y: np.ndarray, batch_size: int = 8) -> float:
    losses = []
    for i in range(0, len(x), batch_size):
        _, _, loss = model.forward(x[i:i+batch_size], y[i:i+batch_size])
        losses.append(loss)
    return float(np.mean(losses))


def train(texts: list[str], steps: int = 300, d_model: int = 32, n_heads: int = 2,
          n_layers: int = 1, block_size: int = 16, batch_size: int = 4,
          lr: float = 3e-3, seed: int = 42, checkpoint: str = "checkpoint.npz",
          log_every: int = 25, resume: bool = False) -> dict:
    tok = Tokenizer()
    tok.build(texts)
    all_ids = []
    for t in texts:
        all_ids.extend(tok.encode(t, add_bos=True, add_eos=True))
    split = max(1, int(len(all_ids) * 0.9))
    train_texts = texts[:max(1, int(len(texts) * 0.9))]
    val_texts = texts[max(1, int(len(texts) * 0.9)):] or texts[-1:]
    xtr, ytr = build_dataset(train_texts, tok, block_size)
    xva, yva = build_dataset(val_texts, tok, block_size)

    model = TinyTransformer(tok.vocab_size, d_model, n_heads, n_layers, block_size, seed)
    opt = Adam(model.p, lr=lr)
    start_step = 0
    history = []
    ckpt = Path(checkpoint)
    if resume and ckpt.exists():
        data = np.load(ckpt)
        for k in model.p:
            if k in data:
                model.p[k] = data[k]
        meta_path = Path(str(ckpt) + ".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            start_step = int(meta.get("step", 0))
            history = meta.get("history", [])
        tok = Tokenizer.load(str(ckpt) + ".tok.json")

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        idx = rng.integers(0, len(xtr), size=batch_size)
        ids, targets = xtr[idx], ytr[idx]
        _, cache, loss = model.forward(ids, targets)
        grads = model.backward(cache)
        opt.step(model.p, grads)
        if step % log_every == 0 or step == 1 or step == steps:
            val = evaluate(model, xva, yva)
            history.append({"step": step, "train_loss": round(loss, 4), "val_loss": round(val, 4)})
            print(f"step {step:4d} train {loss:.4f} val {val:.4f}")

    model.save(str(ckpt), meta={
        "step": steps, "vocab_size": tok.vocab_size, "d_model": d_model,
        "n_heads": n_heads, "n_layers": n_layers, "block_size": block_size,
        "history": history, "elapsed_s": round(time.perf_counter() - started, 2),
    })
    tok.save(str(ckpt) + ".tok.json")
    return {"steps": steps, "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "vocab_size": tok.vocab_size, "history": history,
            "elapsed_s": round(time.perf_counter() - started, 2)}
