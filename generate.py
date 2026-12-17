"""Titan çıkarım motoru: otoregresif üretim."""

from __future__ import annotations
import numpy as np
from model import TinyTransformer, softmax
from tokenizer import Tokenizer


def generate(model: TinyTransformer, tokenizer: Tokenizer, prompt: str,
             max_new_tokens: int = 40, temperature: float = 0.8,
             top_k: int | None = 20, top_p: float | None = 0.95,
             seed: int | None = None) -> str:
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt, add_bos=True)
    if not ids:
        ids = [tokenizer.bos_id]
    for _ in range(max_new_tokens):
        ctx = np.array([ids[-model.max_seq:]])
        logits, _, _ = model.forward(ctx)
        logits = logits[0, -1] / max(temperature, 1e-6)
        probs = softmax(logits)
        if top_k:
            k = min(top_k, len(probs))
            cut = np.partition(probs, -k)[-k]
            probs = np.where(probs >= cut, probs, 0)
        if top_p:
            order = np.argsort(probs)[::-1]
            sorted_p = probs[order]
            cum = np.cumsum(sorted_p)
            keep = cum <= top_p
            if not np.any(keep):
                keep[0] = True
            keep[np.argmax(keep) if False else 0] = True
            mask = np.zeros_like(probs, dtype=bool)
            mask[order[keep]] = True
            probs = np.where(mask, probs, 0)
        total = probs.sum()
        if total <= 0:
            probs = np.ones_like(probs) / len(probs)
        else:
            probs = probs / total
        nxt = int(rng.choice(len(probs), p=probs))
        ids.append(nxt)
        if nxt == tokenizer.eos_id:
            break
    return tokenizer.decode(ids)
