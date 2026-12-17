import json, math
from pathlib import Path
import numpy as np
from genesis_model import GenesisBI
from native_llm.tokenizer.bpe import BPETokenizer

tok = BPETokenizer.load("native_llm/tokenizer/bpe_v1.json")

def docs(path):
    return [json.loads(x)["text"] for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

def encode(path):
    out = []
    for t in docs(path):
        out += tok.encode(t, add_bos=True, add_eos=True)
    return out

def blocks(ids, n=16):
    xs, ys = [], []
    for i in range(0, len(ids) - n, n):
        c = ids[i:i+n+1]
        xs.append(c[:-1]); ys.append(c[1:])
    return np.array(xs), np.array(ys)

train_ids = encode("datasets/v2/train.jsonl")
val_ids = encode("datasets/v2/val.jsonl")
print(f"TOKEN train: {len(train_ids):,} · val: {len(val_ids):,}", flush=True)

xtr, ytr = blocks(train_ids)
xva, yva = blocks(val_ids)

model = GenesisBI(vocab_size=tok.vocab_size, d_model=128, n_heads=4,
                  n_layers=4, ff_dim=384, max_seq=16, seed=42)
m = {k: np.zeros_like(v) for k, v in model.p.items()}
v = {k: np.zeros_like(x) for k, x in model.p.items()}
rng = np.random.default_rng(42)
hist, best = [], float("inf")

for step in range(1, 8001):
    idx = rng.integers(0, len(xtr), size=4)
    _, cache, loss = model.forward(xtr[idx], ytr[idx])
    g = model.backward(cache)
    norm = math.sqrt(sum(float(np.sum(x*x)) for x in g.values()))
    scale = min(1.0, 1.0 / (norm + 1e-9))
    for k in model.p:
        gk = g[k] * scale
        m[k] = .9*m[k] + .1*gk
        v[k] = .999*v[k] + .001*gk*gk
        mh = m[k] / (1 - .9**step)
        vh = v[k] / (1 - .999**step)
        model.p[k] -= 3e-4 * mh / (np.sqrt(vh) + 1e-8)

    if step % 500 == 0:
        vals = []
        for i in range(0, min(len(xva), 200), 4):
            vals.append(float(model.forward(xva[i:i+4], yva[i:i+4])[2]))
        vl = float(np.mean(vals))
        hist.append({"step": step, "train_loss": round(float(loss), 4), "val_loss": round(vl, 4)})
        print(f"step {step:5d} train {loss:.4f} val {vl:.4f}", flush=True)
        if vl < best:
            best = vl
            np.savez("checkpoints/genesis_bi_v2_best.npz", **model.p)

np.savez("checkpoints/genesis_bi_v2.npz", **model.p)
Path("checkpoints/genesis_bi_v2.npz.json").write_text(json.dumps({
    "steps": 8000, "vocab_size": tok.vocab_size,
    "parameters": model.parameter_count(),
    "train_tokens": len(train_ids), "val_tokens": len(val_ids),
    "best_val_loss": round(best, 4), "history": hist,
    "note": "Turkce corpus; deneysel, genel amacli degil."
}, ensure_ascii=False, indent=2), encoding="utf-8")

print("CHECKPOINT: checkpoints/genesis_bi_v2.npz", flush=True)
