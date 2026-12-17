import json, math
from pathlib import Path
import numpy as np
from genesis_model import GenesisBI
from native_llm.tokenizer.bpe import BPETokenizer

tok = BPETokenizer.load("native_llm/tokenizer/bpe_v1.json")
def texts(p):
    return [json.loads(x)["text"] for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
def ids(p):
    out = []
    for t in texts(p): out += tok.encode(t, add_bos=True, add_eos=True)
    return out
def blocks(s, n=16):
    xs, ys = [], []
    for i in range(0, len(s)-n, n):
        c = s[i:i+n+1]; xs.append(c[:-1]); ys.append(c[1:])
    return np.array(xs), np.array(ys)

xtr, ytr = blocks(ids("datasets/v1/train.jsonl"))
xva, yva = blocks(ids("datasets/v1/val.jsonl"))
model = GenesisBI(vocab_size=tok.vocab_size, d_model=128, n_heads=4,
                  n_layers=4, ff_dim=384, max_seq=16, seed=42)
m = {k: np.zeros_like(v) for k, v in model.p.items()}
v = {k: np.zeros_like(x) for k, x in model.p.items()}
rng = np.random.default_rng(42)
hist = []
for step in range(1, 1001):
    idx = rng.integers(0, len(xtr), size=4)
    _, cache, loss = model.forward(xtr[idx], ytr[idx])
    g = model.backward(cache)
    norm = math.sqrt(sum(float(np.sum(x*x)) for x in g.values()))
    scale = min(1.0, 1.0/(norm+1e-9))
    for k in model.p:
        gk = g[k]*scale
        m[k] = .9*m[k] + .1*gk
        v[k] = .999*v[k] + .001*gk*gk
        mh = m[k]/(1-.9**step); vh = v[k]/(1-.999**step)
        model.p[k] -= 1e-3*mh/(np.sqrt(vh)+1e-8)
    if step % 100 == 0:
        vl = float(np.mean([model.forward(xva[i:i+4], yva[i:i+4])[2] for i in range(0, len(xva), 4)]))
        hist.append({"step": step, "train_loss": round(float(loss),4), "val_loss": round(vl,4)})
        print(f"step {step:4d} train {loss:.4f} val {vl:.4f}", flush=True)

Path("checkpoints").mkdir(exist_ok=True)
np.savez("checkpoints/genesis_bi_v1.npz", **model.p)
Path("checkpoints/genesis_bi_v1.npz.json").write_text(json.dumps({
    "steps": 1000, "vocab_size": tok.vocab_size, "parameters": model.parameter_count(),
    "history": hist, "note": "Deneysel; veri cok kucuk, genel model degil."
}, indent=2), encoding="utf-8")
print("checkpoint: checkpoints/genesis_bi_v1.npz")
