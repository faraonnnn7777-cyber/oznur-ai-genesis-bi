import sys
import numpy as np
from genesis_model import GenesisBI
from native_llm.tokenizer.bpe import BPETokenizer

tok = BPETokenizer.load("native_llm/tokenizer/bpe_v1.json")
model = GenesisBI.load("checkpoints/genesis_bi_v2.npz", vocab_size=tok.vocab_size,
                       d_model=128, n_heads=4, n_layers=4, ff_dim=384, max_seq=16)

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def generate(prompt, n=40, temp=0.8, top_k=20, seed=42):
    rng = np.random.default_rng(seed)
    ids = tok.encode(prompt, add_bos=True)
    for _ in range(n):
        ctx = np.array([ids[-model.max_seq:]])
        logits, _, _ = model.forward(ctx)
        logits = logits[0, -1] / max(temp, 1e-6)
        p = softmax(logits)
        if top_k:
            k = min(top_k, len(p))
            cut = np.partition(p, -k)[-k]
            p = np.where(p >= cut, p, 0)
        p = p / p.sum()
        nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
        if nxt == tok.eos_id:
            break
    return tok.decode(ids)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(generate(" ".join(sys.argv[1:]), n=40))
        raise SystemExit(0)
    print("GENESIS-BI 0.1 — deneysel metin tamamlama")
    print("Cikis: Ctrl+C\n")
    prompt = input("Sen> ")
    while True:
        print("\nGENESIS>", generate(prompt, n=40))
        prompt = input("\nSen> ")
