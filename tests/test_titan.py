import json
import numpy as np
import pytest

from tokenizer import Tokenizer
from model import TinyTransformer
from train import train
from generate import generate


TEXTS = ["Öznur yapay zekâ üzerinde çalışır .", "Matematik problemleri adım adım çözülür .",
         "Model eğitimi sırasında kayıp azalır .", "Türkçe karakterler desteklenir .",
         "Her sonuç bağımsız doğrulanır ."]


def test_tokenizer_turkish_roundtrip():
    t = Tokenizer(); t.build(TEXTS)
    ids = t.encode("Öznur yapay zekâ çalışır .")
    assert all(0 <= i < t.vocab_size for i in ids)
    assert "zekâ" in t.decode(ids)
    assert t.decode(t.encode("", add_bos=True, add_eos=True), skip_special=True) == ""


def test_tokenizer_save_load(tmp_path):
    t = Tokenizer(); t.build(TEXTS)
    p = str(tmp_path / "tok.json"); t.save(p)
    t2 = Tokenizer.load(p)
    assert t2.itos == t.itos
    assert t2.encode("yapay zekâ") == t.encode("yapay zekâ")


def test_forward_shapes():
    m = TinyTransformer(20, d_model=8, n_heads=2, n_layers=1, max_seq=6)
    ids = np.array([[2, 4, 5, 3]])
    logits, _, loss = m.forward(ids, np.array([[4, 5, 3, -100]]))
    assert logits.shape == (1, 4, 20)
    assert loss > 0


def test_causal_future_independence():
    m = TinyTransformer(20, d_model=8, n_heads=2, n_layers=1, max_seq=6, seed=5)
    a = np.array([[2, 4, 5, 3]])
    b = np.array([[2, 4, 5, 9]])
    la, _, _ = m.forward(a)
    lb, _, _ = m.forward(b)
    assert np.allclose(la[0, :3], lb[0, :3], atol=1e-9)


def test_gradient_matches_numeric():
    m = TinyTransformer(12, d_model=6, n_heads=2, n_layers=1, max_seq=4, seed=3)
    ids = np.array([[2, 4, 5, 3]])
    tgt = np.array([[4, 5, 3, -100]])
    _, cache, _ = m.forward(ids, tgt)
    g = m.backward(cache)
    eps = 1e-5
    key, idx = "l0_Wq", (0, 1)
    orig = m.p[key][idx]
    m.p[key][idx] = orig + eps; lp = m.forward(ids, tgt)[2]
    m.p[key][idx] = orig - eps; lm = m.forward(ids, tgt)[2]
    m.p[key][idx] = orig
    assert abs(g[key][idx] - (lp - lm) / (2 * eps)) < 1e-6


def test_training_loss_decreases(tmp_path):
    res = train(TEXTS, steps=25, d_model=8, n_heads=2, n_layers=1, block_size=4,
                batch_size=2, lr=5e-3, checkpoint=str(tmp_path / "c.npz"), log_every=10)
    assert res["final_train_loss"] < res["history"][0]["train_loss"]


def test_checkpoint_roundtrip(tmp_path):
    res = train(TEXTS, steps=5, d_model=8, n_heads=2, n_layers=1, block_size=4,
                batch_size=2, checkpoint=str(tmp_path / "c.npz"), log_every=5)
    meta = json.loads((tmp_path / "c.npz.json").read_text())
    m1 = TinyTransformer.load(str(tmp_path / "c.npz"), meta["vocab_size"], meta["d_model"],
                              meta["n_heads"], meta["n_layers"], meta["block_size"])
    tok = Tokenizer.load(str(tmp_path / "c.npz.tok.json"))
    out = generate(m1, tok, "yapay", max_new_tokens=5, temperature=0.7, seed=1)
    assert isinstance(out, str) and out
