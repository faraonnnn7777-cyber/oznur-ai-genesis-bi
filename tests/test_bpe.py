import pytest
from native_llm.tokenizer.bpe import BPETokenizer

TR = ["Türkçe karakterler desteklenir .", "İkinci cümle burada .",
      "English text is supported too .", "Yapay zekâ gerçek veriyle çalışır ."]
MIX = TR + ["The model learns from real text .", "Dil modeli bağlamı korur ."]


def test_roundtrip_turkish():
    t = BPETokenizer(vocab_size=400, min_frequency=1); t.train(TR)
    text = "Türkçe karakterler: ğüşiöç İI ."
    assert t.decode(t.encode(text)) == text


def test_roundtrip_english():
    t = BPETokenizer(vocab_size=400, min_frequency=1); t.train(MIX)
    text = "The model learns from real text."
    assert t.decode(t.encode(text)) == text


def test_special_tokens():
    t = BPETokenizer(vocab_size=400, min_frequency=1); t.train(TR)
    ids = t.encode("merhaba", add_bos=True, add_eos=True)
    assert ids[0] == t.special_to_id["<bos>"]
    assert ids[-1] == t.special_to_id["<eos>"]
    assert t.decode(ids) == "merhaba"


def test_compression():
    t = BPETokenizer(vocab_size=400, min_frequency=1); t.train(MIX)
    text = "Türkçe karakterler desteklenir ."
    assert len(t.encode(text)) < len(text.encode("utf-8"))


def test_save_load(tmp_path):
    t = BPETokenizer(vocab_size=300, min_frequency=1); t.train(TR)
    p = tmp_path / "bpe.json"; t.save(str(p), {"corpus": "test"})
    t2 = BPETokenizer.load(str(p))
    assert t2.vocab_size == t.vocab_size
    assert t2.encode("Türkçe") == t.encode("Türkçe")
    assert t2.decode(t2.encode("Türkçe")) == "Türkçe"


def test_deterministic():
    a = BPETokenizer(vocab_size=250, min_frequency=1); a.train(MIX)
    b = BPETokenizer(vocab_size=250, min_frequency=1); b.train(MIX)
    assert a.merges == b.merges


def test_target_not_reached_reports_actual():
    t = BPETokenizer(vocab_size=8192, min_frequency=2)
    stats = t.train(TR)
    assert stats["actual_vocab_size"] == t.vocab_size
    assert t.vocab_size < 8192


def test_unknown_id_decode():
    t = BPETokenizer(vocab_size=300, min_frequency=1); t.train(TR)
    assert "<unk>" in t.decode([999999])
