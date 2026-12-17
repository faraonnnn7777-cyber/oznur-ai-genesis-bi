"""Öznur_ai Titan — Türkçe destekli sözcük düzeyi tokenizer."""

from __future__ import annotations
import json
import re
from pathlib import Path

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Tokenizer:
    def __init__(self):
        self.itos: list[str] = list(SPECIAL)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def tokenize(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def build(self, texts: list[str], min_freq: int = 1):
        counts: dict[str, int] = {}
        for text in texts:
            for tok in self.tokenize(text):
                counts[tok] = counts.get(tok, 0) + 1
        for tok, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if n >= min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = []
        for i in ids:
            if not 0 <= i < len(self.itos):
                out.append("<unk>")
                continue
            tok = self.itos[i]
            if skip_special and tok in SPECIAL:
                continue
            out.append(tok)
        return " ".join(out)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def save(self, path: str):
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls()
        t.itos = list(data["itos"])
        t.stoi = {tok: i for i, tok in enumerate(t.itos)}
        return t
