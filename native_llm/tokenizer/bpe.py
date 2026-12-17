"""GENESIS-BI byte-level BPE tokenizer.

Türkçe ve İngilizce dahil tüm UTF-8 metinleri bayt düzeyinde işler.
Eğitim gerçek metin üzerinde yapılır; vocab hedefi dolmazsa gerçek
ulaşılan boyut raporlanır.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
BASE_OFFSET = len(SPECIALS)
BASE_SIZE = 256


class BPETokenizer:
    def __init__(self, vocab_size: int = 8192, min_frequency: int = 2):
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.specials = list(SPECIALS)
        self.special_to_id = {t: i for i, t in enumerate(self.specials)}
        self.id_to_special = {i: t for t, i in self.special_to_id.items()}
        self.merges: list[tuple[int, int]] = []
        self._merge_rank: dict[tuple[int, int], int] = {}
        self.vocab_bytes: dict[int, bytes] = {
            BASE_OFFSET + i: bytes([i]) for i in range(BASE_SIZE)
        }

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.special_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<eos>"]

    @property
    def vocab_size(self) -> int:
        return BASE_OFFSET + BASE_SIZE + len(self.merges)

    def _base_ids(self, data: bytes) -> list[int]:
        return [BASE_OFFSET + b for b in data]

    def train(self, texts: list[str]) -> dict:
        streams = [self._base_ids(t.encode("utf-8", errors="strict")) for t in texts if t]
        if not streams:
            raise ValueError("Egitim metni bos")
        start_vocab = self.vocab_size
        merges_at_start = len(self.merges)
        while self.vocab_size < self.target_vocab_size:
            counts = Counter()
            for ids in streams:
                counts.update(zip(ids, ids[1:]))
            if not counts:
                break
            pair, freq = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if freq < self.min_frequency:
                break
            new_id = self.vocab_size
            self.merges.append(pair)
            self._merge_rank = {p: i for i, p in enumerate(self.merges)}
            self.vocab_bytes[new_id] = self.vocab_bytes[pair[0]] + self.vocab_bytes[pair[1]]
            streams = [self._apply_merges(ids) for ids in streams]
        return {
            "target_vocab_size": self.target_vocab_size,
            "actual_vocab_size": self.vocab_size,
            "merges_added": len(self.merges) - merges_at_start,
            "start_vocab_size": start_vocab,
            "corpus_documents": len(texts),
            "corpus_bytes": sum(len(t.encode("utf-8")) for t in texts),
        }

    def _apply_merges(self, ids: list[int]) -> list[int]:
        if not self.merges:
            return ids
        out = list(ids)
        for pair in self.merges:
            new_id = BASE_OFFSET + BASE_SIZE + self._merge_rank[pair]
            i = 0
            merged = []
            while i < len(out):
                if i + 1 < len(out) and out[i] == pair[0] and out[i + 1] == pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(out[i])
                    i += 1
            out = merged
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._apply_merges(self._base_ids(text.encode("utf-8")))
        if add_bos:
            ids = [self.special_to_id["<bos>"]] + ids
        if add_eos:
            ids = ids + [self.special_to_id["<eos>"]]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            if i in self.id_to_special:
                if not skip_special:
                    parts.append(self.id_to_special[i].encode("ascii"))
                continue
            b = self.vocab_bytes.get(i)
            if b is None:
                parts.append(b"<unk>")
            else:
                parts.append(b)
        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, path: str, meta: dict | None = None):
        payload = {
            "version": 1,
            "type": "byte-level-bpe",
            "target_vocab_size": self.target_vocab_size,
            "min_frequency": self.min_frequency,
            "specials": self.specials,
            "merges": [[a, b] for a, b in self.merges],
            "vocab_bytes": {str(k): v.hex() for k, v in self.vocab_bytes.items()},
            "meta": meta or {},
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls(int(d.get("target_vocab_size", 8192)), int(d.get("min_frequency", 2)))
        t.specials = list(d.get("specials", SPECIALS))
        t.special_to_id = {s: i for i, s in enumerate(t.specials)}
        t.id_to_special = {i: s for s, i in t.special_to_id.items()}
        t.merges = [tuple(x) for x in d.get("merges", [])]
        t._merge_rank = {p: i for i, p in enumerate(t.merges)}
        t.vocab_bytes = {int(k): bytes.fromhex(v) for k, v in d["vocab_bytes"].items()}
        return t

    def token_bytes(self, token_id: int) -> bytes | None:
        return self.vocab_bytes.get(token_id)
