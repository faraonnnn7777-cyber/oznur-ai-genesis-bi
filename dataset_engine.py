"""Genesis veri hattı: gerçek dosya, temizleme, tekilleştirme ve sürümleme."""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_STOP = {"ve", "bir", "ile", "için", "bu", "da", "de", "olarak", "gibi", "daha"}


@dataclass
class Document:
    doc_id: str
    text: str
    source: str
    license: str
    language: str = "unknown"
    meta: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "text": self.text, "source": self.source,
                "license": self.license, "language": self.language,
                "sha256": self.sha256, "meta": self.meta}


@dataclass
class PipelineConfig:
    min_chars: int = 10
    max_chars: int = 100_000
    deduplicate: bool = True
    language: str | None = "tr"
    val_ratio: float = 0.2
    seed: int = 42


class DatasetPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()

    @staticmethod
    def _clean(text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = "".join(ch for ch in text if ch == "\n" or not unicodedata.category(ch).startswith("C"))
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def detect_language(text: str) -> tuple[str, float]:
        words = [w.lower() for w in re.findall(r"\w+", text, re.UNICODE)]
        if not words:
            return "unknown", 0.0
        tr_char = sum(1 for ch in text if ch in TR_CHARS)
        stop = sum(1 for w in words if w in TR_STOP)
        score = min(1.0, (tr_char / max(1, len(text))) * 8 + (stop / len(words)) * 2)
        return ("tr" if score >= 0.12 else "unknown"), round(score, 3)

    def ingest_text(self, text: str, source: str, license: str,
                    doc_prefix: str = "doc") -> list[Document]:
        docs = []
        for idx, line in enumerate(text.splitlines(), 1):
            cleaned = self._clean(line)
            if cleaned:
                docs.append(Document(f"{doc_prefix}-{idx:05d}", cleaned, source, license))
        return docs

    def ingest_file(self, path: str, source: str, license: str,
                    doc_prefix: str = "doc") -> list[Document]:
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Gecersiz UTF-8: {path} ({exc})") from exc
        return self.ingest_text(text, source, license, doc_prefix)

    def process(self, docs: list[Document]) -> tuple[list[Document], dict]:
        cleaned = []
        seen = set()
        dropped = {"empty": 0, "short": 0, "long": 0, "duplicate": 0, "language": 0}
        for doc in docs:
            text = self._clean(doc.text)
            if not text:
                dropped["empty"] += 1
                continue
            if len(text) < self.config.min_chars:
                dropped["short"] += 1
                continue
            if len(text) > self.config.max_chars:
                dropped["long"] += 1
                continue
            lang, conf = self.detect_language(text)
            doc.language = lang
            doc.meta["language_confidence"] = conf
            if self.config.language and lang != self.config.language:
                dropped["language"] += 1
                continue
            key = text.casefold()
            if self.config.deduplicate and key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            doc.text = text
            cleaned.append(doc)
        stats = {"input_docs": len(docs), "kept_docs": len(cleaned), "dropped": dropped}
        return cleaned, stats

    def split(self, docs: list[Document]) -> tuple[list[Document], list[Document]]:
        if len(docs) < 2:
            return docs, []
        ordered = sorted(docs, key=lambda d: d.sha256)
        n_val = max(1, int(round(len(ordered) * self.config.val_ratio)))
        n_val = min(n_val, len(ordered) - 1)
        return ordered[:-n_val], ordered[-n_val:]

    @staticmethod
    def statistics(docs: list[Document]) -> dict:
        chars = sum(len(d.text) for d in docs)
        tokens = sum(len(TOKEN_RE.findall(d.text)) for d in docs)
        unique = set()
        for d in docs:
            unique.update(w.lower() for w in TOKEN_RE.findall(d.text))
        langs: dict[str, int] = {}
        for d in docs:
            langs[d.language] = langs.get(d.language, 0) + 1
        return {
            "documents": len(docs), "characters": chars, "tokens": tokens,
            "unique_tokens": len(unique), "avg_chars": round(chars / max(1, len(docs)), 2),
            "languages": langs,
        }


class DatasetVersion:
    def __init__(self, root: str = "datasets"):
        self.root = Path(root)

    def save(self, version: str, train: list[Document], val: list[Document],
             manifest_extra: dict | None = None) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
            raise ValueError("Gecersiz surum adi")
        out = self.root / version
        out.mkdir(parents=True, exist_ok=True)
        for name, docs in (("train.jsonl", train), ("val.jsonl", val)):
            with (out / name).open("w", encoding="utf-8") as f:
                for d in docs:
                    f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
        all_docs = train + val
        content_hash = hashlib.sha256(
            "\n".join(sorted(d.sha256 for d in all_docs)).encode("utf-8")
        ).hexdigest()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dataset_version": version,
            "content_hash": content_hash,
            "created_at": time.time(),
            "train_docs": len(train),
            "val_docs": len(val),
            "statistics": DatasetPipeline.statistics(all_docs),
            "sources": sorted({d.source for d in all_docs}),
            "licenses": sorted({d.license for d in all_docs}),
            "files": {"train": "train.jsonl", "val": "val.jsonl"},
            "extra": manifest_extra or {},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    @staticmethod
    def load_manifest(version_dir: str) -> dict:
        return json.loads((Path(version_dir) / "manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def load_docs(path: str) -> list[Document]:
        docs = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            docs.append(Document(d["doc_id"], d["text"], d["source"], d["license"],
                                 d.get("language", "unknown"), d.get("meta", {})))
        return docs
