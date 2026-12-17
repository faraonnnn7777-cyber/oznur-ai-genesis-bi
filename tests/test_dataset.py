import json
import pytest
from pathlib import Path

from dataset_engine import DatasetPipeline, PipelineConfig, DatasetVersion, Document


def test_ingest_and_language():
    p = DatasetPipeline()
    docs = p.ingest_text("Türkçe karakterler desteklenir .\nİkinci satır burada .", "test", "project-owned")
    assert len(docs) == 2
    lang, conf = p.detect_language(docs[0].text)
    assert lang == "tr" and conf > 0


def test_cleaning_and_short_filter():
    p = DatasetPipeline(PipelineConfig(min_chars=10))
    docs = p.ingest_text("kısa\n\nBu   düzgün   bir cümledir .\n", "test", "project-owned")
    out, stats = p.process(docs)
    assert len(out) == 1
    assert "  " not in out[0].text
    assert stats["dropped"]["short"] == 1


def test_deduplication():
    p = DatasetPipeline()
    docs = p.ingest_text("Aynı cümle burada .\nAynı cümle burada .\nFarklı cümle burada .", "test", "project-owned")
    out, stats = p.process(docs)
    assert len(out) == 2
    assert stats["dropped"]["duplicate"] == 1


def test_split_no_overlap():
    p = DatasetPipeline()
    docs = p.ingest_text("\n".join([f"Bu gerçek cümle numara {i} ." for i in range(10)]), "test", "project-owned")
    out, _ = p.process(docs)
    tr, va = p.split(out)
    assert len(tr) + len(va) == len(out)
    assert not ({d.doc_id for d in tr} & {d.doc_id for d in va})


def test_invalid_utf8(tmp_path):
    f = tmp_path / "bad.txt"
    f.write_bytes(b"gecerli\xffsatir")
    p = DatasetPipeline()
    with pytest.raises(ValueError):
        p.ingest_file(str(f), "test", "project-owned")


def test_version_save_and_reload(tmp_path):
    p = DatasetPipeline()
    docs = p.ingest_text("\n".join([f"Gerçek veri satırı {i} burada ." for i in range(10)]), "test", "project-owned")
    out, _ = p.process(docs)
    tr, va = p.split(out)
    v = DatasetVersion(str(tmp_path / "datasets"))
    man = v.save("v1", tr, va, {"note": "test"})
    assert man["train_docs"] == len(tr)
    loaded = DatasetVersion.load_manifest(str(tmp_path / "datasets/v1"))
    assert loaded["content_hash"] == man["content_hash"]
    docs2 = DatasetVersion.load_docs(str(tmp_path / "datasets/v1/train.jsonl"))
    assert len(docs2) == len(tr)


def test_statistics():
    p = DatasetPipeline()
    docs = p.ingest_text("Bir cümle burada .\nİkinci cümle burada .", "test", "project-owned")
    out, _ = p.process(docs)
    s = p.statistics(out)
    assert s["documents"] == 2 and s["tokens"] > 0
