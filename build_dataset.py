#!/usr/bin/env python3
"""Gerçek veri hattını çalıştırır ve sürümlü veri kümesi üretir."""
import argparse
import hashlib
import json
from pathlib import Path

from dataset_engine import DatasetPipeline, PipelineConfig, DatasetVersion
from tokenizer import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--source", default="local-file")
    ap.add_argument("--license", default="unknown")
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--min-chars", type=int, default=10)
    args = ap.parse_args()

    src = Path(args.input)
    p = DatasetPipeline(PipelineConfig(min_chars=args.min_chars, val_ratio=args.val_ratio))
    docs = p.ingest_file(str(src), args.source, args.license)
    proc, stats = p.process(docs)
    train, val = p.split(proc)
    tok = Tokenizer(); tok.build([d.text for d in train])
    manifest = DatasetVersion(args.out).save(args.version, train, val, {
        "source_file": str(src),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "pipeline": {"min_chars": args.min_chars, "val_ratio": args.val_ratio,
                     "deduplicate": True, "language": "tr"},
        "tokenizer": {"type": "word-level", "vocab_size": tok.vocab_size},
    })
    print(json.dumps({"stats": stats, "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
