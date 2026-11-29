"""Character vocabulary from a fold's training text -> <out>/vocab.json.

    python src/vocab.py --fold 1 --out outputs/fold1
"""
import argparse
import json
from pathlib import Path

from common import MANIFEST, SPLITS, read_csv


def build_vocab(texts):
    chars = sorted({c for t in texts for c in t if c != " "})
    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    vocab.update({c: i + 3 for i, c in enumerate(chars)})
    return vocab


def fold_rows(fold, split, manifest_path=None):
    manifest = {r["segment_id"]: r for r in read_csv(manifest_path or MANIFEST)}
    return [manifest[s["segment_id"]] for s in read_csv(SPLITS / f"fold{fold}.csv")
            if s["split"] == split and s["segment_id"] in manifest]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(MANIFEST))
    a = ap.parse_args()
    vocab = build_vocab(r["text_norm"] for r in fold_rows(a.fold, "train", a.manifest))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(vocab)} symbols: {''.join(k for k in vocab if len(k) == 1)}")


if __name__ == "__main__":
    main()
