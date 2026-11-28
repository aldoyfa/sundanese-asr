"""WER/CER and error analysis from prediction CSVs written by infer.py.

    python src/evaluate.py results/fold1_test.csv results/fold2_test.csv ...

Prints WER/CER overall, per speaker and per source (read/spontaneous), the most frequent
word confusions, and example utterances. Pooled WER is computed over all given files.
"""
import argparse
import json
import random
from collections import Counter

import jiwer

from common import read_csv


def score(rows):
    ref, hyp = [r["reference"] for r in rows], [r["prediction"] for r in rows]
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--json", help="also write overall/per-speaker scores to this file")
    a = ap.parse_args()
    rows = [r for f in a.files for r in read_csv(f) if r["reference"].strip()]
    w, c = score(rows)
    print(f"overall: WER {w * 100:.1f}%  CER {c * 100:.1f}%  ({len(rows)} utterances)")
    summary = {"wer": w, "cer": c, "n": len(rows)}
    for key in ("source", "speaker"):
        print(f"\nby {key}:")
        for k in sorted({r[key] for r in rows}):
            w, c = score([r for r in rows if r[key] == k])
            summary[f"{key}:{k}"] = {"wer": w, "cer": c}
            print(f"  {k:12} WER {w * 100:5.1f}%  CER {c * 100:5.1f}%")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)
    sub = Counter()
    for r in rows:
        out = jiwer.process_words(r["reference"], r["prediction"])
        for chunk in out.alignments[0]:
            if chunk.type == "substitute" and chunk.ref_end_idx - chunk.ref_start_idx == chunk.hyp_end_idx - chunk.hyp_start_idx:
                ref, hyp = out.references[0], out.hypotheses[0]
                for i in range(chunk.ref_end_idx - chunk.ref_start_idx):
                    sub[(ref[chunk.ref_start_idx + i], hyp[chunk.hyp_start_idx + i])] += 1
    print("\nmost frequent substitutions (reference -> prediction):")
    for (r, h), n in sub.most_common(15):
        print(f"  {n:3}  {r} -> {h}")
    random.seed(0)
    print("\nexamples:")
    for r in random.sample(rows, min(a.examples, len(rows))):
        w, c = score([r])
        print(f"- {r['segment_id']}  WER {w * 100:.0f}%  CER {c * 100:.0f}%\n    ref: {r['reference']}\n    hyp: {r['prediction']}")


if __name__ == "__main__":
    main()
