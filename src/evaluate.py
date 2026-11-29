"""Comprehensive WER/CER evaluation and error analysis from prediction CSVs.

    python src/evaluate.py results/fold1_test.csv ... results/fold5_test.csv
    python src/evaluate.py results/exp/fold*/test.csv --json results/exp/summary.json --errors results/exp/errors.csv

Outputs:
- Pooled overall WER/CER and per-file (per-fold) mean +/- std
- Breakdown by source (read vs spontaneous) and by speaker
- Substitution / deletion / insertion breakdown + top word & character confusions
- OOV vs in-vocabulary word error analysis (using other speakers in manifest.csv)
- Acoustic quality (SNR) breakdown joined with documentation/qc_report.csv (if found)
- Curated Markdown table of best, median, and worst utterances for the report
"""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import jiwer

from common import CORPUS, MANIFEST, read_csv, write_csv


def score(rows):
    ref = [r["reference"] for r in rows]
    hyp = [r["prediction"] for r in rows]
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    return w.wer, c.cer, w, c


def load_qc(corpus_dir):
    qc_path = Path(corpus_dir) / "documentation" / "qc_report.csv"
    if not qc_path.exists():
        return {}
    out = {}
    for r in read_csv(qc_path):
        try:
            out[r["file"]] = {"snr_db": float(r["snr_db"]), "clip_pct": float(r["clip_pct"]),
                              "label": r.get("final_label") or r.get("auto_label") or ""}
        except (KeyError, ValueError):
            pass
    return out


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 1e-12 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--json", help="write full JSON summary to this path")
    ap.add_argument("--errors", help="write per-utterance error CSV to this path")
    a = ap.parse_args()

    per_file, rows = [], []
    for f in a.files:
        frows = [r for r in read_csv(f) if r["reference"].strip()]
        if not frows:
            continue
        fw, fc, _, _ = score(frows)
        per_file.append({"file": str(f), "wer": fw, "cer": fc, "n": len(frows)})
        rows.extend(frows)

    if not rows:
        raise SystemExit("No non-empty reference rows found.")

    w_val, c_val, w_out, c_out = score(rows)
    print(f"overall (pooled): WER {w_val * 100:.2f}%  CER {c_val * 100:.2f}%  ({len(rows)} utterances)")
    print(f"  word ops: hits={w_out.hits} sub={w_out.substitutions} del={w_out.deletions} ins={w_out.insertions}")

    summary = {
        "wer": w_val, "cer": c_val, "n": len(rows),
        "ops": {"hits": w_out.hits, "sub": w_out.substitutions, "del": w_out.deletions, "ins": w_out.insertions},
    }
    if len(per_file) > 1:
        wers = [x["wer"] for x in per_file]
        cers = [x["cer"] for x in per_file]
        summary["fold_mean_wer"] = statistics.mean(wers)
        summary["fold_std_wer"] = statistics.stdev(wers)
        summary["fold_mean_cer"] = statistics.mean(cers)
        summary["fold_std_cer"] = statistics.stdev(cers)
        print(f"per-fold mean +/- std: WER {summary['fold_mean_wer'] * 100:.2f}% +/- {summary['fold_std_wer'] * 100:.2f}%  "
              f"CER {summary['fold_mean_cer'] * 100:.2f}% +/- {summary['fold_std_cer'] * 100:.2f}%")

    for key in ("source", "speaker"):
        print(f"\nby {key}:")
        for k in sorted({r[key] for r in rows}):
            sub_rows = [r for r in rows if r[key] == k]
            kw, kc, _, _ = score(sub_rows)
            summary[f"{key}:{k}"] = {"wer": kw, "cer": kc, "n": len(sub_rows)}
            print(f"  {k:12} WER {kw * 100:5.1f}%  CER {kc * 100:5.1f}%  (n={len(sub_rows)})")

    # Word substitutions & deletions + character substitutions
    w_sub, w_del, c_sub = Counter(), Counter(), Counter()
    for ref_words, hyp_words, chunks in zip(w_out.references, w_out.hypotheses, w_out.alignments):
        for ch in chunks:
            if ch.type == "substitute" and (ch.ref_end_idx - ch.ref_start_idx) == (ch.hyp_end_idx - ch.hyp_start_idx):
                for i in range(ch.ref_end_idx - ch.ref_start_idx):
                    w_sub[(ref_words[ch.ref_start_idx + i], hyp_words[ch.hyp_start_idx + i])] += 1
            elif ch.type == "delete":
                for i in range(ch.ref_start_idx, ch.ref_end_idx):
                    w_del[ref_words[i]] += 1
    for ref_chars, hyp_chars, chunks in zip(c_out.references, c_out.hypotheses, c_out.alignments):
        for ch in chunks:
            if ch.type == "substitute" and (ch.ref_end_idx - ch.ref_start_idx) == (ch.hyp_end_idx - ch.hyp_start_idx):
                for i in range(ch.ref_end_idx - ch.ref_start_idx):
                    rc, hc = ref_chars[ch.ref_start_idx + i], hyp_chars[ch.hyp_start_idx + i]
                    if rc != " " and hc != " ":
                        c_sub[(rc, hc)] += 1

    print("\ntop word substitutions (ref -> hyp):")
    for (r, h), n in w_sub.most_common(15):
        print(f"  {n:3}  {r} -> {h}")
    print("\ntop deleted words:")
    for w, n in w_del.most_common(10):
        print(f"  {n:3}  {w}")
    print("\ntop character substitutions (ref -> hyp):")
    for (r, h), n in c_sub.most_common(15):
        print(f"  {n:4}  {r} -> {h}")

    # OOV analysis (words in test speaker not spoken by any other speaker in manifest)
    if Path(a.manifest).exists():
        mrows = [r for r in read_csv(a.manifest) if r["usable"] == "1"]
        words_by_spk = {}
        for mr in mrows:
            words_by_spk.setdefault(mr["speaker"], set()).update(mr["text_norm"].split())
        iv_tot = iv_err = oov_tot = oov_err = 0
        for r, ref_words, chunks in zip(rows, w_out.references, w_out.alignments):
            other_vocab = set().union(*(v for spk, v in words_by_spk.items() if spk != r["speaker"]))
            wrong_idx = set()
            for ch in chunks:
                if ch.type in ("substitute", "delete"):
                    wrong_idx.update(range(ch.ref_start_idx, ch.ref_end_idx))
            for idx, word in enumerate(ref_words):
                is_oov = word not in other_vocab
                is_err = idx in wrong_idx
                if is_oov:
                    oov_tot += 1
                    oov_err += int(is_err)
                else:
                    iv_tot += 1
                    iv_err += int(is_err)
        if oov_tot and iv_tot:
            summary["oov"] = {"oov_words": oov_tot, "oov_err_rate": oov_err / oov_tot,
                              "iv_words": iv_tot, "iv_err_rate": iv_err / iv_tot}
            print(f"\nOOV analysis: in-vocab err {iv_err / iv_tot * 100:.1f}% ({iv_tot} words) | "
                  f"OOV err {oov_err / oov_tot * 100:.1f}% ({oov_tot} words)")

    # Per-utterance scoring + QC SNR join
    qc = load_qc(a.corpus)
    utt_rows = []
    for r in rows:
        uw = jiwer.wer(r["reference"], r["prediction"])
        uc = jiwer.cer(r["reference"], r["prediction"])
        wav_name = r["segment_id"].rsplit("_", 1)[0] + ".wav"
        q = qc.get(wav_name, {})
        utt_rows.append({
            "segment_id": r["segment_id"], "speaker": r["speaker"], "source": r["source"],
            "wer": round(uw, 4), "cer": round(uc, 4), "snr_db": q.get("snr_db", ""),
            "reference": r["reference"], "prediction": r["prediction"],
        })

    if qc:
        with_snr = [u for u in utt_rows if u["snr_db"] != ""]
        if with_snr:
            corr = pearson([u["snr_db"] for u in with_snr], [u["wer"] for u in with_snr])
            summary["snr_wer_pearson"] = corr
            print(f"\nacoustic quality (qc_report.csv): Pearson(SNR, WER) = {corr:+.3f} (n={len(with_snr)})")
            for label, lo, hi in [("< 35 dB", -999, 35), ("35-40 dB", 35, 40), ("> 40 dB", 40, 999)]:
                bucket = [u for u in with_snr if lo <= u["snr_db"] < hi]
                if bucket:
                    bw, bc, _, _ = score(bucket)
                    print(f"  SNR {label:8}: WER {bw * 100:5.1f}%  CER {bc * 100:5.1f}%  (n={len(bucket)})")

    # Curated examples table (best, 2 median, 2 worst)
    ordered = sorted(utt_rows, key=lambda u: (u["wer"], u["cer"]))
    n = len(ordered)
    picks = [ordered[0], ordered[n // 3], ordered[n // 2], ordered[int(n * 0.8)], ordered[-1]] if n >= 5 else ordered
    print("\ncurated examples (report table):")
    print("| Segment | Speaker | Reference | Prediction | WER | CER |")
    print("|---|---|---|---|---|---|")
    for u in picks:
        print(f"| {u['segment_id']} | {u['speaker']} | {u['reference']} | {u['prediction']} | "
              f"{u['wer'] * 100:.1f}% | {u['cer'] * 100:.1f}% |")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if a.errors:
        write_csv(a.errors, utt_rows, ["segment_id", "speaker", "source", "wer", "cer", "snr_db", "reference", "prediction"])


if __name__ == "__main__":
    main()
