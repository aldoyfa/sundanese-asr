"""Align prepared speaker scripts (../scripts/*.md, ../scripts-s05/*RealTranscript.txt)
to ASR draft segments in data/manifest.csv -> data/corrections/00_script_aligned.csv.

    python src/align_scripts.py [--dry-run] [--min-sim 0.35]

Only segments with clean monotonic alignment are written; segments already containing
[NAME] or [unclear] are left untouched so privacy/QC filtering stays intact.
"""
import argparse
import difflib
import re
from collections import defaultdict
from pathlib import Path

from common import MANIFEST, ROOT, read_csv, write_csv
from textnorm import normalize

SCRIPTS_DIR = ROOT.parent / "scripts"
S05_DIR = ROOT.parent / "scripts-s05"
OUT = ROOT / "data" / "corrections" / "00_script_aligned.csv"

SPEAKER_MD = {
    "S01": SCRIPTS_DIR / "AP.md",
    "S02": SCRIPTS_DIR / "BI.md",
    "S03": SCRIPTS_DIR / "KA.md",
    "S04": SCRIPTS_DIR / "RS.md",
    "S06": SCRIPTS_DIR / "DR.md",
}
TOPIC_RE = re.compile(r"(?:^#+\s*|\*\*)(T0\d)\b")
SPEAKER_PREFIX_RE = re.compile(r"^\*\*([^:*]+?):?\*\*:?\s*")


def parse_md_full(path):
    """Return full speaker text from a markdown script (stripping headings & Pewawancara lines)."""
    lines = []
    skip_interviewer = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if TOPIC_RE.search(line):
            skip_interviewer = False
            continue
        if line.startswith("#"):
            continue
        m_spk = SPEAKER_PREFIX_RE.match(line)
        if m_spk:
            who = m_spk.group(1).strip().lower()
            if "pewawancara" in who or "interviewer" in who:
                skip_interviewer = True
                continue
            skip_interviewer = False
            line = line[m_spk.end():].strip()
        elif skip_interviewer:
            continue
        line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
        if line:
            lines.append(line)
    return " ".join(lines)


def resolve_brackets(script_text, asr_text):
    """Resolve template brackets like [énjing/siang/sonten] by matching against ASR text."""
    asr_norm = normalize(asr_text)
    asr_toks = set(asr_norm.split())

    def repl(m):
        inner = m.group(1).strip()
        if "/" in inner:
            opts = [o.strip() for o in inner.split("/") if o.strip()]
            best = max(opts, key=lambda o: max((difflib.SequenceMatcher(None, normalize(o), w).ratio()
                                                for w in asr_toks), default=0.0))
            return best
        return ""

    return re.sub(r"\[([^\]]+)\]", repl, script_text)


def align_words(asr_words, script_words):
    """Monotonic word alignment combining exact SequenceMatcher blocks + fuzzy local anchors."""
    sm = difflib.SequenceMatcher(None, asr_words, script_words, autojunk=False)
    anchor = {}
    blocks = sm.get_matching_blocks()
    for a, b, n in blocks:
        for k in range(n):
            anchor[b + k] = a + k

    # Refine gaps between exact anchors with fuzzy word matches (>= 0.72 similarity)
    prev_a = prev_b = 0
    for a, b, n in blocks:
        gap_a = asr_words[prev_a:a]
        gap_b = script_words[prev_b:b]
        if gap_a and gap_b and len(gap_a) <= 40 and len(gap_b) <= 40:
            cur_ai = 0
            for bj, sw in enumerate(gap_b):
                if len(sw) < 4:
                    continue
                best_r, best_ai = 0.0, None
                for ai in range(cur_ai, min(len(gap_a), cur_ai + 12)):
                    r = difflib.SequenceMatcher(None, gap_a[ai], sw).ratio()
                    if r > best_r:
                        best_r, best_ai = r, ai
                if best_r >= 0.72 and best_ai is not None:
                    anchor[prev_b + bj] = prev_a + best_ai
                    cur_ai = best_ai + 1
        prev_a, prev_b = a + n, b + n
    return anchor


def align_file(script_raw, segs):
    """Align script text to ordered segments of one audio file. Returns list of (seg, aligned_text, sim)."""
    asr_joined = " ".join(s["text_norm"] for s in segs)
    script_resolved = resolve_brackets(script_raw, asr_joined)
    sw = normalize(script_resolved).split()
    if not sw:
        return []

    asr_words, owner = [], []
    for i, s in enumerate(segs):
        toks = s["text_norm"].split()
        for w in toks:
            asr_words.append(w)
            owner.append(i)
    if not asr_words:
        return []

    anchor = align_words(asr_words, sw)
    if len(anchor) < 3:
        return [(s, s["text"], 0.0) for s in segs]

    keys = sorted(anchor)
    first_k, last_k = keys[0], keys[-1]
    # Bound leading/trailing script words to match ASR words before first_k / after last_k
    start_j = max(0, first_k - anchor[first_k] - 2)
    end_j = min(len(sw), last_k + (len(asr_words) - 1 - anchor[last_k]) + 3)

    chunks = [[] for _ in segs]
    for j in range(start_j, end_j):
        if j in anchor:
            ai = anchor[j]
        else:
            prev = max((k for k in keys if k < j), default=None)
            nxt = min((k for k in keys if k > j), default=None)
            lo = anchor[prev] if prev is not None else 0
            hi = anchor[nxt] if nxt is not None else len(asr_words) - 1
            p_idx = prev if prev is not None else start_j - 1
            n_idx = nxt if nxt is not None else end_j
            frac = (j - p_idx) / max(1, n_idx - p_idx)
            ai = int(round(lo + (hi - lo) * frac))
        ai = max(0, min(len(owner) - 1, ai))
        chunks[owner[ai]].append(sw[j])

    out = []
    for s, words in zip(segs, chunks):
        aligned = " ".join(words).strip()
        sim = difflib.SequenceMatcher(None, s["text_norm"], aligned).ratio() if aligned else 0.0
        out.append((s, aligned, sim))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-sim", type=float, default=0.35, help="min char similarity to accept non-S05 alignment")
    a = ap.parse_args()

    rows = read_csv(MANIFEST)
    by_file = defaultdict(list)
    for r in rows:
        stem = Path(r["audio"]).stem
        by_file[stem].append(r)

    scripts_by_stem = {}
    for spk, md_path in SPEAKER_MD.items():
        if md_path.exists():
            full_text = parse_md_full(md_path)
            for stem in by_file:
                if stem.startswith(f"{spk}_"):
                    scripts_by_stem[stem] = full_text
    for txt_path in sorted(S05_DIR.glob("S05_*_ExportTranscript.txt")):
        stem = txt_path.name.replace("_ExportTranscript.txt", "")
        raw_lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
        scripts_by_stem[stem] = " ".join(l.strip() for l in raw_lines[1:] if l.strip())

    accepted, skipped_low, skipped_tag = [], [], 0
    for stem in sorted(scripts_by_stem):
        segs = by_file.get(stem)
        if not segs:
            continue
        segs = sorted(segs, key=lambda r: float(r["start"]))
        aligned_list = align_file(scripts_by_stem[stem], segs)
        file_ok = 0
        min_sim = 0.30 if stem.startswith("S05_") else a.min_sim
        for s, text, sim in aligned_list:
            if "[NAME]" in s["text"] or "[unclear]" in s["text"]:
                skipped_tag += 1
                continue
            asr_n = max(1, len(s["text_norm"].split()))
            ali_n = len(text.split())
            ratio_ok = 0.4 <= (ali_n / asr_n) <= 2.2
            if text and sim >= min_sim and ratio_ok:
                accepted.append({"segment_id": s["segment_id"], "text": text})
                file_ok += 1
            else:
                skipped_low.append((s["segment_id"], sim, s["text_norm"][:60], text[:60]))
        avg_sim = sum(x[2] for x in aligned_list) / max(1, len(aligned_list))
        print(f"{stem}: {file_ok:2d}/{len(segs):2d} accepted (avg sim {avg_sim:.2f})")

    print(f"\nTOTAL accepted: {len(accepted)} | skipped (low sim/ratio): {len(skipped_low)} | untouched ([NAME]/[unclear]): {skipped_tag}")
    if skipped_low:
        print("\nSample skipped segments:")
        for sid, sim, old, new in skipped_low[:10]:
            print(f"  {sid} (sim={sim:.2f})\n    asr: {old}\n    scr: {new}")

    if not a.dry_run:
        write_csv(OUT, sorted(accepted, key=lambda r: r["segment_id"]), ["segment_id", "text"])
        print(f"\nwrote {len(accepted)} aligned transcripts -> {OUT}")


if __name__ == "__main__":
    main()
