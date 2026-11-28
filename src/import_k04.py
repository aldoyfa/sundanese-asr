"""Import group 4's corpus (Google Drive folder `dataset_K04`) as extra training data.

    python src/import_k04.py --k04 /content/dataset_K04

Their layout: audio/<S..>/<file>.wav (already cut per utterance), annotation/annotation_<S..>.csv
(File, Transkripsi, ...) and metadata/metadata_<S..>.csv (Gender, Quality, ...). Their speaker
ids (S01-S11) clash with ours, so speakers become K04_S01 ... K04_S11. The folder S01_S02
holds two speakers; the speaker is taken from the file name. Segments marked Reject are
skipped. Output: data/manifest_k04.csv (same columns as manifest.csv, root=k04, audio relative
to the K04 folder). These rows are only ever used for training, never for validation or test.
"""
import argparse
import re
import wave
from pathlib import Path

from common import ROOT, read_csv, write_csv
from textnorm import normalize

OUT = ROOT / "data" / "manifest_k04.csv"
FIELDS = ["segment_id", "speaker", "gender", "source", "audio", "start", "end", "duration",
          "text", "text_norm", "corrected", "usable", "root"]
KEY_RE = re.compile(r"(S\d+)_(T\d+)_0*(\d+)\.wav$", re.I)


def key(name):
    m = KEY_RE.search(name.strip())
    return (m.group(1).upper(), m.group(2).upper(), int(m.group(3))) if m else None


def clean_rows(path):
    rows = read_csv(path)       # utf-8-sig is not needed: DictReader keys are stripped below
    return [{(k or "").strip().lstrip("﻿"): (v or "").strip() for k, v in r.items()} for r in rows]


def duration(path):
    try:
        with wave.open(str(path), "rb") as w:
            ok = (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            return w.getnframes() / w.getframerate() if ok else None
    except (wave.Error, EOFError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k04", required=True)
    root = Path(ap.parse_args().k04)
    audio = {}
    for p in (root / "audio").rglob("*"):
        if p.is_file() and p.suffix.lower() == ".wav" and key(p.name):
            audio[key(p.name)] = p
    meta = {}
    for f in sorted((root / "metadata").glob("metadata_*.csv")):
        for r in clean_rows(f):
            if key(r.get("File", "")):
                meta[key(r["File"])] = r
    rows, skipped = [], {"no audio": 0, "reject": 0, "bad format": 0, "empty text": 0}
    for f in sorted((root / "annotation").glob("annotation_*.csv")):
        for r in clean_rows(f):
            k = key(r.get("File", ""))
            if not k:
                continue
            if k not in audio:
                skipped["no audio"] += 1
                continue
            m = meta.get(k, {})
            if m.get("Quality", "").lower() == "reject":
                skipped["reject"] += 1
                continue
            dur = duration(audio[k])
            if dur is None:
                skipped["bad format"] += 1
                continue
            text = r.get("Transkripsi", "").strip('" ')
            norm = normalize(text)
            if not norm:
                skipped["empty text"] += 1
                continue
            spk = f"K04_{k[0]}"
            rows.append({
                "segment_id": f"K04_{k[0]}_{k[1]}_{k[2]:04d}", "speaker": spk, "gender": m.get("Gender", ""),
                "source": "spontaneous", "audio": str(audio[k].relative_to(root)), "start": "0.000",
                "end": f"{dur:.3f}", "duration": f"{dur:.3f}", "text": text, "text_norm": norm,
                "corrected": 0, "usable": int(dur >= 1.0), "root": "k04"})
    write_csv(OUT, rows, FIELDS)
    spk = sorted({r["speaker"] for r in rows})
    print(f"{len(rows)} segments, {sum(float(r['duration']) for r in rows) / 60:.1f} min, "
          f"{len(spk)} speakers: {', '.join(spk)}")
    print("skipped:", skipped)


if __name__ == "__main__":
    main()
