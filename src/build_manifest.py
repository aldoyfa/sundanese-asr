"""Build data/manifest.csv from the Phase 1 corpus, applying manual corrections.

    python src/build_manifest.py [--corpus ../sundanese-corpus] [--ignore-corrections]

Corrections live in data/corrections/<annotator>.csv (segment_id,text), written by
correct_server.py. Where two files fix the same segment, the later file name wins.
A segment is `usable` when its normalised text is non-empty, has no [unclear] or [NAME]
tags (since [NAME] audio is not muted), and is between 1.0 s and 20.0 s long.
"""
import argparse

from common import CORPUS, MANIFEST, ROOT, read_csv, write_csv
from textnorm import normalize

FIELDS = ["segment_id", "speaker", "gender", "source", "audio", "start", "end", "duration",
          "text", "text_norm", "corrected", "usable"]
READ_SPEAKERS = {"S09", "S10"}
EXCLUDE_TAGS = ("[unclear]", "[NAME]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out", default=str(MANIFEST))
    ap.add_argument("--ignore-corrections", action="store_true",
                    help="skip data/corrections/*.csv (for raw-vs-cleaned experiment)")
    a = ap.parse_args()

    fixes = {}
    if not a.ignore_corrections:
        for f in sorted((ROOT / "data" / "corrections").glob("*.csv")):
            fixes.update({r["segment_id"]: r["text"] for r in read_csv(f)})

    rows = []
    for r in read_csv(f"{a.corpus}/annotation/annotation.csv"):
        text = fixes.get(r["segment_id"], r["transcript"])
        norm = normalize(text)
        dur = float(r["end"]) - float(r["start"])
        has_excluded = any(tag in text for tag in EXCLUDE_TAGS)
        rows.append({
            "segment_id": r["segment_id"], "speaker": r["speaker"], "gender": r["gender"],
            "source": "read" if r["speaker"] in READ_SPEAKERS else "spontaneous",
            "audio": f"audio/{r['speaker']}/{r['file']}", "start": r["start"], "end": r["end"],
            "duration": f"{dur:.3f}", "text": text, "text_norm": norm,
            "corrected": int(r["segment_id"] in fixes),
            "usable": int(bool(norm) and not has_excluded and 1.0 <= dur <= 20.0),
        })
    write_csv(a.out, rows, FIELDS)
    ok = [r for r in rows if r["usable"]]
    print(f"{len(rows)} segments, {len(ok)} usable "
          f"({sum(float(r['duration']) for r in ok) / 60:.1f} min), "
          f"{sum(r['corrected'] == 1 for r in rows)} corrected -> {a.out}")


if __name__ == "__main__":
    main()
