"""Speaker-independent 5-fold split -> data/splits/fold{k}.csv and docs/splits.md.

Each fold tests on two speakers (one male, one female where possible), validates on one
other speaker and trains on the remaining seven. Every speaker is a test speaker once.
"""
from collections import defaultdict

from common import MANIFEST, ROOT, SPLITS, read_csv, write_csv

TEST = {1: ["S01", "S06"], 2: ["S02", "S07"], 3: ["S03", "S08"], 4: ["S04", "S09"], 5: ["S05", "S10"]}
VAL = {1: "S07", 2: "S06", 3: "S05", 4: "S10", 5: "S01"}


def main():
    rows = [r for r in read_csv(MANIFEST) if r["usable"] == "1"]
    lines = ["# Data splits", "", "Speaker-independent 5-fold split (see `src/split.py`). "
             "Minutes count usable segments only.", "",
             "| Fold | Test speakers | Validation | Train speakers | Train min | Val min | Test min |",
             "|---|---|---|---|---|---|---|"]
    for k in TEST:
        mins, out = defaultdict(float), []
        for r in rows:
            sp = r["speaker"]
            part = "test" if sp in TEST[k] else "val" if sp == VAL[k] else "train"
            mins[part] += float(r["duration"]) / 60
            out.append({"segment_id": r["segment_id"], "speaker": sp, "split": part})
        assert not set(TEST[k]) & {VAL[k]}
        write_csv(SPLITS / f"fold{k}.csv", out, ["segment_id", "speaker", "split"])
        train = sorted({o["speaker"] for o in out if o["split"] == "train"})
        lines.append(f"| {k} | {' + '.join(TEST[k])} | {VAL[k]} | {', '.join(train)} | "
                     f"{mins['train']:.1f} | {mins['val']:.1f} | {mins['test']:.1f} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "splits.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
