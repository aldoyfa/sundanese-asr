"""Write a fold's training text and build a 4-gram KenLM model (needs `lmplz` on PATH).

    python src/build_lm.py --fold 1 --out outputs/fold1 [--extra data/manifest_k04.csv]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from common import MANIFEST, read_csv
from vocab import fold_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--extra", help="extra training manifest (e.g. data/manifest_k04.csv) to include in LM")
    ap.add_argument("--order", type=int, default=4)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = [r["text_norm"] for r in fold_rows(a.fold, "train", a.manifest)]
    if a.extra:
        texts += [r["text_norm"] for r in read_csv(a.extra) if r["usable"] == "1"]

    txt = out / "lm_train.txt"
    txt.write_text("\n".join(texts) + "\n", encoding="utf-8")
    if not shutil.which("lmplz"):
        raise SystemExit(f"{txt} written ({len(texts)} lines), but `lmplz` is not on PATH")
    with open(txt, "rb") as src, open(out / "lm.arpa", "wb") as dst:
        subprocess.run(["lmplz", "-o", str(a.order), "--discount_fallback"], stdin=src, stdout=dst, check=True)
    print(f"wrote {out / 'lm.arpa'} from {len(texts)} lines")


if __name__ == "__main__":
    main()
