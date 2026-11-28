"""Write a fold's training text and build a 4-gram KenLM model (needs `lmplz` on PATH).

    python src/build_lm.py --fold 1 --out outputs/fold1
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from vocab import fold_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    txt = out / "lm_train.txt"
    txt.write_text("\n".join(r["text_norm"] for r in fold_rows(a.fold, "train")) + "\n", encoding="utf-8")
    if not shutil.which("lmplz"):
        raise SystemExit(f"{txt} written, but `lmplz` (KenLM) is not installed; build KenLM to continue")
    with open(txt, "rb") as src, open(out / "lm.arpa", "wb") as dst:
        subprocess.run(["lmplz", "-o", str(a.order), "--discount_fallback"], stdin=src, stdout=dst, check=True)
    print("wrote", out / "lm.arpa")


if __name__ == "__main__":
    main()
