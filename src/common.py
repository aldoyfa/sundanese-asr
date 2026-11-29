"""Paths and audio helpers shared by the scripts."""
import csv
import os
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.environ.get("SUNDA_CORPUS", ROOT.parent / "sundanese-corpus"))
MANIFEST = ROOT / "data" / "manifest.csv"
SPLITS = ROOT / "data" / "splits"
SR = 16000


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_audio(path, start=0.0, end=None):
    """Float32 mono 16 kHz samples of path[start:end] (seconds)."""
    import numpy as np
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2), path
        w.setpos(int(start * SR))
        n = w.getnframes() - int(start * SR) if end is None else int((end - start) * SR)
        return np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
