"""Gradio demo: upload, record, or pick an example Sundanese clip to transcribe.

    python demo/app.py --model outputs/fold1/best [--lm outputs/fold1/lm.arpa] [--examples a.wav b.wav]
"""
import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from infer import Recognizer  # noqa: E402


def to_16k_mono(sr, a):
    if np.issubdtype(a.dtype, np.integer):
        a = a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    else:
        a = a.astype(np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != 16000 and len(a) > 0:
        n_out = max(1, int(round(len(a) * 16000 / sr)))
        a = np.interp(np.linspace(0, len(a) - 1, n_out), np.arange(len(a)), a).astype(np.float32)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm")
    ap.add_argument("--examples", nargs="*", default=[], help="optional .wav files shown as one-click demo examples")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()

    rec = Recognizer(a.model, a.lm)
    examples = [[p] for p in a.examples if Path(p).exists()] or None

    gr.Interface(
        fn=lambda x: rec.transcribe(to_16k_mono(*x)) if x is not None else "",
        inputs=gr.Audio(sources=["upload", "microphone"], label="Audio bahasa Sunda (16 kHz / bebas)"),
        outputs=gr.Textbox(label="Transkripsi", lines=3),
        examples=examples,
        title="ASR Bahasa Sunda (wav2vec 2.0 + CTC)",
        description="Unggah atau rekam ucapan bahasa Sunda (durasi terbaik 2–15 detik).",
    ).launch(share=a.share)


if __name__ == "__main__":
    main()
