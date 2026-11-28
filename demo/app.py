"""Gradio demo: upload or record Sundanese speech, get the transcript.

    python demo/app.py --model outputs/fold1/best [--lm outputs/fold1/lm.arpa]
"""
import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from infer import Recognizer  # noqa: E402


def to_16k_mono(sr, a):
    a = a.astype(np.float32)
    if a.dtype != np.float32 or np.abs(a).max() > 1.5:
        a = a / 32768
    if a.ndim > 1:
        a = a.mean(1)
    if sr != 16000:
        a = np.interp(np.linspace(0, len(a) - 1, int(len(a) * 16000 / sr)), np.arange(len(a)), a).astype(np.float32)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    rec = Recognizer(a.model, a.lm)
    gr.Interface(
        fn=lambda x: rec.transcribe(to_16k_mono(*x)) if x else "",
        inputs=gr.Audio(sources=["upload", "microphone"], label="Audio bahasa Sunda"),
        outputs=gr.Textbox(label="Transkripsi"),
        title="ASR Bahasa Sunda (wav2vec 2.0)",
        description="Ucapan pendek (sampai sekitar 15 detik) memberikan hasil terbaik.",
    ).launch(share=a.share)


if __name__ == "__main__":
    main()
