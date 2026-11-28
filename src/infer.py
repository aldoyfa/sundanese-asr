"""Transcribe audio with a fine-tuned model.

    python src/infer.py --model outputs/fold1/best --audio a.wav b.wav
    python src/infer.py --model outputs/fold1/best --fold 1 --split test --out results/fold1_test.csv

--lm <file.arpa|.bin> turns on beam search with a KenLM n-gram (needs pyctcdecode + kenlm).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from common import CORPUS, SR, read_audio, write_csv


class Recognizer:
    def __init__(self, model_dir, lm=None, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Wav2Vec2Processor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(self.dev).eval()
        self.decoder = None
        if lm:
            from pyctcdecode import build_ctcdecoder
            vocab = self.proc.tokenizer.get_vocab()
            labels = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
            labels = ["" if t == "[PAD]" else " " if t == "|" else "⁇" if t == "[UNK]" else t for t in labels]
            self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm)

    @torch.no_grad()
    def transcribe(self, audio):
        x = self.proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_values.to(self.dev)
        logits = self.model(x).logits
        if self.decoder:
            return self.decoder.decode(torch.log_softmax(logits, -1)[0].cpu().numpy()).strip()
        return self.proc.batch_decode(logits.argmax(-1))[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm")
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--split", default="test")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out")
    a = ap.parse_args()
    rec = Recognizer(a.model, a.lm)
    for p in a.audio:
        print(f"{p}: {rec.transcribe(read_audio(p))}")
    if a.fold:
        from vocab import fold_rows
        rows = fold_rows(a.fold, a.split)
        res = [{"segment_id": r["segment_id"], "speaker": r["speaker"], "source": r["source"],
                "reference": r["text_norm"],
                "prediction": rec.transcribe(read_audio(Path(a.corpus) / r["audio"], float(r["start"]), float(r["end"])))}
               for r in rows]
        write_csv(a.out or f"results/fold{a.fold}_{a.split}.csv", res,
                  ["segment_id", "speaker", "source", "reference", "prediction"])
        print(f"{len(res)} predictions written")


if __name__ == "__main__":
    main()
