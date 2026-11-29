"""Transcribe audio with a fine-tuned or pretrained wav2vec 2.0 CTC model.

    python src/infer.py --model outputs/fold1/best --audio a.wav b.wav
    python src/infer.py --model outputs/fold1/best --fold 1 --split test --out results/fold1_test.csv
    python src/infer.py --model indonesian-nlp/wav2vec2-large-xlsr-indonesian --fold 1 --split test

--lm <file.arpa|.bin> turns on beam search with a KenLM n-gram (needs pyctcdecode + kenlm).
"""
import argparse
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from common import CORPUS, MANIFEST, SR, read_audio, write_csv
from textnorm import normalize


class Recognizer:
    def __init__(self, model_dir, lm=None, beam_width=100, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Wav2Vec2Processor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(self.dev).eval()
        self.beam_width = beam_width
        self.decoder = None
        if lm:
            from pyctcdecode import build_ctcdecoder
            vocab = self.proc.tokenizer.get_vocab()
            pad = self.proc.tokenizer.pad_token
            unk = self.proc.tokenizer.unk_token
            delim = getattr(self.proc.tokenizer, "word_delimiter_token", "|")
            labels = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
            labels = ["" if t == pad else " " if t == delim else "⁇" if t == unk else t for t in labels]
            self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm)

    @torch.no_grad()
    def transcribe(self, audio):
        x = self.proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_values.to(self.dev)
        logits = self.model(x).logits
        if self.decoder:
            text = self.decoder.decode(torch.log_softmax(logits, -1)[0].cpu().numpy(), beam_width=self.beam_width)
        else:
            text = self.proc.batch_decode(logits.argmax(-1))[0]
        return normalize(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out")
    a = ap.parse_args()

    rec = Recognizer(a.model, a.lm, beam_width=a.beam_width)
    for p in a.audio:
        print(f"{p}: {rec.transcribe(read_audio(p))}")
    if a.fold:
        from vocab import fold_rows
        rows = fold_rows(a.fold, a.split, a.manifest)
        res = []
        for idx, r in enumerate(rows, 1):
            audio = read_audio(Path(a.corpus) / r["audio"], float(r["start"]), float(r["end"]))
            res.append({
                "segment_id": r["segment_id"],
                "speaker": r["speaker"],
                "source": r["source"],
                "reference": r["text_norm"],
                "prediction": rec.transcribe(audio),
            })
            if idx % 50 == 0 or idx == len(rows):
                print(f"  decoded {idx}/{len(rows)}", flush=True)
        out_path = a.out or f"results/fold{a.fold}_{a.split}.csv"
        write_csv(out_path, res, ["segment_id", "speaker", "source", "reference", "prediction"])
        print(f"{len(res)} predictions written -> {out_path}")


if __name__ == "__main__":
    main()
