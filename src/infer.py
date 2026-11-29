"""Transcribe audio with a fine-tuned or pretrained wav2vec 2.0 CTC model.

    python src/infer.py --model outputs/fold1/best --audio a.wav b.wav
    python src/infer.py --model outputs/fold1/best --fold 1 --split test --out results/fold1_test.csv
    python src/infer.py --model indonesian-nlp/wav2vec2-large-xlsr-indonesian --fold 1 --split test

--lm <file.arpa> enables beam search with a KenLM n-gram (uses pyctcdecode+kenlm if
available, otherwise falls back to a built-in pure-Python ARPA CTC prefix beam decoder).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from common import CORPUS, MANIFEST, SR, read_audio, write_csv
from textnorm import normalize


def _logaddexp(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


class ArpaLM:
    """Minimal ARPA n-gram scorer (log-base-e) for CTC prefix beam search."""

    def __init__(self, arpa_path):
        self.probs = {}
        self.backoffs = {}
        self.order = 1
        ln10 = math.log(10.0)
        cur_n = 0
        with open(arpa_path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("\\") and line.endswith("-grams:"):
                    cur_n = int(line[1:line.index("-")])
                    self.order = max(self.order, cur_n)
                    continue
                if line.startswith("\\end\\"):
                    break
                if cur_n == 0:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                p = float(parts[0]) * ln10
                ng = tuple(parts[1].split())
                self.probs[ng] = p
                if len(parts) >= 3:
                    self.backoffs[ng] = float(parts[2]) * ln10
        self.unk = self.probs.get(("<unk>",), -10.0 * ln10)

    def score_word(self, history, word):
        ctx = history[-(self.order - 1):] if self.order > 1 else ()
        bo = 0.0
        while True:
            ng = ctx + (word,)
            if ng in self.probs:
                return bo + self.probs[ng]
            if not ctx:
                return bo + self.unk
            bo += self.backoffs.get(ctx, 0.0)
            ctx = ctx[1:]


class ArpaBeamDecoder:
    """CTC prefix beam search with ARPA n-gram language model rescoring."""

    def __init__(self, labels, arpa_path, alpha=0.5, beta=1.0, top_k=6):
        self.labels = labels
        self.blank_id = labels.index("")
        self.lm = ArpaLM(arpa_path)
        self.alpha = alpha
        self.beta = beta
        self.top_k = top_k

    def decode(self, log_probs, beam_width=50):
        # beams: prefix_str -> (p_blank, p_nonblank, lm_score, history_tuple)
        beams = {"": (0.0, -math.inf, 0.0, ("<s>",))}
        n_vocab = log_probs.shape[1]
        k = min(self.top_k, n_vocab)

        for t in range(log_probs.shape[0]):
            frame = log_probs[t]
            top_ids = np.argpartition(frame, -k)[-k:]
            nxt = {}

            for prefix, (pb, pnb, lm_s, hist) in beams.items():
                p_tot = _logaddexp(pb, pnb)
                last_c = prefix[-1] if prefix else ""

                for idx in top_ids:
                    lp = float(frame[idx])
                    if idx == self.blank_id:
                        nb, nnb, nlm, nh = nxt.get(prefix, (-math.inf, -math.inf, lm_s, hist))
                        nxt[prefix] = (_logaddexp(nb, p_tot + lp), nnb, nlm, nh)
                        continue

                    c = self.labels[idx]
                    if c == "⁇":
                        continue
                    if c == " " and (not prefix or last_c == " "):
                        continue

                    if c == last_c:
                        # Repeated char without blank stays on same prefix
                        nb, nnb, nlm, nh = nxt.get(prefix, (-math.inf, -math.inf, lm_s, hist))
                        nxt[prefix] = (nb, _logaddexp(nnb, pnb + lp), nlm, nh)
                        # Repeated char after blank extends prefix
                        if pb > -math.inf:
                            new_p = prefix + c
                            nb2, nnb2, nlm2, nh2 = nxt.get(new_p, (-math.inf, -math.inf, lm_s, hist))
                            nxt[new_p] = (nb2, _logaddexp(nnb2, pb + lp), nlm2, nh2)
                    else:
                        new_p = prefix + c
                        new_lm, new_h = lm_s, hist
                        if c == " ":
                            word = prefix.rsplit(" ", 1)[-1]
                            if word:
                                new_lm = lm_s + self.alpha * self.lm.score_word(hist, word) + self.beta
                                new_h = (hist + (word,))[-(self.lm.order - 1):]
                        nb2, nnb2, _, _ = nxt.get(new_p, (-math.inf, -math.inf, new_lm, new_h))
                        nxt[new_p] = (nb2, _logaddexp(nnb2, p_tot + lp), new_lm, new_h)

            if len(nxt) > beam_width:
                beams = dict(sorted(nxt.items(),
                                    key=lambda kv: _logaddexp(kv[1][0], kv[1][1]) + kv[1][2],
                                    reverse=True)[:beam_width])
            else:
                beams = nxt

        best_text, best_score = "", -math.inf
        for prefix, (pb, pnb, lm_s, hist) in beams.items():
            text = prefix.strip()
            final_lm = lm_s
            if text and not prefix.endswith(" "):
                word = text.rsplit(" ", 1)[-1]
                final_lm += self.alpha * self.lm.score_word(hist, word) + self.beta
                hist = (hist + (word,))[-(self.lm.order - 1):]
            final_lm += self.alpha * self.lm.score_word(hist, "</s>")
            sc = _logaddexp(pb, pnb) + final_lm
            if sc > best_score:
                best_score, best_text = sc, text
        return best_text


class Recognizer:
    def __init__(self, model_dir, lm=None, beam_width=50, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Wav2Vec2Processor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(self.dev).eval()
        self.beam_width = beam_width
        self.decoder = None
        if lm:
            vocab = self.proc.tokenizer.get_vocab()
            pad = self.proc.tokenizer.pad_token
            unk = self.proc.tokenizer.unk_token
            delim = getattr(self.proc.tokenizer, "word_delimiter_token", "|")
            labels = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
            labels = ["" if t == pad else " " if t == delim else "⁇" if t == unk else t for t in labels]
            try:
                import kenlm  # noqa: F401
                from pyctcdecode import build_ctcdecoder
                assert hasattr(kenlm, "Model")
                self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm)
            except Exception:
                self.decoder = ArpaBeamDecoder(labels, lm)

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
    ap.add_argument("--beam-width", type=int, default=50)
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
