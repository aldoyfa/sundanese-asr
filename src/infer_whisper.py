"""E8: Whisper Sundanese without any training on our data, scored on a fold's split.

    python src/infer_whisper.py --fold 1 --split test --out results/whisper_fold1_test.csv

Same CSV format as infer.py, so evaluate.py works on it. Default model:
saddadnabbil/whisper-medium-sundanese (Hugging Face), greedy decoding.
"""
import argparse
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import CORPUS, SR, read_audio, write_csv
from textnorm import normalize
from vocab import fold_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="saddadnabbil/whisper-medium-sundanese")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    rows, res = fold_rows(a.fold, a.split), []
    for r in rows:
        audio = read_audio(Path(a.corpus) / r["audio"], float(r["start"]), float(r["end"]))
        feats = proc(audio, sampling_rate=SR, return_tensors="pt").input_features.to(dev, model.dtype)
        with torch.no_grad():
            ids = model.generate(feats, language="sundanese", task="transcribe", max_new_tokens=200,
                                 no_repeat_ngram_size=5)
        res.append({"segment_id": r["segment_id"], "speaker": r["speaker"], "source": r["source"],
                    "reference": r["text_norm"], "prediction": normalize(proc.batch_decode(ids, skip_special_tokens=True)[0])})
    write_csv(a.out or f"results/whisper_fold{a.fold}_{a.split}.csv", res,
              ["segment_id", "speaker", "source", "reference", "prediction"])
    print(f"{len(res)} predictions written")


if __name__ == "__main__":
    main()
