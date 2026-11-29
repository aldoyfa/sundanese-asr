"""Fine-tune wav2vec 2.0 (XLS-R or Indonesian XLS-R) with CTC on one fold.

    python src/train.py --fold 1 --out outputs/fold1 --lr 3e-4 --epochs 30

Train/validation/test speakers come from data/splits/fold{k}.csv; the vocabulary is
built from the training text only. The best checkpoint (lowest validation WER) is
saved to <out>/best together with the processor and run_info.json.
"""
import argparse
import json
import math
import platform
import random
from pathlib import Path

import jiwer
import numpy as np
import torch
import transformers
from transformers import (EarlyStoppingCallback, Trainer, TrainingArguments, Wav2Vec2CTCTokenizer,
                          Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor)

from common import CORPUS, MANIFEST, SR, read_audio, read_csv
from vocab import build_vocab, fold_rows


class Segments(torch.utils.data.Dataset):
    def __init__(self, rows, processor, roots, augment=False):
        self.rows, self.proc, self.roots, self.augment = rows, processor, roots, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        a = read_audio(self.roots[r.get("root") or "own"] / r["audio"], float(r["start"]), float(r["end"]))
        if self.augment:
            a = augment_audio(a)
        x = self.proc.feature_extractor(a, sampling_rate=SR).input_values[0]
        return {"input_values": x, "labels": self.proc.tokenizer(r["text_norm"]).input_ids}


def augment_audio(a):
    """Speed perturbation (0.9-1.1x) and white noise at 15-30 dB SNR, each with p=0.5."""
    if random.random() < 0.5:
        f = random.choice([0.9, 1.1])
        a = np.interp(np.arange(0, len(a) - 1, f), np.arange(len(a)), a).astype(np.float32)
    if random.random() < 0.5:
        snr = random.uniform(15, 30)
        noise = np.random.randn(len(a)).astype(np.float32)
        a = a + noise * np.sqrt((a ** 2).mean() / 10 ** (snr / 10) + 1e-12)
    return a


class Collator:
    def __init__(self, processor):
        self.p = processor

    def __call__(self, feats):
        batch = self.p.feature_extractor.pad([{"input_values": f["input_values"]} for f in feats],
                                             padding=True, return_tensors="pt")
        labels = self.p.tokenizer.pad({"input_ids": [f["labels"] for f in feats]}, padding=True,
                                      return_tensors="pt")["input_ids"]
        batch["labels"] = labels.masked_fill(labels == self.p.tokenizer.pad_token_id, -100)
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--manifest", default=str(MANIFEST), help="manifest CSV for train/val text")
    ap.add_argument("--extra", help="extra training manifest, e.g. data/manifest_k04.csv (train only)")
    ap.add_argument("--k04", default="", help="folder of group 4's corpus (for --extra)")
    ap.add_argument("--model", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.1, help="warmup fraction of total steps")
    ap.add_argument("--weight-decay", type=float, default=0.005)
    ap.add_argument("--layerdrop", type=float, default=0.1)
    ap.add_argument("--mask-time-prob", type=float, default=0.075)
    ap.add_argument("--mask-feature-prob", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=6, help="early stopping patience in epochs (0 = off)")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-freeze-feature-encoder", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from last checkpoint in <out>/checkpoints")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train = fold_rows(a.fold, "train", a.manifest)
    val = fold_rows(a.fold, "val", a.manifest)
    if a.extra:
        train += [r for r in read_csv(a.extra) if r["usable"] == "1"]
    roots = {"own": Path(a.corpus), "k04": Path(a.k04)}
    train_min = sum(float(r["duration"]) for r in train) / 60
    val_min = sum(float(r["duration"]) for r in val) / 60
    print(f"fold {a.fold} | model={a.model} | train {len(train)} ({train_min:.1f} min) | val {len(val)} ({val_min:.1f} min)")

    vocab = build_vocab(r["text_norm"] for r in train)
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
    tok = Wav2Vec2CTCTokenizer(str(out / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=True)
    proc = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)

    model = Wav2Vec2ForCTC.from_pretrained(
        a.model,
        attention_dropout=0.1,
        hidden_dropout=0.1,
        feat_proj_dropout=0.05,
        layerdrop=a.layerdrop,
        mask_time_prob=a.mask_time_prob,
        mask_feature_prob=a.mask_feature_prob,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        pad_token_id=tok.pad_token_id,
        vocab_size=len(tok),
        ignore_mismatched_sizes=True,
    )
    if not a.no_freeze_feature_encoder:
        model.freeze_feature_encoder()
    model.gradient_checkpointing_enable()

    def metrics(pred):
        ids = pred.predictions.argmax(-1)
        label_ids = np.where(pred.label_ids == -100, tok.pad_token_id, pred.label_ids)
        hyp, ref = tok.batch_decode(ids), tok.batch_decode(label_ids, group_tokens=False)
        keep = [i for i, r in enumerate(ref) if r.strip()]
        return {"wer": jiwer.wer([ref[i] for i in keep], [hyp[i] for i in keep]),
                "cer": jiwer.cer([ref[i] for i in keep], [hyp[i] for i in keep])}

    eff_batch = max(1, a.batch * a.grad_accum)
    steps_per_epoch = max(1, math.ceil(len(train) / eff_batch))
    total_steps = a.max_steps if a.max_steps > 0 else int(steps_per_epoch * a.epochs)
    warmup_steps = int(total_steps * a.warmup) if a.warmup < 1 else int(a.warmup)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        weight_decay=a.weight_decay,
        max_grad_norm=1.0,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=10,
        report_to="none",
        seed=a.seed,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        dataloader_num_workers=a.workers,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=a.patience)] if a.patience > 0 else None
    trainer = Trainer(
        model=model,
        args=args,
        data_collator=Collator(proc),
        compute_metrics=metrics,
        train_dataset=Segments(train, proc, roots, a.augment),
        eval_dataset=Segments(val, proc, roots),
        callbacks=callbacks,
    )

    ckpts = list((out / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if a.resume and ckpts else None)
    trainer.save_model(str(out / "best"))
    proc.save_pretrained(str(out / "best"))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")

    eval_logs = [e for e in trainer.state.log_history if "eval_wer" in e]
    best_eval = min(eval_logs, key=lambda e: e["eval_wer"]) if eval_logs else {}
    run_info = {
        "args": vars(a),
        "train_segments": len(train),
        "train_minutes": round(train_min, 2),
        "val_segments": len(val),
        "val_minutes": round(val_min, 2),
        "vocab_size": len(tok),
        "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        "best_val": best_eval,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "jiwer": getattr(jiwer, "__version__", "unknown"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    print(f"saved {out / 'best'} | best val WER={best_eval.get('eval_wer', -1) * 100:.1f}%")


if __name__ == "__main__":
    main()
