# Sundanese ASR (wav2vec 2.0 + CTC)

Automatic Speech Recognition for Sundanese, fine-tuned with CTC on `facebook/wav2vec2-xls-r-300m` and `indonesian-nlp/wav2vec2-large-xlsr-indonesian`.
Course project **IF4071 Speech Processing (ITB)**, Phase 2, Group 6.

- **Phase 1 Corpus:** https://github.com/aldoyfa/sundanese-corpus (10 speakers, 16 kHz mono 16-bit WAV)
- **Partner Corpus (train-only pooling):** Group 4 (`dataset_K04`, 1,142 usable segments / 78.0 min)
- **Fine-tuned Models & Results (Google Drive):** https://drive.google.com/drive/folders/1U74DAKdxf_80ejOCEu9b6Hdyh_Fv6-q_
- **Evaluation:** Speaker-independent 5-fold cross-validation ([docs/splits.md](docs/splits.md)), scored with WER and CER ([docs/results_and_error_analysis.md](docs/results_and_error_analysis.md)).

## Repository Layout

| Path | Purpose |
|---|---|
| `src/textnorm.py` | Text normalisation (lowercase, `é -> e` accent folding, tags stripped, digits spelled out in Sundanese) |
| `src/build_manifest.py` | Applies manual corrections, excludes `[unclear]` and unmuted `[NAME]` segments -> `data/manifest.csv` |
| `src/split.py` | Speaker-independent 5-fold split -> `data/splits/fold*.csv`, `docs/splits.md` |
| `src/vocab.py` | Character vocabulary built strictly from each fold's training text |
| `src/import_k04.py` | Imports Group 4's corpus (`K04_S01..S11`) as train-only extra data |
| `src/train.py` | Fine-tunes wav2vec 2.0 with CTC (cosine LR, SpecAugment, layerdrop, bf16/fp16, early stopping, `run_info.json`) |
| `src/build_lm.py` | Builds a 4-gram KenLM from a fold's training text (+ optional K04) |
| `src/infer.py` | Decodes audio files or fold splits (greedy CTC or KenLM beam search) |
| `src/infer_whisper.py` | External zero-shot reference (`saddadnabbil/whisper-medium-sundanese`) |
| `src/evaluate.py` | Pooled & per-fold mean ± std WER/CER, per-speaker/source, word & char confusions, OOV rate, SNR correlation, report table |
| `src/correct_server.py` | Local web UI to listen to segments and correct transcripts |
| `demo/app.py` | Gradio live demo (upload, microphone, and pre-loaded examples) |
| `notebooks/colab_train.ipynb` | End-to-end Colab (A100/T4) experiment runner |

## Setup

```bash
git clone https://github.com/aldoyfa/sundanese-corpus.git ../sundanese-corpus
pip install -r requirements.txt
```

Set `SUNDA_CORPUS=/path/to/sundanese-corpus` if the corpus is not at `../sundanese-corpus`.

## Workflow

1. **Correct transcripts (S01–S08):**
   ```bash
   python src/correct_server.py --annotator aldoy --speakers S01 S02 S03
   ```
   Open http://localhost:8000, listen, edit, press `Ctrl+Enter` to save. Commit `data/corrections/<annotator>.csv`.

2. **Build manifest & 5-fold splits:**
   ```bash
   python src/build_manifest.py
   python src/split.py
   ```

3. **Import Group 4 corpus (train-only):**
   ```bash
   python src/import_k04.py --k04 /path/to/dataset_K04
   ```

4. **Train & decode one fold** (use `notebooks/colab_train.ipynb` on Colab GPU for full runs):
   ```bash
   python src/train.py --fold 1 --out outputs/exp3_k04/fold1 --extra data/manifest_k04.csv --k04 /path/to/dataset_K04
   python src/infer.py --model outputs/exp3_k04/fold1/best --fold 1 --split test --out results/exp3_fold1_test.csv
   ```

5. **Optional 4-gram KenLM decoding (Experiment 4):**
   ```bash
   python src/build_lm.py --fold 1 --out outputs/exp3_k04/fold1 --extra data/manifest_k04.csv
   python src/infer.py --model outputs/exp3_k04/fold1/best --lm outputs/exp3_k04/fold1/lm.arpa --fold 1 --split test --out results/exp3_fold1_lm.csv
   ```

6. **Evaluate & error analysis:**
   ```bash
   python src/evaluate.py results/exp3_fold*_test.csv --json results/exp3_summary.json --errors results/exp3_errors.csv
   ```

7. **Live demo:**
   ```bash
   python demo/app.py --model outputs/exp3_k04/fold1/best --examples sample1.wav sample2.wav
   ```

## Experiment Plan

| ID | Experiment | Scope | Research Question |
|---|---|---|---|
| **Exp 1** | Baseline XLS-R 300M (Own corpus, greedy CTC) | 5-fold CV | Baseline speaker-independent performance on 10 speakers |
| **Exp 2a/2b** | Cross-lingual transfer: `indonesian-nlp/wav2vec2-large-xlsr-indonesian` (zero-shot vs. fine-tuned) | 5-fold CV | How well does Indonesian ASR transfer to Sundanese? |
| **Exp 3** | Data scaling: Own corpus + Group 4 (`K04`) | 5-fold CV | Impact of doubling/tripling training speakers on unseen test speakers |
| **Exp 4** | Decoding: Greedy CTC vs. 4-gram KenLM beam search | 5-fold CV | WER reduction from n-gram language modeling |
| **Exp 5** | Preprocessing & ablations: Raw vs. cleaned transcripts, LR, audio augmentation | Fold 3 (`val`) | Impact of label cleaning and regularization without test leakage |
| **Ref** | Zero-shot `saddadnabbil/whisper-medium-sundanese` | 5-fold CV | External encoder-decoder reference |

## References

- Baevski et al. (2020), *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*.
- Babu et al. (2021), *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale*.
- Graves et al. (2006), *Connectionist Temporal Classification (CTC)*.
- Park et al. (2019), *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*.
- Models: `facebook/wav2vec2-xls-r-300m`, `indonesian-nlp/wav2vec2-large-xlsr-indonesian`, `saddadnabbil/whisper-medium-sundanese`.
- Libraries: PyTorch, Hugging Face Transformers, jiwer, KenLM, pyctcdecode, Gradio.
