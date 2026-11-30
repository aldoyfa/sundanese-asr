# Sundanese ASR (wav2vec 2.0 + CTC)

Speech recognition for Sundanese fine-tuned from `facebook/wav2vec2-xls-r-300m` with CTC.
IF4071 Speech Processing (ITB), Phase 2, Group 6.

- Corpus (Phase 1): https://github.com/aldoyfa/sundanese-corpus (10 speakers, 16 kHz mono 16-bit WAV)
- Partner corpus (train-only): Group 4 (`dataset_K04`, 1,142 usable segments / 78.0 min)
- Fine-tuned models & full outputs (Google Drive): https://drive.google.com/drive/folders/1U74DAKdxf_80ejOCEu9b6Hdyh_Fv6-q_
- Splits & results: [docs/splits.md](docs/splits.md), [docs/results_and_error_analysis.md](docs/results_and_error_analysis.md)

## Files

| Path | Purpose |
|---|---|
| `src/textnorm.py` | Text normalisation (lowercase, `é -> e`, tags removed, digits spelled out) |
| `src/align_scripts.py` | Align S01-S06 speaker scripts to segment timestamps |
| `src/build_manifest.py` | Apply corrections and filter segments -> `data/manifest.csv` |
| `src/split.py` | Speaker-independent 5-fold split -> `data/splits/fold*.csv` |
| `src/vocab.py` | Character vocabulary from a fold's training text |
| `src/import_k04.py` | Import Group 4 corpus (`K04_S04..S11`) for training |
| `src/train.py` | Fine-tune wav2vec 2.0 with CTC on one fold |
| `src/build_lm.py` | Build 4-gram KenLM from training text |
| `src/infer.py` | Decode audio or fold splits (greedy or 4-gram ARPA beam search) |
| `src/infer_whisper.py` | Zero-shot `saddadnabbil/whisper-medium-sundanese` reference |
| `src/evaluate.py` | WER/CER, per-speaker/source, confusions, OOV, SNR breakdown |
| `src/correct_server.py` | Local web UI for manual transcript correction |
| `demo/app.py` | Gradio demo |
| `notebooks/colab_train.ipynb` | Colab training notebook |

## Setup

```bash
git clone https://github.com/aldoyfa/sundanese-corpus.git ../sundanese-corpus
pip install -r requirements.txt
```

Set `SUNDA_CORPUS=/path/to/sundanese-corpus` if the corpus is in another folder.

## Usage

```bash
# Build manifest and 5-fold splits
python src/build_manifest.py
python src/split.py

# Import Group 4 corpus (train-only)
python src/import_k04.py --k04 /path/to/dataset_K04

# Train and decode one fold
python src/train.py --fold 4 --out outputs/exp3_xlsr_k04/fold4 --extra data/manifest_k04.csv --k04 /path/to/dataset_K04
python src/infer.py --model outputs/exp3_xlsr_k04/fold4/best --fold 4 --split test --out results/fold4_test.csv

# 4-gram KenLM decoding
python src/build_lm.py --fold 4 --out outputs/exp4_kenlm/fold4 --extra data/manifest_k04.csv
python src/infer.py --model outputs/exp3_xlsr_k04/fold4/best --lm outputs/exp4_kenlm/fold4/lm.arpa --fold 4 --split test --out results/fold4_lm.csv

# Evaluate across folds
python src/evaluate.py results/exp4_kenlm/fold*/test.csv --json results/exp4_kenlm/all_test.json

# Demo
python demo/app.py --model outputs/exp3_xlsr_k04/fold4/best --lm outputs/exp4_kenlm/fold4/lm.arpa
```

## Experiments (5-Fold Pooled, n = 702)

| ID | Description | WER | CER |
|---|---|---:|---:|
| `exp2a_indo_zeroshot` | `indonesian-nlp/wav2vec2-large-xlsr-indonesian` (zero-shot) | 76.95% | 27.48% |
| `exp2b_indo_ft` | `indonesian-nlp/wav2vec2-large-xlsr-indonesian` (fine-tuned, own) | 63.01% | 22.25% |
| `exp1_xlsr_own` | `facebook/wav2vec2-xls-r-300m` (own corpus, greedy) | 56.57% | 20.14% |
| `exp3_xlsr_k04` | `facebook/wav2vec2-xls-r-300m` (own + K04, greedy) | 49.09% | 18.37% |
| `exp4_kenlm` | `exp3_xlsr_k04` + 4-gram KenLM beam search | 46.44% | 18.25% |
| `ref_whisper` | `saddadnabbil/whisper-medium-sundanese` (zero-shot) | 39.23% | 15.61% |

## References

- Baevski et al. (2020), *wav2vec 2.0*. Babu et al. (2022), *XLS-R*. Graves et al. (2006), *CTC*. Park et al. (2019), *SpecAugment*. Heafield (2011), *KenLM*.
- Models: `facebook/wav2vec2-xls-r-300m`, `indonesian-nlp/wav2vec2-large-xlsr-indonesian`, `saddadnabbil/whisper-medium-sundanese`.
- Libraries: PyTorch 2.14.1, Hugging Face Transformers 5.22.1, jiwer, KenLM, pyctcdecode, Gradio.
