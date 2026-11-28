# Sundanese ASR (wav2vec 2.0)

Speech recognition for Sundanese, fine-tuned from `facebook/wav2vec2-xls-r-300m` with CTC.
Course project IF4071 Speech Processing (ITB), Phase 2, Group 6.

- Corpus (Phase 1): https://github.com/aldoyfa/sundanese-corpus
- Task: speech to Sundanese text, evaluated with WER and CER
- Split: speaker-independent 5-fold (see [docs/splits.md](docs/splits.md))

## Layout

| Path | Purpose |
|---|---|
| `src/textnorm.py` | Text normalisation (lowercase, tags removed, digits spelled out) |
| `src/build_manifest.py` | Corpus annotation + corrections -> `data/manifest.csv` |
| `src/split.py` | Speaker-independent folds -> `data/splits/`, `docs/splits.md` |
| `src/vocab.py` | Character vocabulary from a fold's training text |
| `src/train.py` | Fine-tune XLS-R with CTC on one fold |
| `src/import_k04.py` | Import group 4's corpus as extra training data (E7) |
| `src/infer_whisper.py` | Whisper Sundanese without training, same output format (E8) |
| `src/infer.py` | Decode audio files or a fold's split (greedy or KenLM beam search) |
| `src/build_lm.py` | 4-gram KenLM from a fold's training text |
| `src/evaluate.py` | WER/CER, per speaker and source, confusions, examples |
| `src/correct_server.py` | Local web tool to listen to segments and fix transcripts |
| `demo/app.py` | Gradio demo |
| `notebooks/colab_train.ipynb` | Training on Colab (A100) |
| `data/corrections/` | Manual transcript corrections, one CSV per annotator |

## Setup

```bash
git clone https://github.com/aldoyfa/sundanese-corpus.git ../sundanese-corpus
pip install -r requirements.txt
```

The corpus is expected at `../sundanese-corpus`, or set `SUNDA_CORPUS=/path/to/corpus`.

## Workflow

1. **Correct transcripts.** Each annotator takes some speakers:
   ```bash
   python src/correct_server.py --annotator aldoy --speakers S01 S02 S03 S04
   ```
   Open http://localhost:8000, listen, fix the text, press Ctrl+Enter to save and continue.
   Write numbers as words, keep tags such as `[NAME]`, mark unintelligible parts `[unclear]`.
   Commit `data/corrections/<annotator>.csv`.
2. **Build data and splits.**
   ```bash
   python src/build_manifest.py
   python src/split.py
   ```
3. **Train** one fold (GPU needed; use the Colab notebook for A100):
   ```bash
   python src/train.py --fold 1 --out outputs/fold1 --lr 3e-4 --epochs 30 --batch 8 --grad-accum 2
   ```
4. **Decode and score.**
   ```bash
   python src/infer.py --model outputs/fold1/best --fold 1 --split test --out results/fold1_test.csv
   python src/evaluate.py results/fold1_test.csv
   ```
   Optional n-gram LM: `python src/build_lm.py --fold 1 --out outputs/fold1`, then add
   `--lm outputs/fold1/lm.arpa` to `infer.py` (needs `lmplz`, `kenlm` and `pyctcdecode`).
5. **Extra data from group 4 (E7).** Download their corpus (`dataset_K04`), then
   ```bash
   python src/import_k04.py --k04 /path/to/dataset_K04
   python src/train.py --fold 1 --out outputs/fold1_k04 --extra data/manifest_k04.csv --k04 /path/to/dataset_K04
   ```
   Their speakers are prefixed `K04_` and only enter the training set; validation and test
   stay with our own speakers, so scores remain comparable.
6. **Demo.** `python demo/app.py --model outputs/fold1/best`

## Experiments

| ID | Experiment |
|---|---|
| E0 | Baseline (lr 3e-4, 30 epochs, frozen feature encoder, greedy), 5 folds |
| E1 | Learning rate 1e-4 / 3e-4 / 5e-4 |
| E2 | Epochs 15 / 30 / 50 |
| E3 | Batch size 8 / 16 / 32 (`--batch`, `--grad-accum`) |
| E4 | Without / with augmentation (`--augment`: speed perturbation and noise) |
| E5 | Greedy vs KenLM beam search |
| E6 | Model size: XLS-R 300M vs 1B (`--model`) |
| E7 | Own corpus vs corpus pooled with partner groups |
| E8 | Whisper Sundanese (`saddadnabbil/whisper-medium-sundanese`) without training, as an external reference |

Results are written to `results/`. The Colab notebook `notebooks/colab_train.ipynb` runs one fold,
all folds, the E1-E4 sweep, E8 and a results table, saving everything to Google Drive.

## References and external code

- Baevski et al. (2020), *wav2vec 2.0*. Babu et al. (2021), *XLS-R*. Graves et al. (2006), *CTC*.
- Models: `facebook/wav2vec2-xls-r-300m` (Hugging Face), `saddadnabbil/whisper-medium-sundanese`.
- Libraries: PyTorch, Hugging Face Transformers, jiwer, pyctcdecode, KenLM, Gradio.
- Training follows the standard Hugging Face recipe for fine-tuning XLS-R with CTC; the code in `src/` is written for this project.

Exact versions are recorded in the experiment logs once the final runs are done.
