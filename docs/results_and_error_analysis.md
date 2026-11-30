# Experiment Results & Error Analysis

## 1. Main 5-Fold Comparison (n = 702 utterances)

| ID | System | Pooled WER | Pooled CER | Fold WER (Mean +/- Std) | Sub / Del / Ins |
|---|---|---:|---:|---:|---|
| `exp2a_indo_zeroshot` | Indonesian wav2vec 2.0 (zero-shot) | 76.95% | 27.48% | 77.50% +/- 8.55% | 6595 / 1455 / 605 |
| `exp2b_indo_ft` | Indonesian wav2vec 2.0 (fine-tuned, own) | 63.01% | 22.25% | 64.00% +/- 20.14% | 5035 / 1391 / 661 |
| `exp1_xlsr_own` | XLS-R 300M (own corpus, greedy) | 56.57% | 20.14% | 57.72% +/- 11.04% | 4537 / 1090 / 736 |
| `exp3_xlsr_k04` | XLS-R 300M (own + K04, greedy) | 49.09% | 18.37% | 49.61% +/- 8.46% | 3874 / 932 / 716 |
| `exp4_kenlm` | XLS-R 300M (own + K04 + 4-gram KenLM) | 46.44% | 18.25% | 46.94% +/- 8.26% | 3226 / 1570 / 428 |
| `ref_whisper` | Whisper-medium Sundanese (zero-shot ref) | 39.23% | 15.61% | 39.55% +/- 9.91% | 2969 / 1056 / 388 |

## 2. Per-Fold Test WER Breakdown

| System | Fold 1 (S01+S06) | Fold 2 (S02+S07) | Fold 3 (S03+S08) | Fold 4 (S04+S09) | Fold 5 (S05+S10) |
|---|---:|---:|---:|---:|---:|
| `exp2a_indo_zeroshot` | 69.0% | 76.7% | 72.5% | 77.8% | 91.4% |
| `exp2b_indo_ft` | 43.2% | 52.3% | 53.2% | 86.3% | 85.0% |
| `exp1_xlsr_own` | 40.5% | 66.0% | 55.8% | 57.8% | 68.5% |
| `exp3_xlsr_k04` | 43.8% | 54.9% | 44.3% | 43.1% | 62.0% |
| `exp4_kenlm` | 41.4% | 52.0% | 41.8% | 40.4% | 59.1% |
| `ref_whisper` | 35.5% | 39.2% | 28.1% | 39.7% | 55.2% |

## 3. Read (S09-S10, n=125) vs. Spontaneous (S01-S08, n=577)

| System | Read WER | Read CER | Spontaneous WER | Spontaneous CER |
|---|---:|---:|---:|---:|
| `exp2a_indo_zeroshot` | 76.6% | 25.1% | 77.0% | 28.0% |
| `exp2b_indo_ft` | 75.4% | 24.2% | 60.1% | 21.8% |
| `exp1_xlsr_own` | 49.7% | 17.1% | 58.2% | 20.8% |
| `exp3_xlsr_k04` | 35.9% | 13.8% | 52.2% | 19.4% |
| `exp4_kenlm` | 34.5% | 13.7% | 49.3% | 19.3% |
| `ref_whisper` | 37.5% | 13.4% | 39.6% | 16.1% |

## 4. Per-Speaker WER / CER

| Speaker | Style | n | `exp1_xlsr_own` | `exp3_xlsr_k04` | `exp4_kenlm` | `ref_whisper` |
|---|---|---:|---:|---:|---:|---:|
| S01 | spontaneous | 78 | 46.0% / 12.8% | 50.8% / 14.7% | 46.6% / 14.4% | 41.6% / 13.5% |
| S02 | spontaneous | 78 | 69.2% / 25.2% | 62.0% / 23.1% | 58.7% / 23.2% | 51.6% / 20.2% |
| S03 | spontaneous | 61 | 59.5% / 24.3% | 46.9% / 20.4% | 43.7% / 19.9% | 47.2% / 20.7% |
| S04 | spontaneous | 66 | 63.8% / 24.8% | 53.5% / 22.1% | 49.4% / 21.6% | 43.0% / 17.4% |
| S05 | spontaneous | 88 | 87.4% / 47.7% | 82.0% / 45.9% | 77.8% / 46.5% | 69.4% / 40.7% |
| S06 | spontaneous | 82 | 35.6% / 13.4% | 37.6% / 14.0% | 36.8% / 13.8% | 30.0% / 12.1% |
| S07 | spontaneous | 61 | 61.0% / 14.1% | 43.7% / 11.1% | 41.5% / 11.0% | 19.8% / 5.5% |
| S08 | spontaneous | 63 | 54.0% / 13.2% | 43.0% / 10.6% | 40.9% / 10.5% | 19.2% / 5.9% |
| S09 | read | 62 | 52.7% / 15.3% | 34.1% / 10.1% | 32.7% / 10.1% | 36.9% / 9.5% |
| S10 | read | 63 | 45.9% / 19.3% | 38.3% / 18.2% | 36.8% / 18.1% | 38.4% / 18.1% |

## 5. Fold 3 Validation Ablations (val = S05, n = 88)

| Run | Setting | Val WER | Val CER |
|---|---|---:|---:|
| `exp5_raw_labels` | Own corpus, uncorrected raw ASR labels | 90.5% | 48.7% |
| `exp1_xlsr_own` | Own corpus, cleaned labels (lr=2e-4) | 89.0% | 48.5% |
| `exp3_xlsr_k04` | Own + K04, lr=2e-4, no augment | 82.6% | 46.5% |
| `exp5_lr1e-4` | Own + K04, lr=1e-4 | 81.2% | 43.9% |
| `exp5_augment` | Own + K04, speed perturb + noise | 82.7% | 46.7% |

## 6. Error Analysis (`exp4_kenlm`, Best wav2vec 2.0 System)

- **In-Vocabulary vs. OOV Error Rate:** In-vocab word error = **35.6%** (9355 words) vs. OOV word error = **77.7%** (1893 words).
- **Acoustic Quality (SNR vs. WER):** Pearson r = **-0.047** across 702 utterances.
- **Key Finding on Whisper Reference Bias:** On clean, script-verified read speech (`S09–S10`), `exp4_kenlm` (**34.5% WER**) outperforms `ref_whisper` (**37.5% WER**), as well as on `S03` (**43.7%** vs **47.2%**). Whisper's overall advantage comes primarily from `S07` (**19.8%**) and `S08` (**19.2%**), which are the only two speakers whose references remain uncorrected Whisper drafts.

### WER by Recording SNR Bucket (`qc_report.csv`)

| SNR Bucket | Utterances | Mean WER | Mean CER |
|---|---:|---:|---:|
| < 35 dB | 150 | 69.5% | 41.6% |
| 35-40 dB | 507 | 48.5% | 20.3% |
| > 40 dB | 45 | 49.2% | 23.8% |

### Top 15 Word Substitutions (`exp4_kenlm`)

| Count | Reference -> Prediction |
|---:|---|
| 51 | `kuring` -> `abdi` |
| 36 | `abdi` -> `kuring` |
| 6 | `kuring` -> `uring` |
| 6 | `kaluarga` -> `kulawarga` |
| 6 | `salasa` -> `salah` |
| 6 | `hiji` -> `sahiji` |
| 5 | `jadual` -> `jadwal` |
| 5 | `abdi` -> `kuri` |
| 4 | `ti` -> `di` |
| 4 | `kitu` -> `gitu` |
| 4 | `leumpang` -> `lempang` |
| 4 | `nu` -> `anu` |
| 4 | `adi` -> `abdi` |
| 4 | `mangpaat` -> `mangpat` |
| 4 | `abi` -> `kuring` |

### Top 10 Character Confusions (`exp4_kenlm`)

| Count | Reference -> Prediction |
|---:|---|
| 124 | `a` -> `e` |
| 105 | `e` -> `a` |
| 65 | `r` -> `d` |
| 63 | `a` -> `k` |
| 60 | `g` -> `k` |
| 58 | `k` -> `a` |
| 57 | `u` -> `b` |
| 56 | `b` -> `p` |
| 56 | `b` -> `u` |
| 55 | `d` -> `r` |

### Curated Example Utterances (Report & Presentation Table)

| Segment | Speaker | Style | Reference | Prediction (`exp4_kenlm`) | WER | CER |
|---|---|---|---|---|---:|---:|
| S06_T01_001_0018 | S06 | spontaneous | lamun mulang kuring sok ngarasa leuwih santai | lamun mulang kuring sok ngarasa leuwih santai | 0.0% | 0.0% |
| S06_T01_001_0020 | S06 | spontaneous | pernah mah kuring ngomong atuh ka kulawarga di imah terus kabeh ngaheureuyan wah geus jadi urang bandung nya | pernah mah abdi ngomong atuh ka kalawarga di imah terus kabeh ngaheurian walh keus jadi urang bandung nya | 27.8% | 10.2% |
| S08_T02_001_0002 | S08 | spontaneous | sanges guga biasana abdi beberas heula tuluy nyapkeun barang-barang anu kuru di bawah kampus jeung mariksa jadual deui jadual kuliah poe eta | sanggeus gugah biasana abdi beberes heula tuluy mandi tuluy nyiapkeun barang-barang anu kuru dibawa ka kampus jeung mariksa jadwal deui jadwal kuliah poe eta | 45.5% | 16.4% |
| S09_T02_001_0006 | S09 | read | di sela-sela kuliah abdi sok ka perpustakaan atawa ka kantin bareng babaturan di kantin urang sok ngobrol ngeunaan naon wae ti mimiti tugas dosen nepi ka drama korea nu keur rame sakapeung | diselas-sala kuliah kuring sok ka perpustakaan atawa kakamtin bareng babaturan dikeuntin urang sok ngobrol ngeunaan naon wae timemetitugassnepikataranakorean nu keureme | 56.2% | 22.3% |
| S05_T07_001_0017 | S05 | spontaneous | ee misal ieu bahasa sunda abdi ge teu teu lancar nya | eh pisan ieu basa sunda abdigat teu telancan | 72.7% | 26.9% |
| S05_T07_001_0008 | S05 | spontaneous | di dieu mah arelit kitu ee istilahna mah | aya meureungdimah lahan pabli teu aya teppanenlibeuan mun kawenan ge didieu mah arelit kiuistilangtamah | 162.5% | 187.5% |

## 7. Reproducibility & Environment

- **Python:** 3.13.16
- **PyTorch:** 2.14.1+cu130
- **Transformers:** 5.22.1
- **jiwer:** unknown
- **GPU (Fold 1):** NVIDIA L4 (`bf16`)
- **Models:** `facebook/wav2vec2-xls-r-300m`, `indonesian-nlp/wav2vec2-large-xlsr-indonesian`, `saddadnabbil/whisper-medium-sundanese`
