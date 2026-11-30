# Model Hasil Fine-Tuning & Model Pembanding

## 1. Model Hasil Fine-Tuning (Google Drive)
Ukuran checkpoint (~1,26 GB per fold) terlalu besar untuk GitHub/Edunex, sehingga seluruh model disimpan di Google Drive (publik):
- **Link Penyimpanan Model & Hasil:** https://drive.google.com/drive/folders/1U74DAKdxf_80ejOCEu9b6Hdyh_Fv6-q_
- **Model Terbaik (Fold 4, WER 40,4% / CER 15,7% dengan KenLM):**
  - Acoustic model: `exp3_xlsr_k04/fold4/best/` (`facebook/wav2vec2-xls-r-300m`, fine-tuned CTC, `bf16`, `lr=2e-4`, 30 epoch, effective batch 16, cosine schedule, `layerdrop=0.1`, `mask_time_prob=0.05`, frozen feature encoder)
  - 4-gram KenLM: `exp4_kenlm/fold4/lm.arpa` (dibangun dengan `lmplz -o 4 --discount_fallback` dari teks latih Fold 4 + K04; beam search `beam_width=50`, `alpha=0.5`, `beta=1.0`)
  - Konfigurasi lengkap & versi library tercatat di `best_fold4_run_info.json`.

## 2. Model Pretrained & Pembanding Tanpa Fine-Tuning
- **Base SSL Model:** `facebook/wav2vec2-xls-r-300m` (https://huggingface.co/facebook/wav2vec2-xls-r-300m) — fine-tuned di Exp 1, Exp 3, Exp 4, Exp 5.
- **Cross-Lingual Transfer (Zero-Shot & Fine-Tuned):** `indonesian-nlp/wav2vec2-large-xlsr-indonesian` (https://huggingface.co/indonesian-nlp/wav2vec2-large-xlsr-indonesian) — zero-shot greedy CTC di Exp 2a (`WER 76,95% / CER 27,48%`) dan fine-tuned di Exp 2b (`WER 63,01% / CER 22,25%`).
- **Pembanding Eksternal Tanpa Pelatihan:** `saddadnabbil/whisper-medium-sundanese` (https://huggingface.co/saddadnabbil/whisper-medium-sundanese) — `language="sundanese"`, `task="transcribe"`, `max_new_tokens=200`, `no_repeat_ngram_size=5`, greedy decoding (`WER 39,23% / CER 15,61%`).
