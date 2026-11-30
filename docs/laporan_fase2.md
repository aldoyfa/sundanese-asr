# Laporan Tugas Besar Fase 2: Pembangunan Sistem Pengenal Ucapan (ASR) Bahasa Sunda Menggunakan wav2vec 2.0 dan CTC

**Mata Kuliah:** IF4071 Pemrosesan Ucapan — Semester 1 2026/2027  
**Kelompok:** 6 (Aldoy, Nadhif, Rabbani)  
**Bahasa Daerah:** Bahasa Sunda  
**Teknik Pemodelan:** wav2vec 2.0 (*fine-tuning* dengan CTC)

---

## 1. Pendahuluan dan Tujuan

Bahasa Sunda merupakan bahasa daerah dengan jumlah penutur terbesar kedua di Indonesia, namun sumber daya data suara bertranskrip untuk pengembangan sistem *Automatic Speech Recognition* (ASR) masih relatif terbatas (*low-resource language*). Pada Fase 1, Kelompok 6 telah mengumpulkan korpus ucapan bahasa Sunda dari 10 penutur beserta metadata, transkripsi, dan laporan *quality control*.

Pada Fase 2 ini, korpus tersebut dimanfaatkan untuk membangun, melatih, dan mengevaluasi sistem ASR bahasa Sunda berbasis **wav2vec 2.0** dengan fungsi kerugian *Connectionist Temporal Classification* (CTC). Tujuan dari pengerjaan tugas ini adalah:
1. Mengimplementasikan *pipeline* *fine-tuning* wav2vec 2.0 (XLS-R) dengan CTC untuk transkripsi ucapan bahasa Sunda secara *speaker-independent*.
2. Menguji efektivitas transfer lintas-bahasa (dari model ASR bahasa Indonesia), penambahan data pelatihan dari kelompok mitra (Kelompok 4), serta integrasi *language model* n-gram (4-gram KenLM) saat *decoding*.
3. Mengevaluasi kinerja model menggunakan metrik *Word Error Rate* (WER) dan *Character Error Rate* (CER) melalui validasi silang 5-*fold*.
4. Menganalisis pola kesalahan pengenalan ucapan berdasarkan faktor linguistik, penutur, gaya bicara, dan kualitas akustik rekaman.

---

## 2. Deskripsi Korpus Bahasa Daerah

### 2.1 Korpus Utama (Kelompok 6 — Fase 1)
Korpus Fase 1 terdiri dari rekaman 10 penutur (5 laki-laki `S01–S05`, 5 perempuan `S06–S10`) dalam format **WAV, 16 kHz, mono, 16-bit PCM**. Mayoritas penutur berusia 18–22 tahun (mahasiswa), kecuali `S10` berusia 50–59 tahun. Dari 714 segmen awal, setelah penyaringan durasi (`1,0–20,0` detik) dan eksklusi segmen bertanda `[unclear]` serta `[NAME]` (lihat Bagian 5.2), diperoleh **702 segmen layak pakai** dengan total durasi **114,5 menit** (rentang durasi per segmen 2,85–14,99 detik).

| Penutur | Gender | Usia | Asal Daerah | Gaya Bicara | Segmen Layak |
|---|---|---|---|---|---:|
| S01 | L | 18–22 | Malang, Jawa Timur | Spontan / semi-terstruktur | 78 |
| S02 | L | 18–22 | Blitar, Jawa Timur | Spontan / semi-terstruktur | 78 |
| S03 | L | 18–22 | Malang, Jawa Timur | Spontan / semi-terstruktur | 61 |
| S04 | L | 18–22 | Jakarta | Spontan / semi-terstruktur | 66 |
| S05 | L | 18–22 | Buah Batu, Bandung | Spontan (campur kode tinggi) | 88 |
| S06 | P | 18–22 | Malang, Jawa Timur | Spontan / semi-terstruktur | 82 |
| S07 | P | 18–22 | Malang, Jawa Timur | Spontan | 61 |
| S08 | P | 18–22 | Bandung | Spontan | 63 |
| S09 | P | 18–22 | Bekasi, Jawa Barat | Membaca naskah (*read*) | 62 |
| S10 | P | 50–59 | Karawang, Jawa Barat | Membaca naskah (*read*) | 63 |

### 2.2 Korpus Tambahan (Kelompok 4 — Khusus Pelatihan)
Sesuai ketentuan tugas bahwa kelompok dengan teknik pemodelan dan bahasa yang sama dapat memanfaatkan korpus kelompok mitra, kami menggabungkan korpus **Kelompok 4 (`dataset_K04`)** pada eksperimen penskalaan data (`exp3_xlsr_k04`). Setelah pemeriksaan format (16 kHz mono 16-bit), filter `Quality != Reject`, dan batas durasi `1,0–20,0` detik melalui `src/import_k04.py`, diperoleh **1.142 segmen tambahan (78,0 menit)** dari **8 penutur** (`K04_S04` hingga `K04_S11`). Penutur Kelompok 4 **hanya dimasukkan ke data pelatihan** dan tidak pernah masuk ke data validasi maupun pengujian agar evaluasi tetap adil dan dapat dibandingkan langsung antar-eksperimen.

---

## 3. Teknik Pemodelan ASR yang Dipilih

Kelompok 6 memilih teknik **wav2vec 2.0** (bersama Kelompok 4 dan Kelompok 8 untuk bahasa Sunda, memenuhi syarat minimal dua kelompok per teknik). Alasan pemilihan teknik ini adalah:
1. **Cocok untuk *low-resource ASR*:** Representasi ucapan *self-supervised* multibahasa (`XLS-R 300M`, dilatih pada 436.000 jam ucapan dari 128 bahasa termasuk rumpun Austronesia) memungkinkan *fine-tuning* yang efektif meskipun data bertranskrip bahasa Sunda hanya sekitar 1,3–2,6 jam per *fold*.
2. **Arsitektur *end-to-end* yang transparan:** Dengan menambahkan satu lapisan proyeksi linear CTC di atas *encoder* Transformer, sistem memetakan gelombang audio mentah langsung ke urutan karakter tanpa memerlukan kamus fonem (*pronunciation lexicon*) yang belum baku untuk bahasa Sunda.
3. **Mendukung integrasi *Language Model* eksternal:** Output distribusi karakter per *frame* dari CTC dapat didekodekan secara *greedy* maupun digabungkan dengan *beam search* berbantuan 4-gram KenLM untuk membandingkan dampak pemodelan bahasa.

---

## 4. Arsitektur dan Konfigurasi Model

### 4.1 Arsitektur wav2vec 2.0 + CTC
Model terdiri dari tiga komponen utama:
1. **Feature Encoder (CNN 7 lapis):** Mengonversi gelombang audio 16 kHz mentah menjadi representasi laten berfrekuensi 50 Hz (setiap *frame* merepresentasikan ~20 ms audio). Selama *fine-tuning*, bobot *feature encoder* dibekukan (`freeze_feature_encoder()`) untuk mencegah *overfitting* pada data kecil.
2. **Context Network (Transformer 24 lapis, hidden size 1024, ~315 juta parameter):** Memodelkan konteks akustik jangka panjang dengan *multi-head self-attention*, *layerdrop* (`0,1`), dan *SpecAugment* pada sumbu waktu (`mask_time_prob = 0,05`).
3. **CTC Classification Head:** Lapisan linear yang memproyeksikan setiap *frame* ke probabilitas karakter dalam kosakata fold pelatihan (28 simbol: `a–z`, `-`, `'`, delimiter kata `|`, `[PAD]`, dan `[UNK]`). Pelatihan menggunakan *CTC loss* (`ctc_loss_reduction = "mean"`, `ctc_zero_infinity = True`).

### 4.2 Model Pretrained dan Lingkungan Eksperimen
- **Model utama:** `facebook/wav2vec2-xls-r-300m` (Hugging Face Hub)
- **Model transfer bahasa Indonesia:** `indonesian-nlp/wav2vec2-large-xlsr-indonesian` (Hugging Face Hub)
- **Model pembanding eksternal (tanpa pelatihan):** `saddadnabbil/whisper-medium-sundanese` (Hugging Face Hub)
- **Lingkungan eksekusi (tercatat di `run_info.json`):**
  - Python `3.13.16`, PyTorch `2.14.1+cu130`, Hugging Face Transformers `5.22.1`, `jiwer`, KenLM (`lmplz`), Gradio
  - GPU: Google Colab NVIDIA L4 24 GB (`bf16`) dan Tesla T4 16 GB (`fp16`)

### 4.3 Hiperparameter Pelatihan Standar
| Parameter | Nilai |
|---|---|
| Optimizer & Scheduler | AdamW, *cosine learning rate schedule*, *warmup* 10% |
| Learning Rate | `2e-4` (ablasi `1e-4` di Exp 5) |
| Weight Decay & Max Grad Norm | `0,005` / `1,0` |
| Effective Batch Size | `16` (`batch = 8`, `grad_accum = 2`) |
| Jumlah Epoch | `30` (tanpa *early stopping* dini; checkpoint terbaik dipilih berdasarkan `eval_wer` terendah) |
| Regularisasi | `attention_dropout = 0,1`, `hidden_dropout = 0,1`, `feat_proj_dropout = 0,05`, `layerdrop = 0,1`, `mask_time_prob = 0,05` |
| Presisi & Memori | `bf16` (L4) / `fp16` (T4), *gradient checkpointing* aktif |

> **Catatan teknis penting:** Pada uji coba awal dengan `EarlyStoppingCallback(patience=6)`, model XLS-R 300M berhenti pada epoch ke-7 saat `eval_wer` masih 100% (*CTC blank collapse* awal). Menonaktifkan *early stopping* dan menurunkan `lr` ke `2e-4` memungkinkan CTC melewati fase transisi pada epoch 11–14 dan konvergen stabil hingga epoch 30.

---

## 5. Implementasi dan Preprocessing

### 5.1 Pembagian Data (*Speaker-Independent 5-Fold Cross-Validation*)
Karena jumlah penutur terbatas (10 penutur), digunakan strategi **5-*fold* *speaker-independent*** (`src/split.py`) sehingga setiap penutur menjadi bagian dari *testing set* tepat satu kali, dan tidak ada penutur *test* maupun *validation* yang pernah muncul pada *training set*. Kosakata karakter (`vocab.json`) dan *language model* (`lm.arpa`) dibangun **hanya dari data pelatihan masing-masing fold** untuk mencegah kebocoran data (*data leakage*).

| Fold | Penutur Uji (*Test*) | Penutur Validasi (*Val*) | Penutur Latih (*Train*) | Durasi Train | Val | Test |
|---|---|---|---|---:|---:|---:|
| 1 | S01 + S06 | S07 | S02, S03, S04, S05, S08, S09, S10 | 79,7 mnt | 9,6 mnt | 25,2 mnt |
| 2 | S02 + S07 | S06 | S01, S03, S04, S05, S08, S09, S10 | 78,9 mnt | 12,7 mnt | 22,9 mnt |
| 3 | S03 + S08 | S05 | S01, S02, S04, S06, S07, S09, S10 | 78,6 mnt | 14,6 mnt | 21,3 mnt |
| 4 | S04 + S09 | S10 | S01, S02, S03, S05, S06, S07, S08 | 84,0 mnt | 9,7 mnt | 20,7 mnt |
| 5 | S05 + S10 | S01 | S02, S03, S04, S06, S07, S08, S09 | 77,6 mnt | 12,6 mnt | 24,3 mnt |

### 5.2 Preprocessing Audio dan Normalisasi Teks
1. **Audio:** Seluruh rekaman diverifikasi 16 kHz, mono, 16-bit PCM, dikonversi ke `float32` rentang `[-1, 1]`, lalu dinormalisasi rata-rata nol dan varians satuan melalui `Wav2Vec2FeatureExtractor`.
2. **Penyelarasan Transkrip Berbasis Naskah (`src/align_scripts.py`):** Draf transkripsi awal pada `S01–S06` mengandung banyak kesalahan ASR. Dengan menyelaraskan naskah asli penutur (`AP.md`, `BI.md`, `KA.md`, `RS.md`, `DR.md`, dan `S05_*_ExportTranscript.txt`) secara monotonik ke batas waktu segmen, sebanyak **413 segmen pada S01–S06** berhasil dibersihkan secara akurat (total 543 dari 702 segmen terverifikasi naskah bersama S09–S10).
3. **Pelipatan Diakritik (`é -> e`, `src/textnorm.py`):** Inspeksi korpus menunjukkan karakter `é` muncul di 88/130 segmen baca (`S09–S10`), 0/584 segmen spontan (`S01–S08`), dan tidak konsisten di `K04` (380/1.456 segmen). Melipat diakritik (`é/è/ê -> e`) menghilangkan inkonsistensi ortografi antar-anotator yang dapat merusak penyelarasan CTC.
4. **Eksklusi Segmen `[NAME]` dan `[unclear]` (`src/build_manifest.py`):** Pemeriksaan gelombang audio pada 9 segmen bertanda `[NAME]` menunjukkan audio nama penutur tidak dibisukan (*unmuted*). Jika tag `[NAME]` dihapus dari teks sementara suara nama tetap ada di audio, CTC akan menerima label tidak cocok. Maka 9 segmen `[NAME]` dan segmen `[unclear]` dikeluarkan (`usable = 0`).
5. **Decoding:** Menggunakan *greedy CTC decoding* (`argmax`) sebagai dasar dan *CTC prefix beam search* (`beam_width = 50`, `alpha = 0,5`, `beta = 1,0`) dengan 4-gram KenLM (`lmplz -o 4 --discount_fallback`) pada `src/infer.py`.

---

## 6. Skenario Eksperimen

| ID | Eksperimen | Cakupan | Tujuan |
|---|---|---|---|
| **Exp 1** | `exp1_xlsr_own` — XLS-R 300M pada korpus sendiri (greedy) | 5 fold | Baseline utama *speaker-independent* |
| **Exp 2a** | `exp2a_indo_zeroshot` — Indonesian wav2vec 2.0 tanpa pelatihan | 5 fold | Mengukur batas *zero-shot* ASR Indonesia pada bahasa Sunda |
| **Exp 2b** | `exp2b_indo_ft` — *Fine-tuning* Indonesian wav2vec 2.0 pada korpus sendiri | 5 fold | Menguji transfer lintas-bahasa Indonesia → Sunda |
| **Exp 3** | `exp3_xlsr_k04` — XLS-R 300M pada korpus sendiri + Kelompok 4 (K04) | 5 fold | Mengukur dampak penskalaan data (+8 penutur / +78 menit latih) |
| **Exp 4** | `exp4_kenlm` — `exp3_xlsr_k04` + 4-gram KenLM *beam search* | 5 fold | Mengukur penurunan WER dari integrasi *language model* |
| **Exp 5** | Ablasi Fold 3 (`val = S05`): label mentah vs bersih, `lr=1e-4`, augmentasi | Fold 3 (`val`) | Validasi bebas kebocoran uji untuk kualitas label, LR, dan augmentasi |
| **Ref** | `ref_whisper` — `saddadnabbil/whisper-medium-sundanese` (*zero-shot*) | 5 fold | Pembanding eksternal berbasis Transformer *encoder-decoder* |

---

## 7. Hasil dan Evaluasi

### 7.1 Perbandingan Utama 5-Fold (*Pooled*, n = 702 Ujaran)

| ID | Sistem | Pooled WER | Pooled CER | Mean ± Std WER (5 Fold) | Sub / Del / Ins |
|---|---|---:|---:|---:|---|
| `exp2a_indo_zeroshot` | Indonesian wav2vec 2.0 (*zero-shot*) | 76,95% | 27,48% | 77,50% ± 8,55% | 6595 / 1455 / 605 |
| `exp2b_indo_ft` | Indonesian wav2vec 2.0 (*fine-tuned*, own) | 63,01% | 22,25% | 64,00% ± 20,14% | 5035 / 1391 / 661 |
| `exp1_xlsr_own` | XLS-R 300M (korpus sendiri, greedy) | 56,57% | 20,14% | 57,72% ± 11,04% | 4537 / 1090 / 736 |
| `exp3_xlsr_k04` | XLS-R 300M (korpus sendiri + K04, greedy) | 49,09% | 18,37% | 49,61% ± 8,46% | 3874 / 932 / 716 |
| **`exp4_kenlm`** | **XLS-R 300M (own + K04 + 4-gram KenLM)** | **46,44%** | **18,25%** | **46,94% ± 8,26%** | **3226 / 1570 / 428** |
| `ref_whisper` | Whisper-medium Sundanese (*zero-shot* ref) | 39,23% | 15,61% | 39,55% ± 9,91% | 2969 / 1056 / 388 |

### 7.2 Rincian WER per Fold dan Gaya Bicara (*Read* vs *Spontaneous*)

| Sistem | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Read WER / CER (n=125) | Spontan WER / CER (n=577) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp2a_indo_zeroshot` | 69,0% | 76,7% | 72,5% | 77,8% | 91,4% | 76,6% / 25,1% | 77,0% / 28,0% |
| `exp2b_indo_ft` | 43,2% | 52,3% | 53,2% | 86,3% | 85,0% | 75,4% / 24,2% | 60,1% / 21,8% |
| `exp1_xlsr_own` | 40,5% | 66,0% | 55,8% | 57,8% | 68,5% | 49,7% / 17,1% | 58,2% / 20,8% |
| `exp3_xlsr_k04` | 43,8% | 54,9% | 44,3% | 43,1% | 62,0% | 35,9% / 13,8% | 52,2% / 19,4% |
| **`exp4_kenlm`** | **41,4%** | **52,0%** | **41,8%** | **40,4%** | **59,1%** | **34,5% / 13,7%** | **49,3% / 19,3%** |
| `ref_whisper` | 35,5% | 39,2% | 28,1% | 39,7% | 55,2% | 37,5% / 13,4% | 39,6% / 16,1% |

### 7.3 Evaluasi per Penutur (WER / CER)

| Penutur | Gaya | n | `exp1_xlsr_own` | `exp3_xlsr_k04` | `exp4_kenlm` | `ref_whisper` |
|---|---|---:|---:|---:|---:|---:|
| S01 | Spontan | 78 | 46,0% / 12,8% | 50,8% / 14,7% | 46,6% / 14,4% | 41,6% / 13,5% |
| S02 | Spontan | 78 | 69,2% / 25,2% | 62,0% / 23,1% | 58,7% / 23,2% | 51,6% / 20,2% |
| S03 | Spontan | 61 | 59,5% / 24,3% | 46,9% / 20,4% | **43,7% / 19,9%** | 47,2% / 20,7% |
| S04 | Spontan | 66 | 63,8% / 24,8% | 53,5% / 22,1% | 49,4% / 21,6% | 43,0% / 17,4% |
| S05 | Spontan | 88 | 87,4% / 47,7% | 82,0% / 45,9% | 77,8% / 46,5% | 69,4% / 40,7% |
| S06 | Spontan | 82 | 35,6% / 13,4% | 37,6% / 14,0% | 36,8% / 13,8% | 30,0% / 12,1% |
| S07 | Spontan | 61 | 61,0% / 14,1% | 43,7% / 11,1% | 41,5% / 11,0% | 19,8% / 5,5% |
| S08 | Spontan | 63 | 54,0% / 13,2% | 43,0% / 10,6% | 40,9% / 10,5% | 19,2% / 5,9% |
| S09 | Membaca | 62 | 52,7% / 15,3% | 34,1% / 10,1% | **32,7% / 10,1%** | 36,9% / 9,5% |
| S10 | Membaca | 63 | 45,9% / 19,3% | 38,3% / 18,2% | **36,8% / 18,1%** | 38,4% / 18,1% |

### 7.4 Ablasi Validasi Fold 3 (`val = S05`, n = 88)

| Eksperimen | Konfigurasi | Val WER | Val CER |
|---|---|---:|---:|
| `exp5_raw_labels` | Korpus sendiri, label draf mentah (tanpa penyelarasan naskah) | 90,5% | 48,7% |
| `exp1_xlsr_own` | Korpus sendiri, label bersih (`lr = 2e-4`) | 89,0% | 48,5% |
| `exp3_xlsr_k04` | Korpus sendiri + K04, `lr = 2e-4`, tanpa augmentasi | 82,6% | 46,5% |
| `exp5_lr1e-4` | Korpus sendiri + K04, `lr = 1e-4` | **81,2%** | **43,9%** |
| `exp5_augment` | Korpus sendiri + K04, *speed perturbation* + *noise* | 82,7% | 46,7% |

### 7.5 Contoh Hasil Pengenalan Ucapan (`exp4_kenlm`)

| Segmen | Penutur | Transkripsi Referensi | Prediksi Model (`exp4_kenlm`) | WER | CER |
|---|---|---|---|---:|---:|
| `S06_T01_001_0018` | S06 | `lamun mulang kuring sok ngarasa leuwih santai` | `lamun mulang kuring sok ngarasa leuwih santai` | 0,0% | 0,0% |
| `S06_T01_001_0020` | S06 | `pernah mah kuring ngomong atuh ka kulawarga di imah terus kabeh ngaheureuyan wah geus jadi urang bandung nya` | `pernah mah abdi ngomong atuh ka kalawarga di imah terus kabeh ngaheurian walh keus jadi urang bandung nya` | 27,8% | 10,2% |
| `S08_T02_001_0002` | S08 | `sanges guga biasana abdi beberas heula tuluy nyapkeun barang-barang anu kuru di bawah kampus jeung mariksa jadual deui jadual kuliah poe eta` | `sanggeus gugah biasana abdi beberes heula tuluy mandi tuluy nyiapkeun barang-barang anu kuru dibawa ka kampus jeung mariksa jadwal deui jadwal kuliah poe eta` | 45,5% | 16,4% |
| `S09_T02_001_0006` | S09 | `di sela-sela kuliah abdi sok ka perpustakaan atawa ka kantin bareng babaturan di kantin urang sok ngobrol ngeunaan naon wae ti mimiti tugas dosen nepi ka drama korea nu keur rame sakapeung` | `diselas-sala kuliah kuring sok ka perpustakaan atawa kakamtin bareng babaturan dikeuntin urang sok ngobrol ngeunaan naon wae timemetitugassnepikataranakorean nu keureme` | 56,2% | 22,3% |
| `S05_T07_001_0017` | S05 | `ee misal ieu bahasa sunda abdi ge teu teu lancar nya` | `eh pisan ieu basa sunda abdigat teu telancan` | 72,7% | 26,9% |

---

## 8. Analisis Kesalahan

1. **Dampak Data & Stabilitas Lintas-Penutur:** Penambahan 8 penutur dari Kelompok 4 (`exp3_xlsr_k04`) menurunkan WER dari **56,57% → 49,09%** (-7,48%) sekaligus memperkecil simpangan baku antar-fold dari **±11,04% → ±8,46%**. Sebaliknya, *fine-tuning* dari model CTC Indonesia (`exp2b_indo_ft`) memiliki varians tinggi (`±20,14%`): sangat baik di Fold 1–3 (`43–53%`), namun kurang stabil di Fold 4–5 (`85–86%`) dibanding memulai dari representasi *self-supervised* XLS-R 300M.
2. **Keunggulan pada Ucapan Bersih dan Bias Referensi Whisper:** Pada segmen *read* yang 100% terverifikasi naskah (`S09–S10`), model terbaik kami (`exp4_kenlm`, **34,5% WER**) **mengungguli `whisper-medium-sundanese` (37,5% WER)**—baik pada `S09` (`32,7%` vs `36,9%`) maupun penutur usia 50–59 tahun `S10` (`36,8%` vs `38,4%`), serta pada `S03` (`43,7%` vs `47,2%`). Keunggulan Whisper secara keseluruhan terutama berasal dari `S07` (`19,8%`) dan `S08` (`19,2%`), yaitu dua penutur yang tidak memiliki naskah sehingga referensinya masih berupa draf Whisper. Pada contoh `S08_T02_001_0002`, prediksi model kami (`sanggeus gugah ... beberes ... nyiapkeun ... jadwal`) justru lebih tepat daripada referensi draf (`sanges guga ... beberas ... nyapkeun ... jadual`).
3. **Kata Jarang / *Out-of-Vocabulary* (OOV):** Pada `exp4_kenlm`, tingkat kesalahan pada kata yang pernah muncul di penutur lain (*in-vocabulary*, 9.355 kata) hanya **35,6%**, sedangkan pada kata **OOV** (1.893 kata) melonjak lebih dari dua kali lipat menjadi **77,7%**.
4. **Dampak Kualitas Rekaman (SNR dari `qc_report.csv`):** Pengelompokan berdasarkan *Signal-to-Noise Ratio* menunjukkan rekaman dengan **SNR < 35 dB** (150 ujaran) memiliki rata-rata **WER 69,5% / CER 41,6%**, jauh lebih buruk dibandingkan rekaman **35–40 dB** (507 ujaran) dengan **WER 48,5% / CER 20,3%**.
5. **Efek *Language Model* (Pertukaran Pronomina):** 4-gram KenLM menurunkan WER secara konsisten di **seluruh 5 fold** (`49,09% → 46,44%`). Namun, dua substitusi kata terbanyak adalah **`kuring -> abdi` (51×)** dan **`abdi -> kuring` (36×)** karena kedua pronomina orang pertama tersebut muncul pada konteks sintaksis Sunda yang identik di korpus latih, sehingga LM terkadang mengganti register pronomina yang diucapkan penutur.
6. **Konfusi Fonetik Khas Bahasa Sunda dan Bahasa Lisan:** Konfusi karakter tertinggi adalah `a <-> e` (229×), konsonan bersuara/tak-bersuara (`b <-> p`, `g <-> k`), `r <-> d`, serta reduksi diftong `eu -> e` (`leumpang -> lempang`). Penutur `S05` memiliki WER tertinggi (`77,8%`) akibat ucapan sangat spontan, pengisi jeda (*fillers* `ee`, `nya`), dan campur kode bahasa Indonesia yang tinggi.

---

## 9. Kesimpulan dan Keterbatasan

### Kesimpulan
1. Sistem ASR bahasa Sunda berbasis **wav2vec 2.0 (`facebook/wav2vec2-xls-r-300m`) + CTC** berhasil diimplementasikan dan dievaluasi secara ketat menggunakan validasi silang 5-*fold* *speaker-independent*.
2. Peningkatan kinerja terjadi secara konsisten pada setiap tahapan perbaikan: *zero-shot* Indonesian wav2vec 2.0 (`76,95%` WER) → *fine-tuning* XLS-R korpus sendiri (`56,57%`) → penambahan data Kelompok 4 (`49,09%`) → *beam search* 4-gram KenLM (**`46,44%` WER / `18,25%` CER**).
3. Pada segmen membaca berreferensi bersih (`S09–S10`), sistem wav2vec 2.0 + K04 + KenLM mencapai **34,5% WER**, melampaui model eksternal `whisper-medium-sundanese` (`37,5%` WER).

### Keterbatasan
- Jumlah penutur unik masih kecil (10 penutur utama + 8 penutur K04) dengan sebaran usia dan dialek yang belum merata.
- Transkrip `S07` dan `S08` masih berupa draf ASR yang belum dikoreksi manual penuh sehingga memengaruhi skor perbandingan terhadap Whisper.
- Pelipatan diakritik `é -> e` meningkatkan konsistensi pelatihan, namun menghilangkan pembedaan ortografis antara /ə/ (`e`) dan /e/ (`é`) pada keluaran teks.

---

## 10. Saran Perbaikan

1. **Perluasan Korpus Lintas-Dialek & Usia:** Menggabungkan korpus lebih banyak kelompok mitra (misalnya Kelompok 8) dan penutur dari wilayah Priangan/Banten/Cirebon untuk menekan angka OOV (`77,7%`).
2. **Korpus Teks Eksternal untuk KenLM:** Melatih 4-gram KenLM menggunakan korpus teks bahasa Sunda yang jauh lebih besar (seperti Wikipedia Bahasa Sunda) agar pemulihan kata OOV dan ejaan lebih kuat tanpa mengorbankan pronomina.
3. **Eksplorasi *Learning Rate* Lebih Rendah (`1e-4`):** Ablasi Fold 3 (`exp5_lr1e-4`) menunjukkan `lr = 1e-4` menurunkan `val WER` lebih jauh (`82,6% → 81,2%`, `CER 46,5% → 43,9%`), sehingga layak dijalankan pada seluruh 5 fold di iterasi berikutnya.
4. **Koreksi Manual Penuh untuk `S07–S08`** agar seluruh 10 penutur memiliki referensi emas bebas bias ASR.

---

## 11. Referensi

1. Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS 2020.
2. Babu, A., Wang, C., Tjandra, A., et al. (2021). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale*. Interspeech 2022.
3. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006.
4. Park, D. S., Chan, W., Zhang, Y., et al. (2019). *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*. Interspeech 2019.
5. Heafield, K. (2011). *KenLM: Faster and Smaller Language Model Queries*. WMT 2011.
6. Pretrained models: `facebook/wav2vec2-xls-r-300m`, `indonesian-nlp/wav2vec2-large-xlsr-indonesian`, `saddadnabbil/whisper-medium-sundanese` (Hugging Face Hub).
7. Pustaka perangkat lunak: PyTorch `2.14.1`, Hugging Face Transformers `5.22.1`, `jiwer`, KenLM (`lmplz`), Gradio.

---

## 12. Link Repository GitHub & Pembagian Tugas Kelompok

- **Repository Kode & Hasil (Fase 2):** https://github.com/aldoyfa/sundanese-asr
- **Repository Korpus (Fase 1):** https://github.com/aldoyfa/sundanese-corpus
- **Penyimpanan Model & Hasil Eksperimen:** https://drive.google.com/drive/folders/1U74DAKdxf_80ejOCEu9b6Hdyh_Fv6-q_ *(tambahkan juga tautan Hugging Face Hub setelah unggah checkpoint terbaik)*

### Pembagian Tugas (3 Anggota — Disesuaikan dari Template 5 Anggota)
| Anggota | Tanggung Jawab |
|---|---|
| **Aldoy** | Koordinasi data & pembagian 5-fold, penyelarasan skrip S01–S06, *pipeline* pelatihan & eksperimen Colab (`Exp 1–5`, KenLM, Whisper) |
| **Nadhif** | Pemeriksaan kualitas data/K04, evaluasi WER/CER, analisis kesalahan (OOV, SNR, konfusi karakter/kata) |
| **Rabbani** | Integrasi demo Gradio (`demo/app.py`), dokumentasi `README.md`, penyusunan laporan 12 bagian, dan materi presentasi Minggu ke-15 |
