# Outline Presentasi & Demonstrasi Minggu ke-15 — IF4071 Fase 2

**Kelompok 6 (Aldoy, Nadhif, Rabbani)** — *ASR Bahasa Sunda Menggunakan wav2vec 2.0 + CTC*  
Durasi target: ~10–12 menit presentasi + 2–3 menit demo langsung + tanya jawab.

---

## Susunan Slide (Sesuai 9 Poin Wajib Spesifikasi)

### Slide 1 — Judul & Tim
- Judul: **Pembangunan Sistem Pengenal Ucapan (ASR) Bahasa Sunda dengan wav2vec 2.0 + CTC**
- Kelompok 6 (Aldoy, Nadhif, Rabbani) — IF4071 Pemrosesan Ucapan.

### Slide 2 — Bahasa Daerah & Karakteristik Korpus *(Poin 1)*
- **Korpus Kelompok 6 (Fase 1):** 10 penutur (5L/5P, 16 kHz mono 16-bit WAV), **702 segmen layak (114,5 menit)**, terdiri dari ucapan spontan (`S01–S08`) dan membaca naskah (`S09–S10`, termasuk `S10` usia 50–59 tahun).
- **Korpus Mitra (Kelompok 4, `K04`):** **1.142 segmen (78,0 menit)** dari 8 penutur tambahan, digunakan **khusus untuk pelatihan** (tidak pernah masuk *val*/*test*).
- **Tantangan data:** penutur terbatas, inkonsistensi diakritik `é` vs `e`, segmen `[NAME]` yang tidak dibisukan, dan variasi SNR antar-rekaman.

### Slide 3 — Teknik Pemodelan & Alasan Pemilihan *(Poin 2)*
- **Teknik:** **wav2vec 2.0 + CTC** (`facebook/wav2vec2-xls-r-300m` & perbandingan transfer dari `indonesian-nlp/wav2vec2-large-xlsr-indonesian`).
- **Alasan:**
  1. *Self-supervised* multibahasa (128 bahasa, 436 ribu jam) efektif untuk *low-resource ASR* (~1,3–2,6 jam data latih).
  2. *End-to-end* langsung dari audio mentah ke karakter tanpa butuh kamus fonem Sunda.
  3. Mendukung integrasi *beam search* dengan 4-gram KenLM.

### Slide 4 — Arsitektur Model & Alur Kerja Sistem *(Poin 3)*
- Diagram alur:
  `Audio 16 kHz` → `Normalisasi FeatureExtractor` → `CNN Feature Encoder (frozen)` → `24-Layer Transformer (SpecAugment + Layerdrop)` → `Linear CTC Head (28 karakter)` → `Greedy / 4-gram KenLM Beam Search` → `Teks Sunda`.
- **Validasi Silang 5-Fold *Speaker-Independent*:** 7 penutur latih (+8 penutur K04 di Exp 3–4), 1 penutur validasi, 2 penutur uji — nol kebocoran penutur & kosakata.

### Slide 5 — Implementasi, Preprocessing & Skenario Eksperimen *(Poin 4)*
- **Preprocessing kunci:** pelipatan diakritik `é -> e`, eksklusi 9 segmen `[NAME]` *unmuted* & `[unclear]`, penyelarasan naskah `S01–S06` (413 segmen dibersihkan).
- **Temuan teknis pelatihan:** *early stopping* dini (`patience=6`) memutus CTC saat fase *blank collapse* (epoch 1–11); solusinya `patience=0`, `lr=2e-4`, *cosine schedule*, `bf16`/`fp16`.
- **5 Eksperimen terarah + 1 Pembanding:**
  - `Exp 1`: XLS-R 300M (own) | `Exp 2a/2b`: Indo wav2vec 2.0 (zero-shot & FT) | `Exp 3`: +K04 | `Exp 4`: +4-gram KenLM | `Exp 5`: Ablasi Fold 3 (`val`) | `Ref`: Whisper-medium Sundanese.

### Slide 6 — Hasil Evaluasi Utama WER & CER *(Poin 5)*
- Tampilkan grafik batang / tabel progresif (5-fold *pooled*, n = 702):
  - `Exp 2a` (Indo zero-shot): **76,95% WER** | 27,48% CER
  - `Exp 2b` (Indo fine-tuned): **63,01% WER** | 22,25% CER
  - `Exp 1` (XLS-R own): **56,57% WER** | 20,14% CER
  - `Exp 3` (XLS-R + K04): **49,09% WER** | 18,37% CER *(std turun 11,0% → 8,5%)*
  - **`Exp 4` (+ 4-gram KenLM): `46,44% WER` | `18,25% CER`** *(terbaik di seluruh 5 fold!)*
  - `Ref` (Whisper zero-shot): 39,23% WER | 15,61% CER
- **Highlight utama:** Pada segmen *read* bersih (`S09–S10`), **`exp4_kenlm` (34,5% WER) mengalahkan Whisper-medium (37,5% WER)!**

### Slide 7 — Contoh Audio & Hasil Transkripsi *(Poin 6)*
- Putar 2–3 klip pendek + tampilkan tabel (Referensi vs Prediksi `exp4_kenlm`, WER, CER):
  1. **Sempurna (`0,0% WER`, S06):** `lamun mulang kuring sok ngarasa leuwih santai`
  2. **Kesalahan ringan (`27,8% WER`, S06):** `kuring -> abdi`, `kulawarga -> kalawarga`
  3. **Model lebih benar dari referensi draf (S08):** prediksi `sanggeus gugah ... beberes ... jadwal` vs draf `sanges guga ... beberas ... jadual`
  4. **Kasus sulit (`72,7% WER`, S05):** campur kode & *filler*.

### Slide 8 — Analisis Kesalahan & Tantangan *(Poin 7)*
- **OOV vs In-Vocab:** Error kata OOV **77,7%** vs kata dikenal **35,6%** (>2× lipat).
- **Kualitas Rekaman (`qc_report.csv`):** SNR `< 35 dB` rata-rata **69,5% WER** vs `35–40 dB` **48,5% WER**.
- **Efek KenLM:** Memperbaiki ejaan secara konsisten (-2,65% WER), namun memunculkan tukar pronomina `kuring <-> abdi` (87×).
- **Konfusi fonetik Sunda:** `a <-> e` (229×), `b <-> p`, `g <-> k`, `r <-> d`, `eu -> e`.
- **Bias referensi Whisper:** Skor rendah Whisper di `S07` (19,8%) & `S08` (19,2%) berasal dari draf Whisper yang belum dikoreksi manual.

### Slide 9 — Demonstrasi Sistem Langsung *(Poin 9)*
- Jalankan `demo/app.py` (Gradio) dengan model terbaik (`exp3_xlsr_k04/fold4/best` + `lm.arpa`):
  1. Unggah / klik 1–2 klip contoh bahasa Sunda yang sudah disiapkan (`--examples`).
  2. Rekam langsung ucapan pendek bahasa Sunda lewat mikrofon (2–10 detik) dan tampilkan hasil transkripsi.

### Slide 10 — Kesimpulan & Pengembangan Lanjutan *(Poin 8)*
- **Kesimpulan:** Fine-tuning XLS-R 300M + penggabungan korpus mitra (K04) + 4-gram KenLM berhasil menurunkan WER hingga **46,44%** (dan **34,5%** pada ucapan baca bersih, melampaui Whisper zero-shot).
- **Pengembangan:** Tambah penutur lintas-dialek, latih KenLM dengan korpus teks Sunda besar (Wikipedia Sunda), dan uji `lr = 1e-4` penuh di 5 fold (terbukti unggul di ablasi Fold 3).

---

## Panduan Tanya Jawab (Wajib Dipahami Ketiga Anggota)

1. **Kenapa memakai 5-fold *speaker-independent* dan bukan split acak 80/20?**  
   Jika split acak per segmen, suara penutur yang sama masuk ke train dan test sehingga WER turun semu (model menghafal suara penutur). Dengan 5-fold *speaker-independent*, seluruh 10 penutur diuji sebagai penutur tak dikenal (*unseen speakers*).
2. **Kenapa *feature encoder* CNN dibekukan?**  
   CNN awal sudah terlatih mengekstrak fitur akustik dasar dari 436 ribu jam audio. Membekukannya mencegah *overfitting* pada korpus kecil (~1,3–2,6 jam) dan mempercepat pelatihan.
3. **Kenapa `exp1` sempat 100% WER lalu berhasil turun ke 56,6%?**  
   Pada CTC *low-resource*, model memprediksi token *blank* di epoch-epoch awal (`eval_wer = 1,0` hingga epoch ~11). *Early stopping* berbasis WER terlalu cepat menghentikan pelatihan; setelah dimatikan dan `lr` diturunkan ke `2e-4`, model melewati fase *blank collapse* dan konvergen normal.
4. **Kenapa `exp2b` (Indonesian wav2vec 2.0) rata-ratanya kalah dari `exp1` padahal Fold 2–3 lebih bagus?**  
   *Checkpoint* CTC Indonesia sudah sangat terspesialisasi pada fonotaktik & ejaan Indonesia, sehingga adaptasinya lebih sensitif terhadap kombinasi penutur tiap fold (simpangan baku `±20,1%` vs `±11,0%` pada XLS-R mentah).
5. **Bagaimana cara kerja 4-gram KenLM pada *beam search* CTC?**  
   Alih-alih mengambil karakter probabilitas tertinggi per *frame* (*greedy*), *beam search* mempertahankan 50 kandidat kalimat teratas dan menambahkan skor log-probabilitas n-gram bahasa Sunda (`alpha = 0,5`) setiap kali sebuah kata selesai, sehingga memperbaiki ejaan yang secara akustik mirip.

---

## Checklist Sebelum Demo Minggu ke-15
- [ ] Unduh folder `exp3_xlsr_k04/fold4/best` dan `exp4_kenlm/fold4/lm.arpa` dari Drive ke laptop (atau jalankan di Colab dengan `--share`).
- [ ] Siapkan 2–3 klip `.wav` uji (misalnya dari `S09` atau `S06`) untuk `--examples` sebagai cadangan jika mikrofon ruangan bising.
- [ ] Uji jalankan: `python demo/app.py --model path/to/best --lm path/to/lm.arpa --examples clip1.wav clip2.wav`.
- [ ] Unggah checkpoint terbaik ke Hugging Face Hub dan cantumkan tautannya di `README.md` serta Bagian 12 laporan.
