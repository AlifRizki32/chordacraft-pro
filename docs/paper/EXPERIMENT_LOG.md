# ChordaCraft v1 — Experiment Log & SINTA 2 Research Archive

Dokumen ini mencatat kronologi lengkap eksperimen pelatihan, evaluasi objektif (*locked Quality Gate*), serta analisis kritis model simbolik **Harmonia (~25.9M parameter)** dan **Groove (~3.3M parameter)** dengan arsitektur *100% Free / Rp 0 Static Web + HF Hub* (`AGENT_RULES.md`).

---

## 1. Ringkasan Eksekusi & Komputasi (Tahap 01–04D)

| Tahap | Deskripsi | Platform / Akselerator | Durasi | Status | Commit / Artefak |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01 & 01.5** | Monorepo v1, locked `vocab.json` (`383`/`196`), Rust Core (`wasm` + PyO3) | Lokal Windows + Kaggle Probe | — | `GO` | `4f7cd54` |
| **02** | Kurasi PDMX (`254,077 → 56,745`) & GMD (`1,150`), split anti-leakage (`overlap=0`), 200 golden vectors, 50 audit WAV | Kaggle CPU (`4 cores, 31 GB RAM`) | `8.89 mnt` | `GO` | `0798477`, `01_dataset/stage02_summary.json` |
| **03** | Mesin training DDP, `audit_gate.py` (LOCKED), sanity check T4 (overfit `0.0461`, VRAM `8.77 GB`, `10,560 tok/s`, resume diff `3.81e-6`) | Google Colab `1× Tesla T4` | `~12 mnt` | `GO` | `c4d60c0` |
| **04A** | Baseline Markov 4-gram (Harmonia & Groove) + Training **Groove v1** + 10 audit `.mid`/`.wav` | Kaggle `Tesla T4` (`SDPA=efficient_attention`, `AdamW_fused`) | `5.93 mnt` | `GO` (`gate_passed: true`) | `bfa5591`, `03_eval_reports/groove_v1_audit_report.json` |
| **04B–D** | Pipeline berantai **Harmonia S1 → S2 FIM → S3 Polish** + Evaluasi Terkunci + 10 audit `.mid`/`.wav` | Kaggle `2× Tesla T4 DDP` (`torchrun`, packing `train`, `SDPA=efficient_attention`) | `277.97 mnt` (`4.63 jam`) | **Training `done`**, Eval `4/6 gate` *(Audit)* | `ae62786`, `03_eval_reports/harmonia_final_audit_report.json` |

---

## 2. Arsitektur Model & Hiperparameter

| Komponen | Model A — **Harmonia** | Model B — **Groove** |
| :--- | :--- | :--- |
| Arsitektur Dasar | `LlamaForCausalLM` (RoPE, SwiGLU, RMSNorm, Pre-Norm, `tie_word_embeddings=True`) | `LlamaForCausalLM` (RoPE, SwiGLU, RMSNorm, Pre-Norm, `tie_word_embeddings=True`) |
| Parameter Unik | `25,894,912` (~25.9M) | `3,263,744` (~3.3M) |
| Dimensi Model | `8 layers`, `d_model=512`, `8 heads`, `FFN=1408` | `4 layers`, `d_model=256`, `4 heads`, `FFN=704` |
| Panjang Konteks & Vocab | `2048` token \| `383` token REMI+ | `1024` token \| `196` token REMI+ |
| Attention & Presisi | PyTorch `SDPA` (`efficient_attention`) + FP16 autocast + Loss FP32 | PyTorch `SDPA` (`efficient_attention`) + FP16 autocast + Loss FP32 |
| Dropout / Weight Decay | `attn_dropout = 0.10`, `wd = 0.10` | `attn_dropout = 0.15`, `wd = 0.15` |
| Global Effective Batch | `64` sekuens (`2 GPU × 16 × accum 2`) | `64` sekuens (`1 GPU × 32 × accum 2`) |

### Kurikulum Harmonia (S1 → S2 → S3)

| Sub-Tahap | Komposisi Data & Augmentasi | Schedule LR (`AdamW fused`) | Target / Step Aktual | Token Dilihat | Throughput Rata-rata | Peak VRAM / GPU | Best Val Loss (`Val PPL`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S1 Pretrain** | `100% TASK_CONT`, `±5` semitone PyO3, tempo `±1` bin, bar-aligned packing | Cosine `6e-4 → 6e-5`, warmup `1000` | `3815 / 3815` (`completed_clean`) | `492,496,058` | `46,421.5 tok/s` | `8.968 GB` | `0.35569` (`1.4272`) |
| **S2 FIM** | `70% TASK_CONT + 30% TASK_FIM` (`1–8` bar), `WeightedRandomSampler` (`DDP`), bobot dari `s1/best` | Cosine `3e-4 → 3e-5`, warmup `500` | `1908 / 1908` (`completed_clean`) | `246,322,680` | `46,423.7 tok/s` | `8.968 GB` | `0.35274` (`1.4230`) |
| **S3 Polish** | `rated_dedup` + top-20% unrated, `70/30 CONT/FIM`, early stopping `patience=4` | Cosine `1e-4 → 2e-5`, warmup `100` | `250 / 382` (`early_stopped_clean`) | `32,292,348` | `42,615.3 tok/s` | `8.968 GB` | `0.35394` (`1.4247`) |
| **Total Harmonia** | — | — | `5,973` step (`4.63 jam`) | **`771,111,086`** | **`45,153.5 tok/s`** | **`8.968 GB`** | Eval akhir: `1.4093` PPL |

**Catatan Groove v1 (`04A`):** Dilatih pada `818,792` token GMD train (+ velocity jitter `±8%`) selama `800` step (`early_stopped_clean`, `23,169,804` token dilihat, `65,699.4 tok/s` rata-rata / `73,695.2 tok/s` pada step 50, Peak VRAM `2.274 GB`). `best_ckpt` tercapai di step `550` (`val_loss = 1.60107`, `val_ppl = 4.9583`).

---

## 3. Hasil Quality Gate Terkunci (`ml/eval/audit_gate.py`)

### A. Baseline Markov 4-gram (`03_eval_reports/markov_4gram_baselines.json`)
- **Harmonia Markov 4-gram:** `val_nll = 1.99473`, **`val_ppl = 7.3502`** | `test_nll = 1.97920`, **`test_ppl = 7.2369`** (`8M` train tokens, `77,950` konteks unik).
- **Groove Markov 4-gram:** `val_nll = 2.67995`, **`val_ppl = 14.5844`** | `test_nll = 2.60225`, **`test_ppl = 13.4941`** (full train split, `37,161` konteks unik).

### B. Ringkasan Capaian Quality Gate (Groove v1 & Harmonia S3)

| Model | Metrik Quality Gate | Hasil Model | Ambang Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Groove v1** | Validation PPL vs Markov 4-gram | **`4.9583`** vs `14.5844` | `< 14.5844` | **LULUS** |
| **Groove v1** | Syntax Validity (unconstrained) | **`100.0%`** | `>= 98.0%` | **LULUS** |
| **Groove v1** | Drum `Bar_FILL` Accuracy | **`100.0%`** | `>= 90.0%` | **LULUS** |
| **Harmonia S3** | Validation PPL vs Markov 4-gram | **`1.4093`** vs `7.3502` (**5.22×** lebih baik) | `< 7.3502` | **LULUS** |
| **Harmonia S3** | Syntax Validity (tanpa grammar mask) | **`100.0%`** | `>= 98.0%` | **LULUS** |
| **Harmonia S3** | Forced Chord Adherence | **`78.75%`** | `>= 85.0%` | **BELUM LULUS** (`-6.25 pp`) |
| **Harmonia S3** | KL Pitch-Class vs Markov 4-gram | **`0.06170`** vs `0.01459` | `<= 0.03459` | **BELUM LULUS** *(bias prompt val vs test)* |
| **Harmonia S3** | Density Control Spearman $\rho$ | **`0.9216`** | `>= 0.70` | **LULUS** |
| **Harmonia S3** | 4-Bar N-gram Memorization | **`0.0%`** | `< 1.0%` | **LULUS** |
| **Harmonia S3** *(ekstra)* | FIM Junction Continuity (`jump_ratio`) | `7.281` vs `4.973` st (`ratio = 1.464`) | Diagnostik | Perlu evaluasi lanjut |

---

## 4. Analisis Kritis Anomali Metrik & Audit Sampel Audio

1. **Generalisasi & Tidak Ada Overfitting pada Harmonia S1 → S2 → S3:**
   - Pada akhir **S1**, `val_loss = 0.35569` bahkan sedikit lebih rendah daripada rata-rata 20 step terakhir `train_loss = 0.36632` (gap `-0.01063`, wajar karena dropout `0.10` + transposisi ±5 semitone aktif saat training dan mati saat validasi).
   - Pada **S2 (FIM 30%)**, `val_loss` turun lagi menjadi **`0.35274`** (`val_ppl = 1.4230`, gap `-0.02041`) meski mempelajari tugas *infill* dua arah sekaligus.
   - Pada **S3 (Polish)**, `best_val_loss = 0.35394` dicapai di step 50 dan *early stopping* menghentikan run di step 250 dengan pantulan (*rebound*) sangat kecil (`+0.00234`), sedangkan evaluasi akhir 48-batch pada `harmonia_s3_polish/best` mencapai **`val_ppl = 1.4093`** (`val_loss ≈ 0.3431`).
2. **Akar Masalah `chord_adherence_pct = 78.75%` (< 85%):**
   - Evaluasi `generate_forced_chord_samples()` memakai *unconstrained top-p sampling* (`T=0.85, top_p=0.90`) tanpa grammar/harmonic logit mask. Akibatnya model sesekali menghasilkan *passing tones* atau ekstensi (misalnya `C:maj7` / `A:min7`) yang oleh *template matcher* `annotate_bars_chords()` dianggap berbeda dari label paksa triad (`C:maj` / `A:min`). Saat inferensi produksi di Rust WASM (Bab 08), *harmonic guidance / grammar mask* + suhu lebih terkendali (`T=0.75–0.80`) dapat menaikkan kepatuhan akor, atau bila target gate *unmasked* ingin `>= 85%`, evaluasi ulang dengan *decoding* yang sedikit lebih konservatif / penyetelan S3 patut diuji.
3. **Akar Masalah `kl_pitch_class_model = 0.06170` (> `0.03459`):**
   - Audit kode `ml/eval/run_harmonia_eval.py` menemukan asimetri prompt: `markov_sequences` diberi prompt awal `test_refs[i][:16]` (sehingga 100% mewarisi distribusi nada dasar `harmonia_test.bin` yang dijadikan referensi KL), sementara `generated_unconstrained` diberi prompt dari `harmonia_val.bin` (`val_ds[i]`), yang proporsi nada dasarnya berbeda dengan subset 80 sekuens `harmonia_test.bin`. Oleh karena itu angka `0.06170` tidak mencerminkan kegagalan distribusi nada model secara murni, melainkan perbedaan prompt *val* vs *test* (tetap dicatat jujur tanpa mengubah `audit_gate.py`).
4. **Audit Musikal 10 File `.mid`/`.wav` Akhir Harmonia (`03_eval_reports/harmonia_musical_anomaly_audit.json`):**
   - **9/10 sampel** memiliki kekayaan nada wajar (`5–7` pitch-class unik, durasi `5.45s–15.79s`, `50–69` not, polifoni `0.43–1.00` pada 7 sampel).
   - **Anomali Repetisi pada `sample_08.mid`:** Terdeteksi osilasi oktaf monoton (`Bb2`–`Bb3`, hanya `2` pitch-class unik, `pitch_4gram_repetition_ratio = 0.8462`, `max_4gram_repeats = 7`). Hal ini menunjukkan perlunya **repetition penalty (`~1.10–1.15`)** pada sampler inferensi Tahap 05/06.
   - **Anomali Velocity Datar:** `9/10` sampel memiliki `velocity_std = 0.0` (bin velocity tunggal bawaan banyak skor MusicXML PDMX), sehingga fitur *humanizer* di Rust Core sangat krusial saat rilis web.
   - **Lonjakan Pitch Polifonik (`11–17` kali `>12` semitone) & `FIM jump_ratio = 1.464`:** Sebagian besar lonjakan `>12 st` pada `sample_02/03/05/09/10` berasal dari pergantian event MIDI tangan kiri (bass) dan tangan kanan (melodi) yang di-arpeggio; namun rasio lompatan FIM (`7.281` vs `4.973` st) perlu didengarkan dan dievaluasi lebih lanjut pada uji dengar.

---

## 5. Daftar Tahap Berikutnya (Menunggu Audit Telinga & Keputusan GO)
- **Tahap 05** *(belum dijalankan)*: Ekspor ONNX FP32/FP16 & Kuantisasi INT8 + Paritas Token → arsip di `docs/paper/04_ablation_and_onnx/`.
- **Tahap 06** *(belum dijalankan)*: Web Studio + Benchmark Latensi + Human Listening Test → arsip di `docs/paper/05_listening_test/`.
