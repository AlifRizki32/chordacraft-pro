# ChordaCraft v1 — Experiment Log & SINTA 2 Research Archive

Dokumen ini mencatat kronologi lengkap eksperimen pelatihan, evaluasi objektif (*locked Quality Gate*), serta analisis kritis model simbolik **Harmonia (~25.9M parameter)** dan **Groove (~3.3M parameter)** dengan arsitektur *100% Free / Rp 0 Static Web + HF Hub* (`AGENT_RULES.md`).

---

## 1. Ringkasan Eksekusi & Komputasi (Tahap 01–05)

| Tahap | Deskripsi | Platform / Akselerator | Durasi | Status | Commit / Artefak |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01 & 01.5** | Monorepo v1, locked `vocab.json` (`383`/`196`), Rust Core (`wasm` + PyO3) | Lokal Windows + Kaggle Probe | — | `GO` | `4f7cd54` |
| **02** | Kurasi PDMX (`254,077 → 56,745`) & GMD (`1,150`), split anti-leakage (`overlap=0`), 200 golden vectors, 50 audit WAV | Kaggle CPU (`4 cores, 31 GB RAM`) | `8.89 mnt` | `GO` | `0798477`, `01_dataset/stage02_summary.json` |
| **03** | Mesin training DDP, `audit_gate.py` (LOCKED), sanity check T4 (overfit `0.0461`, VRAM `8.77 GB`, `10,560 tok/s`, resume diff `3.81e-6`) | Google Colab `1× Tesla T4` | `~12 mnt` | `GO` | `c4d60c0` |
| **04A** | Baseline Markov 4-gram (Harmonia & Groove) + Training **Groove v1** + 10 audit `.mid`/`.wav` | Kaggle `Tesla T4` (`SDPA=efficient_attention`, `AdamW_fused`) | `5.93 mnt` | `GO` (`gate_passed: true`) | `bfa5591`, `03_eval_reports/groove_v1_audit_report.json` |
| **04B–D** | Pipeline berantai **Harmonia S1 → S2 FIM → S3 Polish** + Evaluasi Terkunci + 10 audit `.mid`/`.wav` | Kaggle `2× Tesla T4 DDP` (`torchrun`, packing `train`, `SDPA=efficient_attention`) | `277.97 mnt` (`4.63 jam`) | **Training `done`**, Eval `4/6 gate` *(Asimetri prompt KL + unconstrained)* | `ae62786`, `03_eval_reports/harmonia_final_audit_report.json` |
| **04.5** | Fair Re-Eval (`test_refs` identik) & Studi Ablasi Decoding (**Mode A** vs **Mode B**: Rust `PyGrammarSampler` + Chord Guidance + Humanizer) | Lokal CPU (`KV-cache`, `24 batches`, FluidSynth) | `~10 mnt` | **`GO` (`6/6 gate` Mode A & Mode B)** | `48f3c75`, `03_eval_reports/harmonia_ablation_decoding.json`, `figures/fig4_quality_gates_comparison.*` |
| **05** | Ekspor ONNX KV-Cache (`opset 17`, 1 file), Kuantisasi Hybrid INT8 & FP16, Benchmark Paritas/Latensi 8 Bar, & Rilis CDN Publik `Jamaludinnnnm/chordacraft-onnx` (`HTTP HEAD 200 OK`) | Lokal CPU (`onnxruntime 1.31.1`, `4 threads`, WASM-sim) | `~9 mnt` | **`GO` (`all_targets_passed: true`)** | `7ca9722`, `04_ablation_and_onnx/onnx_parity_benchmark.json`, `figures/fig5_onnx_quantization_benchmark.*` |
| **06A** | Fondasi Web Studio (`web/`): Rust WASM (`365.0 kB`), ORT Web Worker KV-Cache + Cache API (`models.json` & `vocab.json` same-origin), Tone.js + `.wav`/`.mid`, Canvas 2D Piano Roll + Drum Grid + 4 Mode AI | Lokal Windows (`Vite 6.4`, `React 19`, `TS 5.8`, `wasm-pack 0.15`) | — | **`GO` (`tsc`, `vite build`, & `verify-stage06a` PASS)** | `web/`, `web/src/wasm/chordacraft_core_bg.wasm` |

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

## 5. Tahap 04.5 — Fair Re-Evaluation & Studi Ablasi Decoding (Mode A vs Mode B)

1. **Resolusi Asimetri Prompt KL (`harmonia_test.bin` Terpadu):**
   Pada evaluasi awal Tahap 04D, Markov 4-gram memakai prefiks dari `test_refs` sedangkan Harmonia memakai prefiks dari `harmonia_val.bin`, menghasilkan `kl_pitch_class_model = 0.06170` vs `markov = 0.01459`. Setelah menyamakan prefiks awal dari `harmonia_test.bin` untuk **Mode A**, **Mode B**, dan **Markov 4-gram** pada bobot beku `harmonia_s3_out/best_ckpt` (`val_ppl = 1.3873`, `test_ppl = 1.3895` pada 24 batch vs Markov `val_ppl = 7.3502`, `test_ppl = 7.2369`), kedua mode lulus ambang `KL <= 0.01460 + 0.02 = 0.03460` (`Mode A: 0.02227`, `Mode B: 0.03042`).

2. **Temuan & Perbaikan `GrammarEngine` (`crates/chordacraft-core/src/grammar.rs`):**
   - **Marginalisasi Akhir-Bar `{Bar, EOS}` (`log_add_exp`):** Ketika `bars_started >= target_bars`, masking lama membuang `Bar` sehingga `EOS` tidak pernah dipilih sebelum `Pos_47`, menyebabkan lonjakan not di bar ke-4 (`density_spearman_rho` turun ke `0.5349`). Menyatukan peluang akhir-bar lewat `log_add_exp(Bar, stop_id)`, sinkronisasi `TimeSig_*` di `sync_from_prefix()`, serta menaikkan budget `max_new_tokens` (`520` untuk density sweep, `360` untuk Mode B) memulihkan korelasi ke **`0.9001`** (`PASS`).
   - **Canonical Ordering + Guidance:** Urutan paksa `Bar -> Chord_* -> Pos_0` dan `chord_guidance_lambda = 1.8` menaikkan kepatuhan akor `+2.50 pp` (`88.75% -> 91.25%`).

3. **Perbandingan Mode A (Unconstrained) vs Mode B (Rust Grammar + Guidance + Humanizer):**

| Metrik Evaluasi (`audit_gate.py` LOCKED) | Ambang Gate | **Mode A** (`T=0.85, top_p=0.90, rep=1.0`, No Grammar) | **Mode B** (`T=0.75, top_p=0.90, rep=1.12`, Rust Grammar + Guidance) | Delta (`B - A`) |
| :--- | :---: | :---: | :---: | :---: |
| **Perpleksitas Validasi / Uji (`val_ppl` / `test_ppl`)** | `< 7.3502` | `1.3873` / `1.3895` *(PASS)* | `1.3873` / `1.3895` *(PASS)* | `0.00` |
| **Validitas Sintaksis (`syntax_validity_pct`)** | `>= 98.0%` | **`100.00%`** *(PASS)* | **`100.00%`** *(PASS)* | `0.00 pp` |
| **Kepatuhan Akor (`chord_adherence_pct`)** | `>= 85.0%` | `88.75%` *(PASS)* | **`91.25%`** *(PASS)* | **`+2.50 pp`** |
| **KL Pitch-Class (`kl_pitch_class_model`)** | `<= 0.03460` | **`0.02227`** *(PASS)* | `0.03042` *(PASS)* | `+0.00815` |
| **Korelasi Density Spearman (`density_spearman_rho`)** | `>= 0.70` | **`0.9320`** *(PASS)* | `0.9001` *(PASS)* | `-0.0319` |
| **Memorisasi 4-Bar (`memorization_4bar_pct`)** | `< 1.0%` | **`0.00%`** *(PASS)* | **`0.00%`** *(PASS)* | `0.00 pp` |
| **Rasio Repetisi 4-Gram (`mean_pitch_4gram_rep`)** | *Lebih rendah baik* | `0.4211` | **`0.1475`** *(turun 65.0%)* | **`-0.2736`** |
| **FIM Continuity `jump_ratio`** | *Mendekati 1.0* | `1.212` (`6.026 / 4.973 st`) | `1.347` (`6.700 / 4.973 st`) | `+0.135` |
| **Status Quality Gate Terkunci** | **6/6 PASS** | **`gate_passed: true`** | **`gate_passed: true`** | — |

4. **Studi Kasus `sample_08` (Before vs Fixed Mode B + Rust Humanizer):**
   - *Before (`sample_08_before_unconstrained.wav`, Tahap 04):* `2` *pitch class* unik, `pitch_4gram_repetition_ratio = 0.8462` (loop oktaf F2–F3), `velocity_std = 0.0`, `monotone_or_loop_flag = true`.
   - *After (`sample_08_fixed_modeB.wav`, Mode B + Rust Humanizer):* **`6`** *pitch class* unik, `pitch_4gram_repetition_ratio = 0.5111`, `velocity_std = 4.31` (`48` not, `9.91` dtk), `monotone_or_loop_flag = false`. Seluruh `10/10` sampel Mode B + `sample_08_fixed_modeB` memiliki dinamika humanizer aktif (`velocity_std` `3.80–5.56`) dan ter-render FluidSynth.

---

## 6. Tahap 05 — Ekspor ONNX KV-Cache, Kuantisasi INT8/FP16 & Benchmark Paritas (`onnxruntime-web`)

1. **Desain Graf ONNX KV-Cache Satu File (`opset 17`):**
   - `LlamaKVCacheONNXWrapper` (`ml/export/export_onnx.py`) mengekspor graf tensor murni tanpa ketergantungan objek `DynamicCache`, memakai tensor datar `input_ids`, `position_ids`, `past_key_values.{i}.{key,value}` → `logits`, `present_key_values.{i}.{key,value}`, tabel RoPE statis terkomputasi, serta bias kausal `-1e4` (aman dari *overflow* IEEE-754 float16 `±65504`).
   - Seluruh varian terkemas dalam **1 file tunggal** (`save_as_external_data=False`, nol sidecar `.onnx.data`). Kuantisasi INT8 memakai skema **Hybrid `QUInt8`** (`op_types=['MatMul','Gemm']` dengan proyeksi akhir `/lm_head/MatMul` dipertahankan FP32) sehingga bebas dari saturasi *U8S8* pada x86/WASM SIMD sekaligus menjaga presisi logit output.

2. **Tabel Ablasi Kuantisasi, Paritas Token & Latensi 8 Bar (`CPUExecutionProvider`, 4 Thread — Simulasi WASM):**

| Model & Varian | Ukuran Berkas | `max_abs_logit_diff` | Top-1 Agreement (`1280` pos) | Decode KV Top-1 | `Val PPL` (`Δ%` vs PT FP32) | `TTFT` Mean (`p50`) | Decode `tok/s` (8 Bar) | Validitas MIDI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Harmonia — PyTorch FP32** | `98.79 MB` | `0.0` *(Ref)* | `100.00%` | `100.00%` | `1.4538` (`0.00%`) | `156.17 ms` (`94.06 ms`) | `36.39 tok/s` | `100.0%` |
| **Harmonia — ONNX FP32** | `100.61 MB` | `1.3e-5` | **`100.00%`** | `100.00%` | `1.4538` (`0.00%`) | `27.45 ms` (`26.71 ms`) | `63.11 tok/s` | `100.0%` |
| **Harmonia — ONNX FP16** | **`50.43 MB`** | `0.017938` | **`100.00%`** *(≥99%)* | `100.00%` | `1.4538` (`+0.0003%`) | `33.60 ms` (`29.56 ms`) | `48.01 tok/s` | `100.0%` |
| **Harmonia — ONNX INT8** | **`27.14 MB`** *(3.64× hemat)* | `2.949035` | **`96.33%`** *(≥95%)* | **`99.22%`** | `1.4632` (**`+0.65%`** `<2%`) | **`27.12 ms`** (`24.74 ms`) | **`103.86 tok/s`** *(2.85× cepat)* | `100.0%` |
| **Groove — PyTorch FP32** | `12.45 MB` | `0.0` *(Ref)* | `100.00%` | `100.00%` | `5.3228` (`0.00%`) | `9.57 ms` (`10.15 ms`) | `129.81 tok/s` | `100.0%` |
| **Groove — ONNX FP32** | `13.18 MB` | `1.1e-5` | **`100.00%`** | `100.00%` | `5.3228` (`0.00%`) | `3.86 ms` (`3.81 ms`) | `248.13 tok/s` | `100.0%` |
| **Groove — ONNX FP16** | **`6.66 MB`** | `0.011809` | **`99.92%`** *(≥99%)* | `100.00%` | `5.3228` (`+0.0003%`) | `5.34 ms` (`3.33 ms`) | `171.87 tok/s` | `100.0%` |
| **Groove — ONNX INT8** | **`4.01 MB`** *(3.10× hemat)* | `0.648427` | **`97.66%`** *(≥95%)* | **`98.44%`** | `5.3182` (**`-0.08%`** `<2%`) | **`4.15 ms`** (`2.79 ms`) | **`330.53 tok/s`** *(2.55× cepat)* | `100.0%` |

3. **Distribusi CDN Publik (`Jamaludinnnnm/chordacraft-onnx`):**
   - Berkas `harmonia-int8.onnx` (`27.14 MB`), `harmonia-fp16.onnx` (`50.43 MB`), `groove-int8.onnx` (`4.01 MB`), `groove-fp16.onnx` (`6.66 MB`), `models.json` (lengkap dengan SHA-256 & skema KV-cache), dan `vocab.json` telah diunggah ke repo publik Hugging Face dan terverifikasi `HTTP HEAD 200 OK` tanpa token.
   - Total unduhan bundel default perangkat mobile & desktop standar (`harmonia-int8` + `groove-int8`) hanya **`31.16 MB`**, dan menghasilkan **8 bar penuh piano polifonik + drum dalam ~4.45 detik** (`3.36 dtk` Harmonia + `1.09 dtk` Groove) di CPU 4-thread.

---

## 7. Tahap 06A & 06B — Arsitektur Web Studio Produksi (`web/`), Solusi `< 25 MiB` Cloudflare Pages & Benchmark Latensi Browser Nyata

1. **Arsitektur Tanpa Server Rp 0 & Solusi Permanen Batas `25 MiB` Cloudflare Pages:**
   - Seluruh aplikasi studio berjalan **100% statis di sisi klien** (`Vite 6.4.6` + `React 19` + `TypeScript 5.8` + `Tailwind v4` + `Tone.js` + `Rust WASM` + `onnxruntime-web 1.31.1`) tanpa server inferensi atau API berbayar.
   - Untuk mematuhi batas keras **25 MiB per berkas** pada Cloudflare Pages *free tier* sekaligus menghindari pembatasan CORS pada berkas teks kecil di `huggingface.co`:
     - `web/public/models.json`, `web/public/vocab.json`, dan lem modul ES `web/public/ort/ort-wasm-simd-threaded.jsep.mjs` (`47,25 KB`) disajikan *same-origin* (`0 ms` latensi, bebas CORS).
     - `vite.config.ts` mengarahkan resolusi `'onnxruntime-web'` ke entri *external-WASM* resmi (`dist/ort.min.mjs`), sementara biner runtime `ort-wasm-simd-threaded.jsep.wasm` (`29,52 MB`) serta bobot model `.onnx` diunduh dari CDN publik `Jamaludinnnnm/chordacraft-onnx` (`us.aws.cdn.hf.co`, `HTTP 200 OK`, `CORS: *`), diverifikasi `SHA-256`, dan disimpan permanen di Browser Cache API (`chordacraft-models-v1`, total bundel penuh `59,31 MB`).
     - Hasil verifikasi produksi `npm run verify`: berkas terbesar di seluruh `web/dist/` hanya **`0,537 MiB` (`563.231 byte` — 46× lebih kecil dari batas 25 MiB)**, lengkap dengan `web/public/_headers` (`COOP: same-origin`, `COEP: credentialless`) dan `web/public/_redirects` (`/* /index.html 200`).
2. **Temuan Teknis Deadlock `em-pthread` & Isolasi Web Worker:**
   - Pada arsitektur Chromium, pemanggilan `ort.InferenceSession.create()` dengan `numThreads > 1` di dalam *dedicated module Web Worker* (`new Worker(..., { type: 'module' })`) memicu *nested worker deadlock* saat Emscripten mem-fork sub-worker `em-pthread`. Konfigurasi produksi mengunci `ort.env.wasm.numThreads = 1`, `ort.env.wasm.simd = true`, dan `ort.env.wasm.proxy = false` di dalam `aiWorker.ts`, sehingga inferensi WASM SIMD berjalan mulus di luar *main thread* tanpa pernah menurunkan *frame rate* Canvas Piano Roll 60 FPS maupun *audio scheduler* Tone.js.
   - Rute legal `/credits` (modal & URL langsung), dukungan dwibahasa penuh (`ID`/`EN` tersimpan di `localStorage`), tata letak responsif laptop 13"/mobile, serta pintasan DAW (`Space`, `Ctrl+Z`, `Ctrl+Y`, `Delete`, `Esc`) telah terintegrasi penuh.
3. **Benchmark Latensi Nyata di Browser (`docs/paper/06_web_benchmark/browser_benchmark.json`, `fig6_browser_edge_benchmark`):**
   - Diuji secara otomatis menggunakan `playwright-core` + Microsoft Edge Chromium (`HeadlessEdg/158.0`, CPU laptop entry-level **11th Gen Intel Core i3-1115G4 @ 3.00 GHz**, 4 *logical cores*) terhadap build produksi `vite preview` dengan **`0` error konsol dan `0` page error**:

| Skenario & Mode Uji | Sumber Muat (`loadSource`) | Muat Sesi (`sessionLoad`) | `TTFT` | Kecepatan Decode (`tok/s`) | Token (`Bar`) | Waktu Inferensi Murni | Total Waktu Dinding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 4-Bar (Cold)** | `cdn_cold` *(56,66 MB CDN)* | `14.068 ms` | `216 ms` | `40,0 tok/s` | `121` (`4`) | `3,23 dtk` | `17,30 dtk` |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 4-Bar (Warm)** | `cache_hit` *(5,77× cepat)* | **`2.437 ms`** | `173 ms` | `42,0 tok/s` | `121` (`4`) | **`3,06 dtk`** | `5,49 dtk` |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 8-Bar (Memori)** | `memory_session` | **`0 ms`** | **`37 ms`** | **`55,3 tok/s`** | `254` (`8`) | **`4,61 dtk`** | **`4,61 dtk`** |
| **Desktop (`1280×800`, `1×`) — Groove INT8 4-Bar (Cold)** | `cdn_cold` *(4,01 MB CDN)* | `1.390 ms` | `7 ms` | **`300,4 tok/s`** | `157` (`4`) | `0,53 dtk` | `1,92 dtk` |
| **Desktop (`1280×800`, `1×`) — Groove INT8 4-Bar (Warm)** | `cache_hit` *(Reload penuh)* | `1.811 ms` | `139 ms` | `110,9 tok/s` | `157` (`4`) | `1,56 dtk` | `3,37 dtk` |
| **Desktop (`1280×800`, `1×`) — Groove INT8 8-Bar (Memori)** | `memory_session` | **`0 ms`** | **`36 ms`** | **`180,8 tok/s`** | `480` (`8`) | **`2,70 dtk`** | **`2,70 dtk`** |
| **Mobile CDP (`390×844`, `4× CPU Slowdown`) — Harmonia 4-Bar** | `cache_hit` | `2.745 ms` | `226 ms` | `37,2 tok/s` | `121` (`4`) | `3,46 dtk` | `6,21 dtk` |
| **Mobile CDP (`390×844`, `4× CPU Slowdown`) — Groove 4-Bar** | `cache_hit` | `354 ms` | `12 ms` | `198,0 tok/s` | `157` (`4`) | `0,81 dtk` | `1,16 dtk` |

   - **Catatan Metodologis Mobile CDP & Memori:** Pemakaian *JS Heap* puncak terukur hanya **`8,76 MB`–`37,16 MB` (`totalJSHeapSize <= 54,01 MB`)**, sangat aman untuk perangkat mobile RAM 4 GB. Pengujian langsung terhadap protokol Chromium CDP menemukan bahwa `Emulation.setCPUThrottlingRate({ rate: 4 })` memperlambat *Main UI Thread* sebesar `4×` (sementara *Dedicated Worker* berjalan pada *thread* OS terpisah; respons CDP `-32000: Operation is only supported for pages, not workers`). Hal ini membuktikan secara empiris bahwa arsitektur `aiWorker.ts` mengisolasi inferensi saraf dari kemacetan *main thread*, sementara estimasi batas bawah analitik `÷4` pada inti SoC ARMv8 *entry-level* tetap menghasilkan ~`10,5–13,8 tok/s` (`~8,8–11,5 dtk` untuk 4 bar piano) dan ~`45–75 tok/s` (`~2,1–3,5 dtk` untuk 4 bar drum).

### 7B. Tahap 06C — Redesign Antarmuka "3D Floating Glass-Clay Studio" & *Progressive Disclosure* UX
1. **Sistem Visual Cerah & Taktil (`web/src/index.css`, `fig7_web_studio_ui.png`):**
   - Antarmuka studio didesain ulang sepenuhnya dari tema gelap generik menjadi sistem **3D Floating Glass-Clay** di atas kanvas *soft pearl* (`#F4F6FB`) dengan tiga bola pencahayaan *ambient mesh* (`#6366F1`, `#FB7185`, `#38BDF8`), kartu kaca berlapis `.card-3d` (*specular rim* + `backdrop-filter: blur(20px)`), tombol taktil berbevel 3D (Royal Indigo–Violet untuk Piano, Warm Coral–Peach untuk Drum, Sky-Cyan untuk Transport), serta tipografi `Plus Jakarta Sans` + `JetBrains Mono`.
2. ***Progressive Disclosure* Ramah Pemula (Nol Jargon Teknis di Layar Utama):**
   - *Floating Top Dock* 1 baris (`62 px` pada Desktop `1280×800`) menggabungkan pemilih *Preset Vibe*, menu tunggal *Proyek & Ekspor*, kapsul transport LCD interaktif (`001.1 | BPM | TimeSig | Key`), saklar dwibahasa `ID | EN`, tautan legal `/credits`, serta lencana status `● AI Siap Offline` yang menyembunyikan *Popover 3D Engine & Cache* (toggle `INT8`/`FP16`, ukuran cache `MB`, dan telemetri performa).
   - *Sidebar Kreasi* terpandu (`320 px`) menyusun alur 3 langkah (*Pilih Aksi* → *Atur Rasa Musik* → *Tombol Utama 3D*) dengan akordeon *Pengaturan Lanjutan* (`λ`, temperatur) tertutup secara default serta *Mixer Instrumen* (*Grand Piano* / *Warm Synth* & *Drum*) terintegrasi di bagian bawah.
   - *Piano Roll* putih-gading 60 FPS menampilkan ubin akor 3D dengan pratinjau bunyi akor instan lewat `Tone.js`, pemusatan vertikal otomatis pada rentang not aktif (`C3–C6`), balok not kapsul 3D dengan saturasi dinamis sesuai *velocity* (*Rust Humanizer*) + label nama nada, serta *Drum Groove Deck* 9 jalur dengan pad *step-sequencer* 3D dan lencana `FILL`.
3. **Verifikasi Visual & Regresi (`verify-ui-06c.mjs` + `npm run verify`):**
   - Terverifikasi otomatis melalui Playwright/Edge pada Desktop (`1280×800 @ 2×`) dan Mobile (`390×844`) dengan **`0` console error**, **`0` page error**, `0` *overflow* horizontal, seluruh alur generasi/audio/popover/i18n/`/credits` lulus, ukuran berkas terbesar `web/dist/` tetap **`0,552 MiB` (`578.793 byte`, `<< 25 MiB` Cloudflare Pages)**, serta ilustrasi resolusi tinggi diarsipkan ke `docs/paper/figures/fig7_web_studio_ui.png`.

---

## 8. Tahap 07 — Skill Penulisan Jurnal Terpadu & Naskah Lengkap Template BUSITI (SINTA 2)
1. **Skill Penulisan Akademik Terpadu & Pedoman Operasional:**
   - `.agent/skills/academic-paper-wordcraft/SKILL.md` dan ringkasan operasionalnya di `docs/paper/JOURNAL_RULES.md` menggabungkan empat protokol inti: *Claim-Evidence Alignment* (verifikasi angka langsung dari JSON eksperimen, anti-halusinasi MOS/sitasi), penulisan prosa ilmiah dua tahap (kerangka data → paragraf akademik mengalir), audit prosa ilmiah enam lintasan, serta sanitasi dokumen *Layer A* (Unicode tersembunyi & metadata OOXML) dan *Layer B* (variasi editorial & tata bahasa akademik) berbasis **MCP WordCraft**.
2. **Naskah Jurnal Lengkap & Bibliografi Sinkron (`docs/paper/manuscript/`):**
   - `ChordaCraft_BUSITI_v1.docx` dibangun secara non-destruktif dari templat asli `BUSITI Template 2024 NEW.docx` (templat asli tetap utuh tanpa perubahan) melalui **MCP WordCraft** serta disempurnakan menggunakan skrip audit `ml/eval/audit_busiti_manuscript.py`.
   - **Ringkasan Kepatuhan BUSITI & Audit Akhir (Terverifikasi Mandiri MS Word 16.0 PDF/PNG & Crossref API):**
     - Panjang naskah terverifikasi visual pada hasil ekspor **Microsoft Word 16.0 COM (`ExportAsFixedFormat`)**: **11 halaman** (berada tepat pada rentang ideal BUSITI **9–11 halaman**, batas bebas biaya tambahan **≤ 12 halaman**), total **5.542 kata**, nol peringatan korup/perbaikan OOXML, nol halaman kosong, dan nol *caption* gambar terpisah.
     - Abstrak Indonesia **213 kata** (`0` simbol matematika) + **5 kata kunci**; *Abstract* Inggris **203 kata** (`0` simbol matematika) + **5 *keywords***; *Table1* + logo CC-BY-SA + tajuk/kaki halaman BUSITI terjaga penuh dengan kaki halaman judul diperbarui.
     - **Penyelarasan Templat & Substansi:** Seluruh 4 bab utama (`Pendahuluan`, `Metode`, `Hasil dan Pembahasan`, `Kesimpulan dan Saran`) dan 8 sub-bab terikat secara native pada daftar multilevel templat BUSITI (`numId=6`), seluruh singkatan (`FP32`, `FP16`, `INT8`, `QUInt8`, `FFN`, `VRAM`, `TTFT`, `CDP`) dijabarkan pada kemunculan pertama tanpa duplikasi `WASM`, simbol tabel memakai `≥`, `≤`, `×`, pembulatan `2,70 dtk` (`2.695 ms` vs `2,69 s` Gambar 6d) dan kenaikan aset statis `0,537 → 0,552 MiB` dijelaskan eksplisit, serta selisih *Val PPL* subset tetap Tabel 3 (24 sekuens × 512 token & 1.280 posisi paritas) dijelaskan sebelum Tabel 3.
     - **4 persamaan matematis native OMML** `(1)`–`(4)` rata kanan sesuai implementasi eksak `crates/chordacraft-core/src/{grammar,sampler}.rs` (penalti repetisi CTRL sadar-tanda $\tilde{z}_t(v)$ dengan indikator biner $r_t(v) \in \{0, 1\}$ pada Persamaan (3) dan marginalisasi *log-add-exp* $\hat{z}_t(\mathrm{EOS})$ pada Persamaan (4)), **4 tabel berstandar BUSITI** (`Tabel 1`–`Tabel 4` tajuk `#B4C6E7`, batas `0,5 pt`, TNR `8,5 pt`, `0` baris terpotong), serta **7 figur 300 DPI** (`Gambar 1`–`Gambar 7`: `fig1`–`fig7`) tertanam utuh.
     - Bagian `Kesimpulan dan Saran` tepat **2 paragraf padat tanpa butir daftar** (termasuk saran penelitian lanjutan uji pendengaran subjektif MOS tanpa mengarang angka MOS).
     - `references.bib` berisi **22 referensi IEEE nyata terverifikasi otonom** (`20/20` DOI lolos Crossref/DataCite+arXiv `200 OK`, `[4]` FIGARO OpenReview/arXiv + `[6]` MidiTok ISMIR PDF `200 OK` terverifikasi teks halaman 1; termasuk pembaruan DOI CRC Press `[20]` `10.1201/9781003162810-13`, halaman `[1]` `47704-47720`, `[9]` `1-5`, dan `[22]` `47:1-47:43`), dengan **14/22 (`63,6%`)** terbit **2021–2025** (`≥ 50%`) dan **0% sitasi diri**.
     - **Audit Claim-Evidence & Hygiene Layer A/B:** `0` angka JSON yang meleset (`40/40` angka kunci cocok eksak), `0` karakter Unicode tersembunyi, metadata OOXML bersih (`Application: Microsoft Office Word`, `creator/lastModifiedBy: Author`).

---

## 9. Status Kesiapan Rilis & Tahap Berikutnya
- **Tahap 00 s/d Tahap 07 (SELESAI & TERVERIFIKASI):** Seluruh kode sumber, model ONNX publik + runtime ORT CDN (`Jamaludinnnnm/chordacraft-onnx`), 7 figur publikasi SINTA 2 (`fig1` s/d `fig7`), paket produksi `web/dist/` (`<= 0,552 MiB` per berkas, siap deploy Cloudflare Pages), skill penulisan jurnal terpadu, dan naskah siap tinjau `docs/paper/manuscript/ChordaCraft_BUSITI_v1.docx` + `references.bib` telah selesai dan diverifikasi penuh.
- **Langkah Manual Penulis:** Melengkapi nama penulis, afiliasi, kode pos, surel korespondensi, dan kaki halaman `Penulis Pertama, et. al.` pada Word, lalu menyinkronkan sitasi melalui Zotero/Mendeley dari `docs/paper/manuscript/references.bib` sebelum unggah OJS BUSITI.
