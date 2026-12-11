# ChordaCraft v1 — Experiment Log & SINTA 2 Research Archive

Dokumen ini mencatat kronologi lengkap eksperimen pelatihan, evaluasi objektif (*locked Quality Gate*), serta analisis kritis model simbolik **Harmonia (~25.9M parameter)** dan **Groove (~3.3M parameter)** dengan arsitektur *100% Free / Rp 0 Static Web + HF Hub*.

---

## 1. Ringkasan Eksekusi & Komputasi (Tahap 01–05)

| Tahap | Deskripsi | Platform / Akselerator | Durasi | Status | Commit / Artefak |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01 & 01.5** | Monorepo v1, locked `vocab.json` (`383`/`196`), Rust Core (`wasm` + PyO3) | Lokal Windows + Kaggle Probe | — | `GO` | `4f7cd54` |
| **02** | Kurasi PDMX (`254,077 → 56,745`) & GMD (`1,150`), split anti-leakage (`overlap=0`), 200 golden vectors, 50 audit WAV | Kaggle CPU (`4 cores, 31 GB RAM`) | `8.89 mnt` | `GO` | `0798477`, `01_dataset/stage02_summary.json` |
| **03** | Mesin training DDP, `audit_gate.py` (LOCKED), sanity check T4 *(catatan log sesi: overfit `0.0461`, VRAM `8.77 GB`, `10,560 tok/s`, resume diff `3.81e-6`, `~12 mnt`; tidak memiliki artefak JSON mentah terarsip di repo)* | Google Colab `1× Tesla T4` | `~12 mnt` | `GO` | `c4d60c0` |
| **04A** | Baseline Markov 4-gram (Harmonia & Groove) + Training **Groove v1** + 10 audit `.mid` (`wav_rendered: 0`, FluidSynth tidak tersedia) | Kaggle `Tesla T4` (`SDPA=efficient_attention`, `AdamW_fused`) | `5.93 mnt` | `GO` (`gate_passed: true`) | `bfa5591`, `03_eval_reports/groove_v1_audit_report.json` |
| **04B–D** | Pipeline berantai **Harmonia S1 → S2 FIM → S3 Polish** + Evaluasi Terkunci (`48` batch) + 10 audit `.mid`/`.wav` | Kaggle `2× Tesla T4 DDP` (`torchrun`, packing `train`, `SDPA=efficient_attention`) | `277.97 mnt` (`4.63 jam`) | **Training `done`**, Eval `4/6 gate` *(urutan prompt non-kanonik & asimetri prompt KL)* | `ae62786`, `03_eval_reports/harmonia_final_audit_report.json` |
| **04.5** | Fair Re-Eval (`192`-seq subset PPL, `test_refs` identik) & Studi Ablasi Decoding (**Mode A** vs **Mode B**: Rust `PyGrammarSampler` + Chord Guidance + Humanizer) | Lokal CPU (`KV-cache`, `24 batches`, FluidSynth) | `~10 mnt` | **`GO` (`6/6 gate` Mode A & Mode B)** | `48f3c75`, `03_eval_reports/harmonia_ablation_decoding.json`, `figures/fig4_quality_gates_comparison.*` |
| **05** | Ekspor ONNX KV-Cache (`opset 17`, 1 file), Kuantisasi Hybrid `QUInt8` & FP16, Benchmark Paritas (`1,280` pos)/Latensi & Rilis CDN Publik `Jamaludinnnnm/chordacraft-onnx` (`HTTP HEAD 200 OK`) | Lokal CPU (`onnxruntime 1.31.1`, `4 threads`, WASM-sim) | `~9 mnt` | **`GO` (`all_targets_passed: true`*)** *(Harmonia INT8 prefill `94.40%` <95%, overall `96.33%`)* | `7ca9722`, `04_ablation_and_onnx/onnx_parity_benchmark.json`, `figures/fig5_onnx_quantization_benchmark.*` |
| **06A** | Fondasi Web Studio (`web/`): Rust WASM (`356.40 KiB` / `364.96 kB`), ORT Web Worker KV-Cache + Cache API (`models.json` & `vocab.json` same-origin), Tone.js + `.wav`/`.mid`, Canvas 2D Piano Roll + Drum Grid + 4 Mode AI | Lokal Windows (`Vite 6`, `React 19`, `TS 5.9.3` lock / `^5.8.3`, `wasm-pack`) | — | **`GO` (`tsc`, `vite build`, & `verify-stage06a` PASS)** | `web/`, `web/src/wasm/chordacraft_core_bg.wasm` |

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
| **Total Harmonia** | — | — | `5,973` step (`4.63 jam`) | **`771,111,086`** | **`45,153.5 tok/s`** *(rerata tak berbobot 3 tahap; agregat berbobot waktu ≈ `46,235 tok/s`)* | **`8.968 GB`** | Eval 04D (`48` batch): `1.4093` PPL *(catatan: S3 `harmonia_stage_reports.json` memasangkan `best_val_loss 0.35394` dengan `val_ppl` langkah terakhir `1.428`)* |

**Catatan Groove v1 (`04A`):** Dilatih pada `818,792` token GMD train (+ velocity jitter `±8%`) selama `800` step (`early_stopped_clean`, `23,169,804` token dilihat, `65,699.4 tok/s` rata-rata / `73,695.2 tok/s` pada step 50, Peak VRAM `2.274 GB`). `best_ckpt` tercapai di step `550` (`val_loss = 1.60107`, `val_ppl = 4.9583`). Evaluasi gerbang dijalankan **unconstrained (`T=0.90, top_p=0.92`, tanpa Rust grammar)**: `syntax_validity_pct = 100.0%` (`n=20`) mengukur kelulusan `decode_groove` tanpa crash/Vel yatim, `drum_fill_accuracy_pct = 100.0%` (`n=20`) memverifikasi ≥ 1 hit pada bar yang prefiksnya secara eksplisit diakhiri token paksa `Bar_FILL`, dan `10/10` audit `.mid` valid namun `wav_rendered = 0` (`fluidsynth_available: false`).

---

## 3. Hasil Quality Gate Terkunci (`ml/eval/audit_gate.py`)

### A. Baseline Markov 4-gram (`03_eval_reports/markov_4gram_baselines.json`)
- **Harmonia Markov 4-gram:** `val_nll = 1.99473`, **`val_ppl = 7.3502`** | `test_nll = 1.97920`, **`test_ppl = 7.2369`** (`8M` train tokens, evaluasi `500,000` token val/test, `77,950` konteks unik).
- **Groove Markov 4-gram:** `val_nll = 2.67995`, **`val_ppl = 14.5844`** | `test_nll = 2.60225`, **`test_ppl = 13.4941`** (full train split, `37,161` konteks unik).

### B. Ringkasan Capaian Quality Gate (Groove v1 & Harmonia S3)

| Model | Metrik Quality Gate | Hasil Model | Ambang Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Groove v1** | Validation PPL vs Markov 4-gram | **`4.9583`** vs `14.5844` | `< 14.5844` | **LULUS** |
| **Groove v1** | Syntax Validity (`T=0.90` unconstrained, `n=20`) | **`100.0%`** | `>= 98.0%` | **LULUS** |
| **Groove v1** | Drum `Bar_FILL` Accuracy *(prefiks paksa `Bar_FILL`)* | **`100.0%`** | `>= 90.0%` | **LULUS** |
| **Harmonia S3 (04D)** | Validation PPL (`48` batch) vs Markov 4-gram | **`1.4093`** vs `7.3502` (**5.22×** lebih baik) | `< 7.3502` | **LULUS** |
| **Harmonia S3 (04D)** | Syntax Validity (tanpa grammar mask) | **`100.0%`** | `>= 98.0%` | **LULUS** |
| **Harmonia S3 (04D)** | Forced Chord Adherence | **`78.75%`** | `>= 85.0%` | **BELUM LULUS** (`-6.25 pp`) |
| **Harmonia S3 (04D)** | KL Pitch-Class vs Markov 4-gram | **`0.06170`** vs `0.01459` | `<= 0.03459` *(+0.02 margin)* | **BELUM LULUS** *(bias prompt val vs test)* |
| **Harmonia S3 (04D)** | Density Control Spearman $\rho$ | **`0.9216`** | `>= 0.70` | **LULUS** |
| **Harmonia S3 (04D)** | 4-Bar N-gram Memorization | **`0.0%`** | `< 1.0%` | **LULUS** |
| **Harmonia S3 (04D)** *(ekstra)* | FIM Junction Continuity (`jump_ratio`) | `7.281` vs `4.973` st (`ratio = 1.464`) | Diagnostik | Perlu evaluasi lanjut |

---

## 4. Analisis Kritis Anomali Metrik & Audit Sampel Audio

1. **Generalisasi & Tidak Ada Overfitting pada Harmonia S1 → S2 → S3:**
   - Pada akhir **S1**, `val_loss = 0.35569` bahkan sedikit lebih rendah daripada rata-rata 20 step terakhir `train_loss = 0.36632` (gap `-0.01063`, wajar karena dropout `0.10` + transposisi ±5 semitone aktif saat training dan mati saat validasi).
   - Pada **S2 (FIM 30%)**, `val_loss` turun lagi menjadi **`0.35274`** (`val_ppl = 1.4230`, gap `-0.02041`) meski mempelajari tugas *infill* dua arah sekaligus.
   - Pada **S3 (Polish)**, `best_val_loss = 0.35394` dicapai di step 50 dan *early stopping* menghentikan run di step 250 dengan pantulan (*rebound*) sangat kecil (`+0.00234`), sedangkan evaluasi akhir 48-batch pada `harmonia_s3_polish/best` mencapai **`val_ppl = 1.4093`** (`val_loss ≈ 0.3431`).
2. **Akar Masalah `chord_adherence_pct = 78.75%` (< 85%) pada Tahap 04D:**
   - Audit riwayat kode `git show ae62786:ml/eval/run_harmonia_eval.py` (baris 260) menemukan bug urutan token prompt: prefiks paksa ditulis sebagai `[Bar, Pos_0, Chord_*]`, padahal seluruh korpus latih memakai urutan kanonik REMI+ `[Bar, Chord_*, Pos_0]`. Ketika urutan prompt diperbaiki ke `[Bar, Chord_*, Pos_0]` pada Tahap 04.5, Mode A *unconstrained* langsung naik menjadi `88.75%` (LULUS), dan Mode B (`Rust Grammar` + panduan akor lunak `λ=1.8`) naik lebih jauh ke `91.25%` (`measure_chord_adherence` mengevaluasi jendela paruh-birama pertama pada birama 4/4).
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
   Pada evaluasi awal Tahap 04D, Markov 4-gram memakai prefiks dari `test_refs` sedangkan Harmonia memakai prefiks dari `harmonia_val.bin`, menghasilkan `kl_pitch_class_model = 0.06170` vs `markov = 0.01459`. Setelah menyamakan prefiks awal dari `harmonia_test.bin` untuk **Mode A**, **Mode B**, dan **Markov 4-gram** pada bobot beku `harmonia_s3_out/best_ckpt` (`val_ppl = 1.3873` dan `test_ppl = 1.3895` diukur pada **subset `24 batch × 8 = 192` sekuens** dari total `1,394` val / `1,382` test, vs Markov `val_ppl = 7.3502` dan `test_ppl = 7.2369` pada `500,000` token), kedua mode lulus ambang terkunci `KL <= 0.01460 + 0.02 = 0.03460` (`Mode A: 0.02227`, `Mode B: 0.03042`). **Catatan penting:** Nilai KL Markov (`0.01460`) tetap lebih rendah (lebih dekat ke referensi) daripada Mode A maupun Mode B — keduanya lulus gerbang `kl_beats_markov` karena toleransi `+0.02` pada `audit_gate.py`.

2. **Temuan & Perbaikan `GrammarEngine` (`crates/chordacraft-core/src/grammar.rs`):**
   - **Marginalisasi Akhir-Bar `{Bar, EOS}` (`log_add_exp`):** Ketika `bars_started >= target_bars`, masking lama membuang `Bar` sehingga `EOS` tidak pernah dipilih sebelum `Pos_47`, menyebabkan lonjakan not di bar ke-4 *(catatan diagnostik sesi mencatat `density_spearman_rho` sempat turun ke `0.5349`, namun log run pra-perbaikan tersebut tidak terarsip ke JSON akhir)*. Menyatukan peluang akhir-bar lewat `log_add_exp(Bar, stop_id)`, sinkronisasi `TimeSig_*` di `sync_from_prefix()`, serta menaikkan budget `max_new_tokens` (`520` untuk density sweep, `360` untuk Mode B) menghasilkan korelasi **`0.9001`** (`PASS`).
   - **Canonical Ordering + Guidance:** Urutan paksa `Bar -> Chord_* -> Pos_0` dan `chord_guidance_lambda = 1.8` menaikkan kepatuhan akor `+2.50 pp` (`88.75% -> 91.25%`).

3. **Perbandingan Mode A (Unconstrained) vs Mode B (Rust Grammar + Guidance + Humanizer):**

| Metrik Evaluasi (`audit_gate.py` LOCKED) | Ambang Gate | **Mode A** (`T=0.85, top_p=0.90, rep=1.0`, No Grammar) | **Mode B** (`T=0.75, top_p=0.90, rep=1.12`, Rust Grammar + Guidance) | Delta (`B - A`) |
| :--- | :---: | :---: | :---: | :---: |
| **Perpleksitas Validasi / Uji (`val_ppl` / `test_ppl`, `192`-seq subset)** | `< 7.3502` | `1.3873` / `1.3895` *(PASS)* | `1.3873` / `1.3895` *(PASS)* | `0.00` |
| **Validitas Sintaksis (`syntax_validity_pct`, non-crash decode `n=30`)** | `>= 98.0%` | **`100.00%`** *(PASS)* | **`100.00%`** *(PASS)* | `0.00 pp` |
| **Kepatuhan Akor (`chord_adherence_pct`, `n=20`)** | `>= 85.0%` | `88.75%` *(PASS)* | **`91.25%`** *(PASS)* | **`+2.50 pp`** |
| **KL Pitch-Class (`kl_pitch_class_model` vs Markov `0.01460`)** | `<= 0.03460` *(+0.02 tol)* | **`0.02227`** *(PASS)* | `0.03042` *(PASS)* | `+0.00815` *(lebih jauh dari ref)* |
| **Korelasi Density Spearman (`density_spearman_rho`)** | `>= 0.70` | **`0.9320`** *(PASS)* | `0.9001` *(PASS)* | `-0.0319` |
| **Memorisasi 4-Bar (`memorization_4bar_pct`)** | `< 1.0%` | **`0.00%`** *(PASS)* | **`0.00%`** *(PASS)* | `0.00 pp` |
| **Rasio Repetisi 4-Gram (`mean_pitch_4gram_rep`)** | *Lebih rendah baik* | `0.4211` *(maks `0.7353`)* | **`0.1475`** *(maks `0.7241`, turun 65.0%)* | **`-0.2736`** |
| **Bendera Monoton / Loop (`monotone_or_loop_count`, `n=30`)** | *Lebih rendah baik* | **`1 / 30`** | `2 / 30` *(lebih tinggi)* | **`+1`** |
| **FIM Continuity `jump_ratio`** | *Mendekati 1.0* | **`1.212`** (`6.026 / 4.973 st`) | `1.347` (`6.700 / 4.973 st`) | `+0.135` |
| **Status Quality Gate Terkunci** | **6/6 PASS** | **`gate_passed: true`** | **`gate_passed: true`** | — |

   - *Catatan Asimetri Protokol Mode A vs Mode B:* Pada `run_harmonia_eval.py`, Mode A memakai `seed = 100+i` dan `max_new_tokens = 220` (`bar-by-bar` 44 tok/bar pada forced chords), sedangkan Mode B memakai `seed = 200+i`, `max_new_tokens = 360` (`520` pada density sweep), dan `chord_guidance_lambda = 1.8` hanya pada uji *forced chords* (`0.0` pada evaluasi bebas/density).

4. **Studi Kasus `sample_08` (Tahap 04 Original vs Fair Mode A Rerun vs Fixed Mode B + Rust Humanizer):**
   - *Tahap 04 Original (`harmonia_musical_anomaly_audit.json`):* `2` *pitch class* unik (`Bb2–Bb3`, MIDI `46–58`), `pitch_4gram_repetition_ratio = 0.8462`, `velocity_std = 0.0`, `monotone_or_loop_flag = true`.
   - *Fair Mode A Rerun (seed `2026` identik pada `val_ds[7][:20]`, `harmonia_ablation_decoding.json`):* `4` *pitch class* unik, `pitch_4gram_repetition_ratio = 0.5686`, `monotone_or_loop_count = 0`.
   - *After (`sample_08_fixed_modeB.wav`, seed `2026`, Mode B + Rust Humanizer):* **`6`** *pitch class* unik, `pitch_4gram_repetition_ratio = 0.5111`, `velocity_std = 4.31` (`48` not, `9.91` dtk), `monotone_or_loop_flag = false`. *(Catatan: klaim awal `10/10` sampel Mode B memiliki `velocity_std 3.80–5.56` berasal dari output lokal `raw_data/` yang gitignored — hanya `sample_08_fixed_modeB` yang terarsip statistik per-sampelnya dalam `harmonia_ablation_decoding.json`).*

---

## 6. Tahap 05 — Ekspor ONNX KV-Cache, Kuantisasi INT8/FP16 & Benchmark Paritas (`onnxruntime-web`)

1. **Desain Graf ONNX KV-Cache Satu File (`opset 17`):**
   - `LlamaKVCacheONNXWrapper` (`ml/export/export_onnx.py`) mengekspor graf tensor murni tanpa ketergantungan objek `DynamicCache`, memakai tensor datar `input_ids`, `position_ids`, `past_key_values.{i}.{key,value}` → `logits`, `present_key_values.{i}.{key,value}`, tabel RoPE statis terkomputasi, serta bias kausal `-1e4` (aman dari *overflow* IEEE-754 float16 `±65504`).
   - Seluruh varian terkemas dalam **1 file tunggal** (`save_as_external_data=False`, nol sidecar `.onnx.data`). Kuantisasi INT8 memakai skema **Hybrid `QUInt8`** (`op_types=['MatMul','Gemm']` dengan proyeksi akhir `/lm_head/MatMul` dipertahankan FP32) sehingga bebas dari saturasi *U8S8* pada x86/WASM SIMD sekaligus menjaga presisi logit output.

2. **Tabel Ablasi Kuantisasi, Paritas Token & Latensi (`CPUExecutionProvider`, 4 Thread — Simulasi WASM; `MiB = bytes / 1024²`):**

| Model & Varian | Ukuran Berkas | `max_abs_logit_diff` | Prefill Top-1 (`768` pos) | Decode KV Top-1 (`512` pos) | Overall Top-1 (`1,280` pos) | `Val PPL` (`24×512`) | `TTFT` Mean (`p50`) | Decode `tok/s` | Validitas MIDI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Harmonia — PyTorch FP32** | `98.79 MiB` | `0.0` *(Ref)* | `100.00%` | `100.00%` | `100.00%` | `1.4538` (`0.00%`) | `156.17 ms` (`94.06 ms`) | `36.39 tok/s` | `100.0%` |
| **Harmonia — ONNX FP32** | `100.61 MiB` | `1.3e-5` | `100.00%` | `100.00%` | **`100.00%`** | `1.4538` (`0.00%`) | `27.45 ms` (`26.71 ms`) | `63.11 tok/s` | `100.0%` |
| **Harmonia — ONNX FP16** | **`50.43 MiB`** | `0.017938` | `100.00%` | `100.00%` | **`100.00%`** *(≥99%)* | `1.4538` (`+0.0003%`) | `33.60 ms` (`29.56 ms`) | `48.01 tok/s` | `100.0%` |
| **Harmonia — ONNX INT8** | **`27.14 MiB`** *(3.64× hemat)* | `2.949035` | `94.40%` *(<95%!)* | **`99.22%`** | **`96.33%`** *(≥95%)* | `1.4632` (**`+0.65%`** `<2%`) | **`27.12 ms`** (`24.74 ms`) | **`103.86 tok/s`** *(2.85× cepat)* | `100.0%` |
| **Groove — PyTorch FP32** | `12.45 MiB` | `0.0` *(Ref)* | `100.00%` | `100.00%` | `100.00%` | `5.3228` (`0.00%`) | `9.57 ms` (`10.15 ms`) | `129.81 tok/s` | `100.0%` |
| **Groove — ONNX FP32** | `13.18 MiB` | `1.1e-5` | `100.00%` | `100.00%` | **`100.00%`** | `5.3228` (`0.00%`) | `3.86 ms` (`3.81 ms`) | `248.13 tok/s` | `100.0%` |
| **Groove — ONNX FP16** | **`6.66 MiB`** | `0.011809` | `99.87%` | `100.00%` | **`99.92%`** *(≥99%)* | `5.3228` (`+0.0003%`) | `5.34 ms` (`3.33 ms`) | `171.87 tok/s` | `100.0%` |
| **Groove — ONNX INT8** | **`4.01 MiB`** *(3.10× hemat)* | `0.648427` | `97.14%` | **`98.44%`** | **`97.66%`** *(≥95%)* | `5.3182` (**`-0.08%`** `<2%`) | **`4.15 ms`** (`2.79 ms`) | **`330.53 tok/s`** *(2.55× cepat, 360-tok cap)* | `100.0%` |

3. **Distribusi CDN Publik (`Jamaludinnnnm/chordacraft-onnx`) & Catatan Protokol:**
   - Berkas `harmonia-int8.onnx` (`27.14 MiB`), `harmonia-fp16.onnx` (`50.43 MiB`), `groove-int8.onnx` (`4.01 MiB`), `groove-fp16.onnx` (`6.66 MiB`), `models.json` (lengkap dengan SHA-256 & skema KV-cache), dan `vocab.json` telah diunggah ke repo publik Hugging Face dan terverifikasi `HTTP HEAD 200 OK` tanpa token.
   - Total unduhan bundel bobot default (`harmonia-int8 + groove-int8`) adalah **`31.16 MiB`** (`32,670,834 B`).
   - **Catatan Kejujuran Evaluasi ONNX & Benchmark Groove Rust Uncapped (`04_ablation_and_onnx/groove_rust_8bar_benchmark.json`):** (a) Harmonia INT8 mencatat `prefill_top1_agreement_pct = 94.40%` (sedikit di bawah 95% pada langkah *prefill* saja), lalu naik ke `99.22%` saat dekoding KV-cache sehingga total `1,280` posisi lulus pada `96.33%`. (b) Pada `verify_onnx_parity.py` awal, throughput Groove (`330.53 tok/s`) memakai sampler Python terbatasi `360` token. Pengukuran ulang bebas batas dengan **`Rust PyGrooveSampler`** (`max_new_tokens = 1024`, `target_bars = 8`, `fill_bar = 7`, `T = 0.80`, `top_p = 0.92`, `5` seed) mencapai **`100.0%` selesai 8 bar & `Bar_FILL`** serta **`100.0%` MIDI valid**: PyTorch FP32 `574.8` tok (`10.36 ms` TTFT, `109.38 tok/s`, `5.290 s`), ONNX FP32 `574.8` tok (`3.46 ms`, `262.51 tok/s`, `2.234 s`), ONNX FP16 `541.4` tok (`3.21 ms`, `199.69 tok/s`, `2.718 s`), dan **ONNX INT8 `527.6` tok (`430–669` tok, `2.39 ms` TTFT, `338.45 tok/s` / `3.09×` lebih cepat, total `1.600 s`)**.
   - **Evaluasi Full-Split PPL Terverifikasi (`03_eval_reports/full_split_ppl_report.json`):** Evaluasi tanpa pemotongan batch (*token-weighted*, `dynamic_padding_equivalence_diff = 0.0`) pada seluruh sekuens validasi & uji menghasilkan **Harmonia Val PPL `1.4023`** (`1,394` seqs, `1,232,697` target tok, `5.24×` vs Markov `7.3502`), **Harmonia Test PPL `1.3921`** (`1,382` seqs, `1,201,261` target tok, `5.20×` vs Markov `7.2369`), **Groove Val PPL `4.9814`** (`238` seqs, `102,942` target tok, `2.93×` vs Markov `14.5844`), dan **Groove Test PPL `5.0652`** (`202` seqs, `100,635` target tok, `2.66×` vs Markov `13.4941`).

---

## 7. Tahap 06A & 06B — Arsitektur Web Studio Produksi (`web/`), Solusi `< 25 MiB` Cloudflare Pages & Benchmark Latensi Browser Nyata

1. **Arsitektur Tanpa Server Rp 0 & Solusi Permanen Batas `25 MiB` Cloudflare Pages:**
   - Seluruh aplikasi studio berjalan **100% statis di sisi klien** (`Vite 6.4.6` + `React 19.3.1` + `TypeScript 5.9.3` + `Tailwind v4` + `Tone.js` + `Rust WASM` + `onnxruntime-web 1.31.1`) tanpa server inferensi atau API berbayar.
   - Untuk mematuhi batas keras **25 MiB per berkas** (`26.214.400 byte`) pada Cloudflare Pages *free tier* sekaligus menghindari pembatasan CORS pada berkas teks kecil di `huggingface.co`:
     - `web/public/models.json`, `web/public/vocab.json`, dan lem modul ES `web/public/ort/ort-wasm-simd-threaded.jsep.mjs` (`46,14 KiB` / `47,25 kB` desimal; plus `ort-wasm-simd-threaded.mjs` `24,16 KiB`) disajikan *same-origin* (`0 ms` latensi, bebas CORS).
     - `vite.config.ts` mengarahkan resolusi `'onnxruntime-web'` ke entri *external-WASM* resmi (`dist/ort.min.mjs`), sementara biner runtime `ort-wasm-simd-threaded.jsep.wasm` (`28,15 MiB` / `29,52 MB` desimal = `29.520.971 byte`) serta bobot model `.onnx` diunduh dari CDN publik `Jamaludinnnnm/chordacraft-onnx` (`us.aws.cdn.hf.co`, `HTTP 200 OK`, `CORS: *`), diverifikasi `SHA-256`, dan disimpan permanen di Browser Cache API (`chordacraft-models-v1`, total bundel INT8 + ORT `59,31 MiB` = `62.191.805 byte`).
     - Hasil verifikasi produksi `npm run verify`: pada build Stage 06B berkas terbesar di `web/dist/` adalah `0,537 MiB` (`563.231 byte`), meningkat ke `0,552 MiB` pada Stage 06C, lalu turun menjadi **`0,377 MiB` (`395.445 byte`)** pasca-optimasi tema *Vintage Vinyl*, lengkap dengan `web/public/_headers` (`COOP: same-origin`, `COEP: credentialless`) dan `web/public/_redirects` (`/* /index.html 200`).
2. **Temuan Teknis Deadlock `em-pthread` & Isolasi Web Worker:**
   - Pada arsitektur Chromium, pemanggilan `ort.InferenceSession.create()` dengan `numThreads > 1` di dalam *dedicated module Web Worker* (`new Worker(..., { type: 'module' })`) memicu *nested worker deadlock* saat Emscripten mem-fork sub-worker `em-pthread`. Konfigurasi produksi mengunci `ort.env.wasm.numThreads = 1`, `ort.env.wasm.simd = true`, dan `ort.env.wasm.proxy = false` di dalam `aiWorker.ts`, sehingga inferensi WASM SIMD berjalan mulus di luar *main thread* tanpa pernah menurunkan *frame rate* Canvas Piano Roll 60 FPS maupun *audio scheduler* Tone.js.
   - Rute legal `/credits` (modal & URL langsung), dukungan dwibahasa penuh (`ID`/`EN` tersimpan di `localStorage`), tata letak responsif laptop 13"/mobile, serta pintasan DAW (`Space`, `Ctrl+Z`, `Ctrl+Y`, `Delete`, `Esc`) telah terintegrasi penuh.
3. **Benchmark Latensi Nyata di Browser (`docs/paper/06_web_benchmark/browser_benchmark.json` — Build *Vintage Vinyl* Terpadu; Stage `06B` disimpan di `browser_benchmark_stage06b.json`):**
   - Diuji secara otomatis menggunakan `playwright-core` + Microsoft Edge Chromium (`HeadlessEdg/158.0`, CPU laptop entry-level **11th Gen Intel Core i3-1115G4 @ 3.00 GHz**, 4 *logical cores*) terhadap build produksi `vite preview` (*Vintage Vinyl*, aset statis maks **`0,377 MiB`** = `395.445 B`, WASM **`0,350 MiB`** = `367.066 B`) dengan **`0` error konsol dan `0` page error**:

| Skenario & Mode Uji | Sumber Muat (`loadSource`) | Muat Sesi (`sessionLoad`) | `TTFT` | Kecepatan Decode (`tok/s`) | Token (`Bar`) | Waktu Inferensi Murni | Total Waktu Dinding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 4-Bar (Cold)** | `cdn_cold` *(`55,30 MiB` CDN: ORT `28,15` + H `27,14`)* | `15.006 ms` | `203 ms` | `37,2 tok/s` | `121` (`4`) | `3,44 dtk` | `18,45 dtk` |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 4-Bar (Warm)** | `cache_hit` *(`4,42×` cepat)* | **`3.392 ms`** | `203 ms` | `36,1 tok/s` | `121` (`4`) | `3,53 dtk` | `6,92 dtk` |
| **Desktop (`1280×800`, `1×`) — Harmonia INT8 8-Bar (Memori)** | `memory_session` | **`0 ms`** | **`47 ms`** | **`44,9 tok/s`** | `254` (`8`) | **`5,69 dtk`** | **`5,69 dtk`** |
| **Desktop (`1280×800`, `1×`) — Groove INT8 4-Bar (Cold)** | `cdn_cold` *(`4,01 MiB` CDN, ORT aktif)* | `1.848 ms` | `6 ms` | **`240,5 tok/s`** | `157` (`4`) | `0,66 dtk` | `2,51 dtk` |
| **Desktop (`1280×800`, `1×`) — Groove INT8 4-Bar (Warm)** | `cache_hit` *(Reload penuh; inisialisasi ulang ORT)* | `2.107 ms` | `134 ms` | `99,8 tok/s` | `157` (`4`) | `1,72 dtk` | `3,83 dtk` |
| **Desktop (`1280×800`, `1×`) — Groove INT8 8-Bar (Memori)** | `memory_session` | **`0 ms`** | **`9 ms`** | **`155,3 tok/s`** | `480` (`8`) | **`3,10 dtk`** *(3.099 ms)* | **`3,10 dtk`** |
| **Mobile (`390×844`, `4×` Main-Thread CDP) — Harmonia 4-Bar** | `cache_hit` *(setelah reload)* | `3.119 ms` | `265 ms` | `32,6 tok/s` | `121` (`4`) | `3,95 dtk` | `7,07 dtk` |
| **Mobile (`390×844`, `4×` Main-Thread CDP) — Groove 4-Bar** | `cache_hit` *(swap model tanpa reload, ORT panas)* | `442 ms` | `8 ms` | `159,6 tok/s` | `157` (`4`) | `0,99 dtk` | `1,43 dtk` |

   - **Catatan Metodologis Mobile CDP & Memori:** Pemakaian *JS Heap* pasca-optimasi UI *Vintage Vinyl* turun ke **`6,82 MiB`–`8,44 MiB` (`totalJSHeapSize <= 12,45 MiB`)**, sangat hemat untuk perangkat mobile RAM 4 GB. Perlu diperhatikan bahwa perbandingan Desktop Cold Groove (`1.848 ms`) vs Mobile Warm Groove (`442 ms` tanpa *page reload*, ORT sudah panas) berbeda kondisi dengan **Desktop Warm Reload (`2.107 ms`)** yang menginisialisasi ulang runtime WASM setelah `page.reload()`. Pengujian protokol Chromium CDP menemukan `Emulation.setCPUThrottlingRate({ rate: 4 })` memperlambat *Main UI Thread* sebesar `4×` (sementara *Dedicated Worker* berjalan pada *thread* OS terpisah; respons CDP `-32000: Operation is only supported for pages, not workers`). Audit UI terpisah (`docs/web_optimization_audit.json`, *Vintage Vinyl*) mencatat **`60,0 FPS`** Desktop (`1440×900`, `1.176` DOM nodes) dan **`54,5 FPS`** Mobile (`390×844`, `4×` Main-Thread CDP, `0` redraw kanvas).

### 7B. Penyempurnaan UI *Vintage Vinyl* & Verifikasi 200/200 Golden Vectors WASM
- Tampilan antarmuka produksi diselaraskan ke tema **Vintage Vinyl, Mother-of-Pearl & Machined Brass** (`fig7_web_studio_ui.png` & `docs/assets/studio-*.png`) dengan optimasi *lazy-loading* audio (`vendor-tone` ditunda hingga aksi audio pertama) dan pemisahan *playhead* GPU sehingga berkas terbesar `web/dist/` menyusut menjadi **`0,377 MiB`** (`395.445 B`), serta paritas **200/200 golden vectors** (`150` Harmonia *encode+transpose+hash u64*, `50` Groove *encode*) terverifikasi penuh langsung di **Node/WASM** lewat `verify-stage06a.mjs`.

---

## 8. Tahap 07 — Penyusunan & Verifikasi Naskah Lengkap Template BUSITI (SINTA 2)
1. **Protokol Penyusunan & Audit Naskah Akademik:**
   - Penyusunan naskah menerapkan empat protokol terstruktur: *Claim-Evidence Alignment* (verifikasi angka langsung dari JSON eksperimen, anti-halusinasi MOS/sitasi), penulisan prosa ilmiah dua tahap (kerangka data → paragraf akademik mengalir), audit prosa ilmiah enam lintasan, serta sanitasi dokumen *Layer A* (Unicode tersembunyi & metadata OOXML) dan *Layer B* (variasi editorial & tata bahasa akademik).
2. **Naskah Jurnal Lengkap & Bibliografi Sinkron (`docs/paper/manuscript/`):**
   - `ChordaCraft_BUSITI_v1.docx` dibangun secara non-destruktif dari templat asli BUSITI (`BUSITI Template 2024 NEW.docx`) serta disempurnakan menggunakan skrip audit `ml/eval/audit_busiti_manuscript.py`.
   - **Ringkasan Kepatuhan BUSITI & Audit Akhir (Terverifikasi Mandiri MS Word 16.0 PDF/PNG & Crossref API):**
     - Panjang naskah terverifikasi visual pada hasil ekspor **Microsoft Word 16.0 COM (`ExportAsFixedFormat`)** pasca-sinkronisasi UI *Vintage Vinyl*, *full-split PPL*, dan benchmark Groove 8-bar: **12 halaman** (memenuhi batas bebas biaya tambahan BUSITI **6–12 halaman**, dibanding 11 halaman / 5.542 kata pada draf awal Tahap 07 sebelum penambahan analisis *full-split PPL* & benchmark Groove Rust 8-bar), total **6.089 kata** (`ComputeStatistics(0)`), nol peringatan korup/perbaikan OOXML, nol halaman kosong, dan nol *caption* gambar terpisah.
     - Abstrak Indonesia **218 kata** (`0` simbol matematika) + **5 kata kunci**; *Abstract* Inggris **207 kata** (`0` simbol matematika) + **5 *keywords***; *Table1* + logo CC-BY-SA + tajuk/kaki halaman BUSITI terjaga penuh dengan kaki halaman judul diperbarui.
     - **Penyelarasan Templat & Substansi:** Seluruh 4 bab utama (`Pendahuluan`, `Metode`, `Hasil dan Pembahasan`, `Kesimpulan dan Saran`) dan 8 sub-bab terikat secara native pada daftar multilevel templat BUSITI (`numId=6`), seluruh singkatan (`FP32`, `FP16`, `INT8`, `QUInt8`, `FFN`, `VRAM`, `TTFT`, `CDP`) dijabarkan pada kemunculan pertama tanpa duplikasi `WASM`, simbol tabel memakai `≥`, `≤`, `×`, serta selisih *Val PPL* subset tetap Tabel 3 (24 sekuens × 512 token & 1.280 posisi paritas) dan riwayat ukuran aset statis (`0,537 → 0,552 → 0,377 MiB`) dijelaskan eksplisit.
     - **4 persamaan matematis native OMML** `(1)`–`(4)` rata kanan sesuai implementasi eksak `crates/chordacraft-core/src/{grammar,sampler}.rs` (penalti repetisi CTRL sadar-tanda $\tilde{z}_t(v)$ dengan indikator biner $r_t(v) \in \{0, 1\}$ pada Persamaan (3) dan marginalisasi *log-add-exp* $\hat{z}_t(\mathrm{EOS})$ pada Persamaan (4)), **4 tabel berstandar BUSITI** (`Tabel 1`–`Tabel 4` tajuk `#B4C6E7`, batas `0,5 pt`, TNR `8,5 pt`, `0` baris terpotong), serta **7 figur 300 DPI** (`Gambar 1`–`Gambar 7`: `fig1`–`fig7`) tertanam utuh.
     - Bagian `Kesimpulan dan Saran` tepat **2 paragraf padat tanpa butir daftar** (termasuk saran penelitian lanjutan uji pendengaran subjektif MOS tanpa mengarang angka MOS).
     - `references.bib` berisi **22 referensi IEEE nyata terverifikasi otonom** (`20/20` DOI lolos Crossref/DataCite+arXiv `200 OK`, `[4]` FIGARO OpenReview/arXiv + `[6]` MidiTok ISMIR PDF `200 OK` terverifikasi teks halaman 1; termasuk pembaruan DOI CRC Press `[20]` `10.1201/9781003162810-13`, halaman `[1]` `47704-47720`, `[9]` `1-5`, dan `[22]` `47:1-47:43`), dengan **14/22 (`63,6%`)** terbit **2021–2025** (`≥ 50%`) dan **0% sitasi diri**.
     - **Audit Claim-Evidence & Hygiene Layer A/B:** `0` angka JSON yang meleset (`missing_expected_json_numbers: []`), `0` karakter Unicode tersembunyi, metadata OOXML bersih (`Application: Microsoft Office Word`).

---

## 9. Status Kesiapan Rilis & Sinkronisasi Penuh
- **Tahap 00 s/d Tahap 08:** Kode sumber, model ONNX publik + runtime ORT CDN (`Jamaludinnnnm/chordacraft-onnx`), 7 figur (`fig1`–`fig7` selaras *Vintage Vinyl*), paket produksi `web/dist/` (`0,377 MiB` maks per berkas, 200/200 golden vectors lulus di native Rust & WASM), laporan evaluasi full-split PPL (`1,4023` / `1,3921` Harmonia; `4,9814` / `5,0652` Groove), benchmark Groove Rust 8-bar (`338,45 tok/s`), dan naskah siap tinjau `docs/paper/manuscript/ChordaCraft_BUSITI_v1.docx` + `references.bib`.
- **Langkah Manual Penulis:** Melengkapi nama penulis, afiliasi, kode pos, surel korespondensi, dan kaki halaman `Penulis Pertama, et. al.` pada Word, lalu menyinkronkan sitasi melalui Zotero/Mendeley dari `docs/paper/manuscript/references.bib` sebelum unggah OJS BUSITI.
