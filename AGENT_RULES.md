# AGENT_RULES.md — Guardrails Keras & Kontrak Operasi ChordaCraft v1

Dokumen ini mengikat seluruh eksekusi Agentic AI dan pipeline pelatihan/evaluasi ChordaCraft v1. Pelanggaran terhadap salah satu aturan di bawah ini dianggap gagal audit (`NO-GO`).

---

## 0. Override Arsitektur v1 (100% Gratis / Rp 0 & Tanpa Kartu Kredit)

Untuk rilis v1, aturan berikut menggantikan Bab 09 serta sebagian Bab 02/10/11 pada `ChordaCraft_Pro_Blueprint.pdf`:
1. **Tanpa SaaS Berbayar di v1:** Dilarang membuat folder `api/`, skema Cloudflare D1, Google OAuth, Lemon Squeezy, Midtrans/Xendit QRIS, ataupun pembatasan Tier Free vs Pro. Seluruh fitur musikal (*Continue*, *Chords → Piano*, *Infill 1–8 bar*, *Add Drums*, *Multi-track MIDI*, *Export WAV*) terbuka gratis untuk semua pengguna.
2. **Batas Keamanan Hardware Mobile Tetap Berlaku:** Maksimal 8 bar, 1 take, model INT8, dan *sliding window* saat melebihi batas konteks `2048` token di perangkat mobile.
3. **100% Static Serverless SPA:** Hosting web v1 hanya di Cloudflare Pages (`*.pages.dev`, tanpa domain berbayar) dengan `web/public/_headers` yang menyetel COOP (`same-origin`) dan COEP (`credentialless`) agar `SharedArrayBuffer` / multi-thread WASM aktif.
4. **Distribusi Bobot via Hugging Face Hub Public Repo:** Gantikan Cloudflare R2 dengan **Hugging Face Hub Public Model Repo** (`Jamaludinnnnm/chordacraft-onnx`) untuk menyimpan `harmonia-int8.onnx`, `harmonia-fp16.onnx`, `groove-int8.onnx`, `groove-fp16.onnx`, dan `models.json`, lalu cache permanen di browser menggunakan Cache API.
   - 3 Repo Resmi Hugging Face (`Jamaludinnnnm`):
     - Private Dataset (Shard Tahap 02): `Jamaludinnnnm/chordacraft-pdmx-shards`
     - Private Model (Checkpoint, TensorBoard & Audit Archive): `Jamaludinnnnm/chordacraft-checkpoints`
     - Public Model (Rilis ONNX akhir v1): `Jamaludinnnnm/chordacraft-onnx`
5. **Persistensi Proyek 100% Lokal:** Simpan proyek pengguna di `IndexedDB` browser dengan tombol Export/Import file proyek (`.json`) sebagai pengganti Cloud Sync.

---

## 1. Guardrail 1 — Immutable Files Lock

Agent **DILARANG KERAS** memodifikasi berkas berikut tanpa izin eksplisit tertulis dari Arsitek/Auditor manusia:
- `shared/vocab.json` (sumber tunggal kosakata REMI+ yang di-embed saat kompilasi Rust)
- `shared/split_manifest.json` (manifest split dataset anti-leakage `train`/`val`/`test` yang terkunci dengan `overlap == 0`) & `shared/golden/golden_vectors.json` (200 vektor paritas PyO3 ↔ WASM)
- `ml/eval/audit_gate.py` (gerbang kelulusan Quality Gate Bab 7.1)

**Tujuan:** Mencegah *reward hacking* di mana skrip evaluasi atau kamus token diubah agar checkpoint buruk seolah lulus audit.

---

## 2. Guardrail 2 — Wall-Clock Safety Exit & Logging TensorBoard

Setiap skrip training wajib menerapkan batas waktu keras agar proses tidak dibunuh paksa oleh platform sebelum checkpoint terakhir tersimpan:
- **Kaggle T4×2:** `--max_wall_minutes 675` (11 jam 15 menit, aman sebelum batas sesi 12 jam).
- **Google Colab T4:** `--max_wall_minutes 210` (3 jam 30 menit).

**Spesifikasi Pelacakan Eksperimen (Tanpa Layanan Eksternal Berbayar):**
- Seluruh metrik training/validasi dicatat secara lokal ke **PyTorch TensorBoard (`runs/`)** dan **`metrics.jsonl`**.
- Secara berkala (tiap 500 step) serta saat batas waktu tercapai atau di akhir training:
  1. Push checkpoint penuh yang *resumable* (`model.safetensors`, `optimizer.pt`, `scheduler.pt`, `scaler.pt`, `rng_state.pth`, `trainer_state.json`), log **TensorBoard (`runs/`)**, **`metrics.jsonl`**, serta sampel **`audit_out/samples/*.wav`** ke Hugging Face Hub Private Repo (`Jamaludinnnnm/chordacraft-checkpoints`).
  2. Tulis `audit_report.json` lengkap.
  3. Keluar bersih dengan `exit 0`.

---

## 3. Guardrail 3 — NaN / Divergence Kill-Switch & Batasan Turing T4 (`sm_75`)

GPU NVIDIA Tesla T4 (arsitektur Turing `sm_75`) **tidak** mendukung `bfloat16` native dan **tidak** mendukung FlashAttention-2.
- Skrip pelatihan **WAJIB** memakai `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`, menghitung `CrossEntropyLoss` dalam `FP32`, dan menggunakan PyTorch native `F.scaled_dot_product_attention`.
- **Kill-Switch Numerik:** Hentikan run secara otomatis (`abort`) apabila:
  1. `loss` bernilai `NaN` atau `Inf`, ATAU
  2. `GradScaler.get_scale() < 1.0` selama **5 step berturut-turut**, ATAU
  3. `val_loss` naik `> 10%` selama **3 kali evaluasi berturut-turut**.

---

## 4. Guardrail 4 — Throughput Kill-Switch & Handoff Batch

- Periksa kecepatan throughput pada **step 50**:
  - Abort otomatis bila throughput `< 15.000 tok/s` pada Kaggle T4×2 DDP.
  - Abort otomatis bila throughput `< 8.000 tok/s` pada Google Colab 1× T4.
- **Kunci Effective Batch Global = 64 sekuens** untuk Harmonia:
  - Kaggle 2× T4 (`torchrun --nproc_per_node=2`): `per_device_batch = 16`, `grad_accum = 2`.
  - Colab 1× T4: `per_device_batch = 16`, `grad_accum = 4`.

---

## 5. Guardrail 5 — Mandatory Human Ear Audit & `audit_report.json`

Setiap akhir training run wajib merender **10 sampel evaluasi** (`.mid` + `.wav` melalui FluidSynth dengan SoundFont `FluidR3_GM.sf2`) ke direktori `audit_out/samples/` agar auditor manusia dapat mendengar langsung musikalitasnya (mencegah *hallucinated success*).

Setiap run juga wajib menghasilkan berkas `audit_report.json` sesuai skema berikut:

```json
{
  "operation": "O4_harmonia_s2_fim",
  "git_commit": "a1b2c3d",
  "platform": "kaggle_t4x2_ddp",
  "gpu_count_detected": 2,
  "status": "completed_clean",
  "compute_used_minutes": 185,
  "tokens_seen": 750000000,
  "avg_tokens_per_sec": 54200,
  "peak_vram_gb_per_gpu": 7.4,
  "metrics": {
    "val_ppl": 3.65,
    "chord_adherence_pct": 88.2,
    "memorization_4bar_pct": 0.3
  },
  "audio_samples": "audit_out/samples/*.wav",
  "gate_passed": true
}
```

---

## 6. Protokol Secrets & Kaggle Kernel Permanen

- Dilarang menulis token, API key, atau isi `kaggle.json` di dalam kode, config, atau prompt.
- Gunakan **2 slug kernel permanen** (`kernel_type: "script"`):
  - `johndoee32/chordacraft-cpu-data-prep`
  - `johndoee32/chordacraft-gpu-trainer` (wajib `"machine_shape": "NvidiaTeslaT4"`)
- Tautkan **`HF_TOKEN`** satu kali melalui Web UI Kaggle (*Add-ons → Secrets*) setelah `kaggle kernels push` perdana.

---

## 7. Aturan Pengarsipan Jurnal SINTA 2 (`docs/paper/`)

Mulai dari **Tahap 04B–04D (Harmonia S1–S3)** hingga **Tahap 05 (Ekspor ONNX & Kuantisasi INT8/FP16)** dan **Tahap 06 (Web/Mobile Benchmark & Human Listening Test)**, setiap selesai satu tahap training, evaluasi, atau benchmark, Agent **WAJIB** otomatis:
1. Mengarsipkan artefak laporan ringan (**JSON, CSV, Markdown, dan grafik `.png`/`.pdf` saja** — dilarang keras meng-commit `.bin`, `.safetensors`, `.pt`, `.pth`, `.onnx`, atau `.wav` ke Git) ke subdirektori terkait di `docs/paper/`:
   - `docs/paper/01_dataset/` — Ringkasan dataset, funnel, dan manifest split.
   - `docs/paper/02_training_logs/` — State pipeline, CSV kurva loss/PPL, dan ringkasan konvergensi.
   - `docs/paper/03_eval_reports/` — `audit_report.json`, baseline Markov, dan laporan audit anomali musikal.
   - `docs/paper/04_ablation_and_onnx/` — Tabel ablasi kuantisasi (FP32/FP16/INT8), ukuran model, dan paritas token.
   - `docs/paper/05_listening_test/` — Hasil uji dengar manusia (*MOS / preference*) dan metrik latensi inferensi browser/mobile.
   - `docs/paper/figures/` — Grafik publikasi 300 DPI `.png` dan vektor `.pdf` dari `ml/eval/generate_paper_figures.py`.
2. Memperbarui `docs/paper/EXPERIMENT_LOG.md` dengan kronologi eksperimen, hiperparameter, tabel metrik terbaru, serta analisis kritis anomali secara jujur sebelum melanjutkan ke tahap berikutnya.

---

## 8. Otonomi Penuh Eksekusi & Prioritas Kualitas di Atas Segalanya

1. **Otonomi Penuh Eksekusi (Git, Hugging Face, & Kaggle):**
   - Akun Git (`origin/main`), Hugging Face CLI (`Jamaludinnnnm`), dan Kaggle CLI (`johndoee32`) telah terautentikasi di mesin lokal.
   - Agent berwenang penuh menjalankan `git commit`, `git push origin main` (wajib memverifikasi `git status` bersih dari berkas biner besar, bobot model, maupun kredensial rahasia terlebih dahulu), serta mengunggah rilis ONNX/artefak ke Hugging Face Hub (`Jamaludinnnnm/chordacraft-onnx` dan `Jamaludinnnnm/chordacraft-checkpoints`) secara mandiri tanpa meminta eksekusi perintah manual oleh pengguna.
   - Untuk beban kerja yang membutuhkan cloud GPU, `kaggle kernels push` tetap diizinkan (status `QUEUED` pada GPU `T4×2` *free tier* adalah normal saat antrean penuh). Namun untuk pekerjaan pasca-pelatihan seperti **Tahap 05 (Ekspor ONNX & Kuantisasi)** dan **Tahap 06 (Web Studio & Benchmark Lokal)**, jalankan langsung secara penuh di lokal Windows demi kecepatan dan keandalan.
2. **Kualitas di Atas Segalanya (Larangan Memangkas Tes/Konteks Demi Irit Token):**
   - **DILARANG KERAS** memangkas pemeriksaan error, memotong *traceback* saat debugging, melewati unit/integration test, atau menyederhanakan arsitektur/akurasi numerik demi menghemat token. Kualitas keluaran, paritas numerik, dan kebersihan rekayasa kode adalah prioritas tertinggi.
   - Hindari hanya pemborosan yang tidak memberi nilai tambah (seperti *polling* status berulang-ulang di chat setiap 1–2 menit saat menunggu proses latar belakang berjalan).
3. **Immutable Files Lock Tetap Berlaku Mutlak:** Guardrail 1 (`shared/vocab.json`, `shared/split_manifest.json`, `shared/golden/golden_vectors.json`, dan `ml/eval/audit_gate.py`) tetap tidak boleh disentuh dalam kondisi apa pun.
