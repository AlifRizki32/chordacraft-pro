<div align="center">

# ChordaCraft Studio

**Zero-Server Polyphonic Piano & 9-Piece Drum AI Studio Running 100% Locally in Your Browser**

[![Rust WASM](https://img.shields.io/badge/Rust_Core-WASM_%2B_PyO3-orange?style=for-the-badge&logo=rust)](crates/chordacraft-core)
[![ONNX Runtime Web](https://img.shields.io/badge/Inference-ONNX_Runtime_Web-005A9E?style=for-the-badge&logo=onnx)](https://huggingface.co/Jamaludinnnnm/chordacraft-onnx)
[![React + Vite](https://img.shields.io/badge/Frontend-React_19_%2B_Vite_6-61DAFB?style=for-the-badge&logo=react)](web)
[![Zero Server](https://img.shields.io/badge/Backend_Cost-%240_Static_Edge-10B981?style=for-the-badge)](web/public/_headers)

*Compose expressive piano arrangements and synchronized drum grooves with deterministic music grammar, tactile hardware-inspired controls, offline Browser Cache API model persistence, and multi-track `.mid` / 16-bit `.wav` export — with zero cloud GPU fees.*

<br />

<img src="docs/assets/studio-hero-desktop.png" alt="ChordaCraft Studio — Vintage Vinyl, Mother-of-Pearl & Machined Brass Interface" width="100%" />

</div>

---

## Highlights & Capabilities

- **100% Client-Side Neural Inference (Zero Server):** Dual autoregressive Transformer models compiled to **single-file KV-cache ONNX (`INT8` & `FP16`)** run inside a dedicated Web Worker using `onnxruntime-web` (WASM SIMD + Browser Cache API). Cold CDN download takes seconds once; subsequent sessions load straight from local cache.
- **Deterministic Rust Grammar & Codec Core (`crates/chordacraft-core`):** Shared across Python training (`PyO3`) and the browser (`wasm-bindgen`), preventing training-serving skew. Enforces valid REMI+ symbolic syntax, polyphony bounds, bar/beat structure, and soft chord guidance ($\lambda$) at decoding time, paired with a **Rust Humanizer** for natural velocity/micro-timing curves.
- **4 Interactive AI Co-Creation Modes:**
  1. **Chords → Piano:** Generates full 4-bar or 8-bar polyphonic piano parts anchored to customizable per-bar chord keycaps, Key/Time Signature, Note Activity (4 levels), Creativity Temperature, and Chord Guidance ($\lambda$).
  2. **Continue:** Extends existing piano bars coherently forward.
  3. **Fill Gap (FIM):** Uses Fill-in-the-Middle conditioning to regenerate a selected middle bar span so it bridges left and right musical context cleanly.
  4. **Add Groove:** Generates synchronized 9-instrument drum patterns (`Pop`, `Rock`, `Jazz`, `Funk`, `Lo-Fi`) with optional `Bar_FILL` transition bars.
- **Full-Featured Browser DAW:**
  - **Turntable Transport & VFD Console:** Animated vinyl platter displaying live active chords, articulated tonearm, machined brass transport knobs, live VU meter, loop, and metronome.
  - **Interactive Piano Roll & 9-Lane Drum Deck:** Click/drag to create, move, resize, or erase notes (`Delete`/`Ctrl+Z`/`Ctrl+Y`/`Space`), auto-detect chords from notes via Krumhansl-Schmuckler bass-weighted scoring, toggle `FILL` bars, and zoom X/Y.
  - **Tone.js Audio & Studio Export:** *Salamander Grand Piano* (13-point half-octave sampler) + offline *Warm Synth* voice toggle, 9-piece synthesized GM drum kit, **MIDI (`.mid`)** import/export, offline-rendered **16-bit PCM Audio (`.wav`)**, **`.json`** project export/import, and automatic local **IndexedDB** persistence.
  - **Bilingual UI & Entry-Level Performance:** Instant `ID | EN` language switcher, zero Canvas 2D redraws during playback (GPU `translate3d` playhead), lazy-loaded audio chunking, and **60.0 FPS** Desktop (`1×`) / **54.5 FPS** mobile (`390×844`, `4×` Main-Thread CDP throttled) UI playback responsiveness.

---

## Visual Showcase

### Full Workspace — Piano Roll, 9-Lane Drum Deck & Milled Brass Mixer

<img src="docs/assets/studio-full-workspace.png" alt="Full ChordaCraft Studio Workspace with AI-generated Piano Roll, 9-Lane Drum Deck, and Mixer" width="100%" />

### Interactive Chord Keycap Editor & Mobile Responsive Layout

<table>
  <tr>
    <td width="66%" valign="top">
      <img src="docs/assets/studio-chord-picker.png" alt="Machined Brass Chord Picker Popover with instant Tone.js chord audition" width="100%" />
      <p align="center"><sub><b>Brass Chord Picker Popover:</b> 12 chromatic roots × 7 chord qualities with live chord audition and 1-click starter presets.</sub></p>
    </td>
    <td width="34%" valign="top">
      <img src="docs/assets/studio-mobile.png" alt="Responsive 390x844 Mobile Layout" width="100%" />
      <p align="center"><sub><b>Responsive Mobile (`390×844`):</b> Zero horizontal overflow with 54.5 FPS UI playback under 4× Main-Thread CDP CPU throttling.</sub></p>
    </td>
  </tr>
</table>

---

## System Architecture

```mermaid
flowchart LR
    A["Rust Core (chordacraft-core)\nREMI+ Codec · Grammar · Humanizer"] -->|PyO3| B["PyTorch Training & Ablation\nHarmonia 25.9M + Groove 3.3M"]
    A -->|wasm-pack| C["Browser Web Worker\nWasmGrammarSampler + AI Loop"]
    B -->|ONNX Opset 17 KV-Cache| D["Hugging Face Hub CDN\nJamaludinnnnm/chordacraft-onnx"]
    D -->|CORS * + SHA-256| E["Browser Cache API\nchordacraft-models-v1"]
    E --> C
    C -->|Streaming Piano & Drum Bars| F["React 19 + Canvas 2D Studio\nTone.js + IndexedDB + WAV/MID Export"]
```

---

## Verified Research & Edge Benchmark Results

All metrics below are directly measured from archived evaluation artifacts in [`docs/paper/`](docs/paper) and [`docs/web_optimization_audit.json`](docs/web_optimization_audit.json). Units follow exact JSON measurements (`MiB = bytes / 1,048,576`, `KiB = bytes / 1,024`).

### 1. Corpus, Symbolic Decoding & Constrained Quality Gates

| Model / Decoding Mode | Corpus / Split | Val PPL | Test PPL | Syntax Validity | Chord Adherence | KL Pitch-Class | Density ρ | 4-Gram Rep (Loops) | 4-Bar Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Markov 4-Gram (Harmonia)** | PDMX (`8M` train / `500k` eval tok) | `7.3502` | `7.2369` | — | — | `0.01460` *(Ref)* | — | — | — |
| **Harmonia S3 (Full Split, Token-Weighted)** | PDMX (`1,394` val / `1,382` test) | **`1.4023`** (`5.24×`) | **`1.3921`** (`5.20×`) | — | — | — | — | — | — |
| **Harmonia Stage 04D (Unconstrained)** | PDMX (`48` batches / `768` val seqs) | `1.4093` | — | `100.0%` | `78.75%` *(FAIL)* | `0.06170` *(FAIL)* | `0.9216` | — | `0.0%` |
| **Harmonia Stage 04.5 Mode A (Unconstrained)** | PDMX (`192`-seq PPL subset) | `1.3873` | `1.3895` | `100.0%` | `88.75%` | `0.02227` | `0.9320` | `0.4211` (`1/30`) | `0.0%` |
| **Harmonia Stage 04.5 Mode B (`Rust Grammar` + `λ=1.8`)** | PDMX (`192`-seq PPL subset) | `1.3873` | `1.3895` | **`100.0%`** | **`91.25%`** | `0.03042` | `0.9001` | **`0.1475`** (`2/30`) | **`0.0%`** |
| **Markov 4-Gram (Drum)** | Groove MIDI (`1,150` perf.) | `14.5844` | `13.4941` | — | — | — | — | — | — |
| **Groove v1 (Full Split / Stage 04A `T=0.90`)** | Groove MIDI (`238` val / `202` test) | **`4.9814`** (`4.9583` 04A) | **`5.0652`** | **`100.0%`** | **`100.0%` Fill Acc.** | — | — | — | — |

<details>
<summary><b>Protocol Details & Known Trade-Offs (Read Before Citing)</b></summary>

- **Full-split vs subset PPL:** Exact token-weighted full-split evaluation (`docs/paper/03_eval_reports/full_split_ppl_report.json`, PyTorch FP32, zero padding drift `diff=0.0`) yields **`1.4023` Val** (`1,394` seqs, `1,232,697` target tokens, `5.24×` vs Markov) and **`1.3921` Test** (`1,382` seqs, `1,201,261` target tokens, `5.20×` vs Markov) for Harmonia; and **`4.9814` Val** (`238` seqs, `2.93×`) / **`5.0652` Test** (`202` seqs, `2.66×`) for Groove. Stage 04.5's `1.3873`/`1.3895` used a `24-batch` (`192`-seq) CPU subset.
- **Stage 04D initial failure (`4/6` gates):** Caused by non-canonical prompt token order `[Bar, Pos_0, Chord_*]` in `chord_adherence_pct` (`78.75%`) and val-vs-test prompt asymmetry inflating `KL` (`0.06170`). Fixing both in Stage 04.5 yielded `6/6` locked gate passes for both Mode A and Mode B.
- **Mode A vs Mode B protocol asymmetry & trade-offs:** Mode A (`seed=100+i`, `max_new_tokens=220`) and Mode B (`seed=200+i`, `max_new_tokens=360`, `λ=1.8` on forced chords, `max_new_tokens=520` density sweep) used differing sampling seeds and token budgets (`harmonia_ablation_decoding.json`). Mode B raises chord adherence `+2.50 pp` (`88.75% → 91.25%`) and lowers mean 4-gram pitch repetition by `65.0%` (`0.4211 → 0.1475`), **but** increases `monotone_or_loop_count` (`1/30 → 2/30`), worsens pitch-class `KL` (`0.02227 → 0.03042`), lowers Density Spearman $\rho$ (`0.9320 → 0.9001`), and worsens FIM `jump_ratio` (`1.212 → 1.347`). Both Mode A and Mode B have higher `KL` than Markov (`0.01460`) and pass the locked `kl_beats_markov` check via its hardcoded `+0.02` tolerance margin (`<= 0.03460`).
- **Metric definitions & cross-target parity:** `syntax_validity_pct = 100.0%` checks Rust decoder non-crash recoverability on `n=30` Harmonia / `n=20` Groove outputs. Groove `drum_fill_accuracy_pct = 100.0%` (`n=20`) checks ≥ 1 drum hit in a bar explicitly prompted with `Bar_FILL` at bar start (10 audit `.mid` valid; `0` `.wav` rendered in Stage 04A because FluidSynth was absent). All **200/200 golden vectors** (`150` Harmonia encode+transpose+u64-hashes, `50` Groove encode) pass in both native Rust (`cargo test`) and compiled Node/WASM (`npm run verify`).

</details>

### 2. Single-File ONNX Quantization & Parity (`CPUExecutionProvider`, 4 Threads, `onnxruntime 1.31.1`)

| Model Variant | File Size | Prefill Top-1 | Decode KV Top-1 | Overall Top-1 (`1,280` pos) | Val PPL (`24×512` subset) | Decode Speed (Rust 8-Bar) | MIDI Validity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `harmonia-fp32` (PyTorch / ONNX) | `98.79` / `100.61 MiB` | `100.00%` | `100.00%` | `100.00%` | `1.4538` (`0.00%`) | `36.39` / `63.11 tok/s` | `100%` |
| `harmonia-fp16.onnx` | `50.43 MiB` | `100.00%` | `100.00%` | **`100.00%`** | `1.4538` (`+0.0003%`) | `48.01 tok/s` | `100%` |
| **`harmonia-int8.onnx`** *(Default)* | **`27.14 MiB`** | `94.40%` *(below 95%)* | `99.22%` | **`96.33%`** | `1.4632` (**`+0.647%`**) | **`103.86 tok/s`** | **`100%`** |
| `groove-fp32` (PyTorch / ONNX) | `12.45` / `13.18 MiB` | `100.00%` | `100.00%` | `100.00%` | `5.3228` (`0.00%`) | `109.38` / `262.51 tok/s` | `100%` |
| `groove-fp16.onnx` | `6.66 MiB` | `99.87%` | `100.00%` | `99.92%` | `5.3228` (`+0.0003%`) | `199.69 tok/s` | `100%` |
| **`groove-int8.onnx`** *(Default)* | **`4.01 MiB`** | `97.14%` | `98.44%` | **`97.66%`** | `5.3182` (**`-0.085%`**) | **`338.45 tok/s`** (`1.60 s` full) | **`100%`** |

*Note:* Harmonia INT8 missed the `≥ 95%` parity threshold on **prefill alone (`94.40%`)**, though decode KV-cache (`99.22%`) brought combined 1,280-position agreement to **`96.33%`**. Groove throughput shown above comes from the uncapped **Rust `PyGrooveSampler` 8-bar benchmark** (`docs/paper/04_ablation_and_onnx/groove_rust_8bar_benchmark.json`: `100%` 8-bar + `Bar_FILL` completion, `527.6` avg tokens INT8, `2.39 ms` TTFT, `1.600 s` total wall time vs PyTorch `5.290 s`); the earlier Stage 05 parity script (`onnx_parity_benchmark.json`) used a Python sampler capped at `360` tokens (`330.53 tok/s` INT8).

### 3. Real Browser Performance & Optimization Audit (Edge Chromium, Static `vite preview`, *Vintage Vinyl* Build)

1. **Production UI & Cold-Boot Optimization Audit (`docs/web_optimization_audit.json`, max `dist/` asset `0.377 MiB`):**

| Environment | DOM Nodes | Boot JS Heap | Playback FPS | p95 Frame Time | Canvas Redraws | Cold CDN 4-Bar Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Desktop (`1440×900`, `1×` CPU)** | `1,176` | `2.93 MiB` | **`60.0 FPS`** | `17.13 ms` | **`0`** | Harmonia INT8: `330 ms TTFT`, `30.5 tok/s` (`12,607 ms` load)<br/>Groove INT8: `9 ms TTFT`, `147.1 tok/s` (`1,328 ms` load) |
| **Mobile Entry (`390×844`, `4×` Main-Thread CDP)** | `1,176` | `18.23 MiB` | **`54.5 FPS`** | `33.18 ms` | **`0`** | — |

2. **Cold / Warm Cache API / 8-Bar Browser Latency Benchmark (`docs/paper/06_web_benchmark/browser_benchmark.json`, *Vintage Vinyl* build, Intel Core i3-1115G4, `numThreads = 1` WASM SIMD):**

| Scenario | Load Source | Session Load | TTFT | Decode Speed | Inference Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Desktop (`1×`) — Harmonia INT8 4-Bar (Cold) | `cdn_cold` (`55.30 MiB`: ORT `28.15` + H `27.14 MiB`) | `15,006 ms` | `203 ms` | `37.2 tok/s` | `3.44 s` |
| Desktop (`1×`) — Harmonia INT8 4-Bar (Warm Reload) | `cache_hit` (`4.42×` faster session load) | `3,392 ms` | `203 ms` | `36.1 tok/s` | `3.53 s` |
| Desktop (`1×`) — Harmonia INT8 8-Bar (In-Memory) | `memory_session` | `0 ms` | `47 ms` | `44.9 tok/s` | `5.69 s` |
| Desktop (`1×`) — Groove INT8 4-Bar (Cold, Hot ORT) | `cdn_cold` (`4.01 MiB`) | `1,848 ms` | `6 ms` | `240.5 tok/s` | `0.66 s` |
| Desktop (`1×`) — Groove INT8 4-Bar (Warm Reload) | `cache_hit` *(re-initializes ORT WASM on reload)* | `2,107 ms` | `134 ms` | `99.8 tok/s` | `1.72 s` |
| Desktop (`1×`) — Groove INT8 8-Bar (In-Memory) | `memory_session` | `0 ms` | `9 ms` | `155.3 tok/s` | `3.10 s` |
| Mobile (`390×844`, `4×` UI CDP*) — Harmonia 4-Bar | `cache_hit` (after reload) | `3,119 ms` | `265 ms` | `32.6 tok/s` | `3.95 s` |
| Mobile (`390×844`, `4×` UI CDP*) — Groove 4-Bar | `cache_hit` *(hot-ORT model swap, no reload)* | `442 ms` | `8 ms` | `159.6 tok/s` | `0.99 s` |

*\*Methodological caveat:* Chromium's `Emulation.setCPUThrottlingRate({ rate: 4 })` throttles the **UI Main Thread only** (where UI playback measured `54.5 FPS`); Dedicated Web Workers (`aiWorker.ts`) are rejected by CDP (`-32000`) and executed unthrottled on the host Core i3-1115G4 CPU. Full INT8 Cache API footprint (`ORT 28.15 + Harmonia 27.14 + Groove 4.01 MiB`) = **`59.31 MiB` (`62,191,805 bytes`)**; JS Heap during generation was `6.82 MiB` (Desktop) / `8.44 MiB` (Mobile). Pre-redesign Stage 06B snapshot is preserved at [`browser_benchmark_stage06b.json`](docs/paper/06_web_benchmark/browser_benchmark_stage06b.json).

<details>
<summary><b>View Research Benchmark Charts (ONNX Quantization & Browser Edge Latency)</b></summary>
<br />
<p align="center">
  <img src="docs/paper/figures/fig5_onnx_quantization_benchmark.png" alt="ONNX Quantization Benchmark" width="90%" />
  <br /><br />
  <img src="docs/paper/figures/fig6_browser_edge_benchmark.png" alt="Browser Edge Inference Benchmark" width="90%" />
</p>
</details>

---

## Repository Structure

```text
.
├── .github/workflows/       # Rust workspace test & wasm32 check CI
├── crates/chordacraft-core/ # Shared Rust core (REMI+ codec, grammar, sampler, humanizer, PyO3 & WASM bindings)
├── docs/
│   ├── assets/              # Documentation UI screenshots
│   ├── paper/               # Training metrics, ablation JSONs, 300 DPI figures, and BUSITI manuscript sources
│   ├── ChordaCraft_Pro_Blueprint.pdf
│   └── web_optimization_audit.{md,json}
├── kaggle/                  # Reproducible Kaggle CPU data-prep & 2x T4 GPU training runners
├── ml/
│   ├── data/                # 6-stage PDMX & Groove curation pipeline + splits
│   ├── eval/                # Evaluation, quality gate checks, figure generation & WAV rendering
│   ├── export/              # Single-file ONNX KV-cache exporter, parity verification & HF CDN scripts
│   └── train/               # DDP curriculum trainer (Harmonia S1→S2 FIM→S3 + Groove v1)
├── notebooks/               # Colab smoke-check runner
├── shared/                  # Canonical vocabulary (vocab.json), split manifest & 200 golden vectors
└── web/                     # Static React + TypeScript + Vite + Rust WASM + ORT Web Studio
    ├── public/              # COOP/COEP _headers, SPA _redirects, models.json, vocab.json, vinyl favicon
    ├── scripts/             # Build verification, browser latency benchmark & UI/FPS audit scripts
    └── src/                 # Studio UI components, Web Worker AI client, Tone.js lazy audio engine, WASM pkg
```

---

## Quick Start

### Prerequisites
- **Node.js ≥ 20** (recommended **v22**, see [`web/.nvmrc`](web/.nvmrc)) & npm
- Optional for rebuilding Rust WASM or running native Rust tests: **Rust toolchain** (`wasm32-unknown-unknown` + `wasm-pack`)
- Optional for training/export scripts: **Python ≥ 3.10** with PyTorch & ONNX Runtime

### Run Web Studio Locally

```bash
git clone https://github.com/AlifRizki32/chordacraft-pro.git
cd chordacraft-pro/web
npm install
npm run dev
```

Open the printed `http://localhost:5173` URL. Prebuilt WASM bindings (`web/src/wasm/`) are already included, and ONNX weights automatically stream & cache from [`Jamaludinnnnm/chordacraft-onnx`](https://huggingface.co/Jamaludinnnnm/chordacraft-onnx).

### Build, Verify & Audit

```bash
# Production build, <25 MiB cap & 200/200 golden vectors inside Node/WASM
npm --prefix web run build
npm --prefix web run verify

# Automated E2E + Desktop (60.0 FPS) & 4x Main-Thread CDP Mobile performance audit (requires Edge/Chrome)
npm --prefix web run audit:ui

# Rust core test suite (10 unit tests covering codec, grammar, humanizer & 200 native golden vectors)
cargo test --workspace
```

### Deploy Free on Cloudflare Pages (`$0`)

Connect this repository in Cloudflare Pages with:
- **Root directory:** `web`
- **Build command:** `npm run build`
- **Build output directory:** `dist`
- **Node version:** `22` (`web/.nvmrc`)

[`web/public/_headers`](web/public/_headers) sets `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (`crossOriginIsolated = true` for `SharedArrayBuffer` readiness while permitting anonymous CORS fetches to Hugging Face Hub CDN). Production ONNX inference runs on single-threaded WASM SIMD (`numThreads = 1`) inside the dedicated Web Worker to avoid Chromium's nested `em-pthread` worker deadlock.

---

## Open Datasets, Models & Attributions

- **Public Model & ORT CDN Weights:** [`Jamaludinnnnm/chordacraft-onnx`](https://huggingface.co/Jamaludinnnnm/chordacraft-onnx)
- **Harmonia Training Corpus:** **PDMX** (Public Domain MusicXML Dataset — CC0 / Public Domain, Zenodo `14648209`)
- **Groove Training Corpus:** **Google Magenta Groove MIDI Dataset (GMD)** — CC-BY 4.0
- **Grand Piano Audio Samples:** **Salamander Grand Piano** by Alexander Holm — CC-BY 3.0
- **Inference & Audio Stack:** ONNX Runtime Web, Tone.js, Rust (`wasm-bindgen`), React 19, Vite 6
