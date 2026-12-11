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
  - **Bilingual UI & Entry-Level Performance:** Instant `ID | EN` language switcher, zero Canvas 2D redraws during playback (GPU `translate3d` playhead), lazy-loaded audio chunking, and **60.0 FPS** Desktop / **47.3 FPS** mobile (`4×` CPU throttled) responsiveness.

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
      <p align="center"><sub><b>Responsive Mobile (`390×844`):</b> Zero horizontal overflow with 47.3 FPS playback under 4× CPU throttling.</sub></p>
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

All metrics below are directly measured from archived evaluation artifacts in [`docs/paper/`](docs/paper) and [`docs/web_optimization_audit.json`](docs/web_optimization_audit.json).

### 1. Corpus, Symbolic Decoding & Constrained Quality Gates

| Model / Decoding Mode | Corpus / Split | Val PPL | Test PPL | Syntax Validity | Chord Adherence | 4-Gram Rep Ratio | 4-Bar Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Markov 4-Gram (Baseline)** | PDMX (Harmonia vocab `383`) | `7.3502` | `7.2369` | — | — | — | — |
| **Harmonia Mode A (Unconstrained)** | PDMX (`56,745` scores) | `1.3873` | `1.3895` | `100.0%` | `88.75%` | `0.4211` | `0.0%` |
| **Harmonia Mode B (`Rust Grammar` + `λ=1.8`)** | PDMX (`56,745` scores) | **`1.3873`** | **`1.3895`** | **`100.0%`** | **`91.25%`** | **`0.1475` (-65%)** | **`0.0%`** |
| **Markov 4-Gram (Drum Baseline)** | Groove MIDI (`1,150` perf.) | `14.5844` | `13.4941` | — | — | — | — |
| **Groove v1 (`Rust Grammar`)** | Groove MIDI (`9` GM lanes) | **`4.9583`** | — | **`100.0%`** | **`100.0%` Fill Acc.** | — | — |

### 2. Single-File ONNX Quantization & Parity (`CPUExecutionProvider`, 4 Threads)

| Model Variant | File Size | Top-1 Token Agreement | Val PPL Delta | Decode Throughput | MIDI Validity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `harmonia-fp32` (Reference) | `100.61 MB` | `100.00%` | `0.000%` | `63.11 tok/s` | `100%` |
| `harmonia-fp16.onnx` | `50.43 MB` | **`100.00%`** | `+0.0003%` | `48.01 tok/s` | `100%` |
| **`harmonia-int8.onnx`** *(Default)* | **`27.14 MB`** | **`96.33%`** | **`+0.647%`** | **`103.86 tok/s`** | **`100%`** |
| **`groove-int8.onnx`** *(Default)* | **`4.01 MB`** | **`97.66%`** | **`-0.085%`** | **`330.53 tok/s`** | **`100%`** |

### 3. Real Browser Performance & Optimization Audit (Edge Chromium, Static `vite preview`)

| Environment | DOM Nodes | Boot JS Heap | Playback FPS | p95 Frame Time | Canvas Playback Redraws | Max Asset in `dist/` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Desktop (`1440×900`, `1×` CPU)** | `1,171` | `2.90 MB` | **`60.0 FPS`** | `17.42 ms` | **`0`** | **`0.377 MiB`** *(<< 25 MiB cap)* |
| **Mobile Entry (`390×844`, `4×` CPU)** | `1,171` | `14.19 MB` | **`47.3 FPS`** | `33.70 ms` | **`0`** | **`0.377 MiB`** |

*Edge inference benchmarks (`browser_benchmark.json` / `web_optimization_audit.json`):* Harmonia `INT8` generates 4 bars in **215 ms TTFT** (`38.4–42.0 tok/s`) on Desktop and **226 ms TTFT** (`37.2 tok/s`) at `4×` CPU throttle; Groove `INT8` generates 4 bars in **7–12 ms TTFT** (`159–300 tok/s`).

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
# Production build & Cloudflare Pages <25 MiB verification
npm --prefix web run build
npm --prefix web run verify

# Automated E2E + Desktop (60 FPS) & 4x CPU Mobile performance audit (requires Edge/Chrome)
npm --prefix web run audit:ui

# Rust core test suite (10/10 unit tests + 200 golden vector parity)
cargo test --workspace
```

### Deploy Free on Cloudflare Pages (`$0`)

Connect this repository in Cloudflare Pages with:
- **Root directory:** `web`
- **Build command:** `npm run build`
- **Build output directory:** `dist`
- **Node version:** `22` (`web/.nvmrc`)

[`web/public/_headers`](web/public/_headers) automatically enables `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` for `SharedArrayBuffer` WASM SIMD threads while allowing anonymous CORS fetches to Hugging Face Hub CDN.

---

## Open Datasets, Models & Attributions

- **Public Model & ORT CDN Weights:** [`Jamaludinnnnm/chordacraft-onnx`](https://huggingface.co/Jamaludinnnnm/chordacraft-onnx)
- **Harmonia Training Corpus:** **PDMX** (Public Domain MusicXML Dataset — CC0 / Public Domain, Zenodo `14648209`)
- **Groove Training Corpus:** **Google Magenta Groove MIDI Dataset (GMD)** — CC-BY 4.0
- **Grand Piano Audio Samples:** **Salamander Grand Piano** by Alexander Holm — CC-BY 3.0
- **Inference & Audio Stack:** ONNX Runtime Web, Tone.js, Rust (`wasm-bindgen`), React 19, Vite 6
