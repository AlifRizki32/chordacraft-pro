# ChordaCraft v1 (100% Free / Static Serverless Studio)

Studio *co-creation* musik simbolik (Piano AI **Harmonia** + Drum Groove **Groove**) berbasis browser dengan **Rust Core (WASM & PyO3)** dan **ONNX Runtime Web**.

## Ringkasan Arsitektur v1
- **100% Gratis / Rp 0 Operasional:** Tanpa backend `api/`, tanpa D1/OAuth/payment gating. Seluruh fitur musikal terbuka gratis (dengan batas aman perangkat mobile: maks 8 bar, 1 take, INT8).
- **Static Serverless SPA (`web/`):** Cloudflare Pages (`*.pages.dev`) dengan header COOP/COEP (`web/public/_headers`) untuk multi-thread WASM (`SharedArrayBuffer`).
- **Distribusi Model:** Hugging Face Hub Public Model Repo (`Jamaludinnnnm/chordacraft-models`) + Cache API browser.
- **Pelacakan Training:** PyTorch TensorBoard (`runs/`) + `metrics.jsonl` dicadangkan bersama checkpoint & `audit_out/samples/*.wav` ke Hugging Face Hub Private Repo (`Jamaludinnnnm/chordacraft-checkpoints`).
- **Penyimpanan Proyek:** 100% lokal via `IndexedDB` + Export/Import `.json`.
- **Single Source of Truth:** `shared/vocab.json` (REMI+ murni tanpa BPE) di-embed ke `crates/chordacraft-core`.

## Status Tahap
- **Tahap O1.5 (Setup Windows, Cleanup, & Push Perdana Kaggle):** Slug permanen `johndoee32/chordacraft-cpu-prep` & `johndoee32/chordacraft-gpu-train` siap untuk pengikatan Secret `HF_TOKEN` di Web UI Kaggle sebelum lanjut ke Tahap O2 (Data).

## Atribusi Dataset & Aset Wajib
- **PDMX** (Public Domain MusicXML, Zenodo `14648209`, PD / CC0 + CC BY 4.0, subset `no_license_conflict`)
- **Groove MIDI Dataset (GMD)** (Google Magenta, Gillick et al. 2019, CC BY 4.0)
- **Salamander Grand Piano** by Alexander Holm (CC BY 3.0)
