# ChordaCraft Web Studio (`web/`)

Static zero-server web application built with **React 19**, **TypeScript**, **Vite 6**, **Tailwind CSS v4**, **Tone.js**, **ONNX Runtime Web**, and **Rust WebAssembly (`src/wasm/`)**.

## Commands

```bash
npm install
npm run dev          # Local dev server (COOP/COEP headers enabled)
npm run typecheck    # TypeScript check
npm run build        # Production build to dist/ (copies thin ORT glue only)
npm run preview      # Preview production dist/ locally
npm run verify       # Verify WASM exports, tensor contracts & <25 MiB bundle cap
npm run audit:ui     # E2E UI + desktop (1x) & mobile (4x CPU) FPS/memory audit
npm run bench:browser # Full cold/warm CDN + WASM SIMD latency benchmark
```

## Cloudflare Pages Deployment

- **Root directory:** `web`
- **Build command:** `npm run build`
- **Build output directory:** `dist`
- **Node version:** `22` (configured in `web/.nvmrc`)

ONNX model weights (`harmonia-int8.onnx` 27.14 MiB, `harmonia-fp16.onnx` 50.43 MiB, `groove-int8.onnx` 4.01 MiB, `groove-fp16.onnx` 6.66 MiB) and the ORT WebAssembly runtime binary (`ort-wasm-simd-threaded.jsep.wasm` 28.15 MiB) stream directly from Hugging Face Hub (`Jamaludinnnnm/chordacraft-onnx`) with `CORS: *` and are persisted locally via the browser Cache API (`chordacraft-models-v1`; `59.31 MiB` total INT8+ORT cache footprint). In production, `aiWorker.ts` runs single-threaded WASM SIMD (`numThreads = 1`) inside a dedicated Web Worker to avoid Chromium's nested `em-pthread` deadlock. Project saves are stored locally in `IndexedDB`.
