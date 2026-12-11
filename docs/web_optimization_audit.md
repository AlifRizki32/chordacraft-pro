# ChordaCraft Studio — Entry-Level Device Performance & Optimization Audit

**Theme:** Luxury Vintage Vinyl, Mother-of-Pearl & Machined Brass  
**Zero-Feature-Loss Guarantee:** All 4 AI modes (`chords_to_piano`, `continue`, `infill`, `add_groove`), Advanced Settings (`λ`, `temperature`), Auto-Detect Chords, Tone.js audio (Salamander Grand + Warm Synth + 9-lane GM Drum Kit + Metronome), Import/Export (`.mid`, `.wav`, `.json`), IndexedDB autosave, Undo/Redo, keyboard shortcuts (`Space`, `Ctrl+Z`, `Ctrl+Y`, `Delete`, `Esc`), X/Y zoom, bilingual `ID | EN`, Engine/Cache popover (`INT8`/`FP16`), `/credits`, and `window.__CHORDACRAFT_BENCH__` remain 100% functional.  
**Immutable Core Untouched:** Zero changes to `crates/chordacraft-core/`, `web/src/workers/aiWorker.ts`, `web/src/workers/aiClient.ts`, `web/public/*`, `shared/vocab.json`, `shared/split_manifest.json`, `shared/golden/golden_vectors.json`, or `ml/eval/audit_gate.py`.

---

## 1. Bottlenecks Identified & Zero-Loss Optimizations Applied

| # | Bottleneck Found | Optimization Applied | Result |
|---|------------------|----------------------|--------|
| 1 | Eager `Tone.js` + 13 WebAudio synths instantiated synchronously on mount | Dynamic lazy `import('./audio/audioEngine')` + deferred `ensureGraph()` until first audio action (`Play`, note/chord/drum preview, `.wav` export) | Skips `244.23 kB` (`62.23 kB` gz) `vendor-tone` + `9.57 kB` `audioEngine` at cold boot (`2.90 MB` boot JS heap on Desktop) |
| 2 | 30-sample Salamander Piano CDN burst (`30` concurrent MP3 fetches & `decodeAudioData` spikes on first Play) | 13 half-octave sparse sampling (`A0..C7`, max ±3 semitone interpolation) | Cuts initial sample fetches & decode spikes by 57% with clean pitch interpolation |
| 3 | `App.tsx` 60 FPS `setBarBeatLabel` loop re-rendering root + all unmemoized panels during playback | Isolated ~24 Hz DOM-ref updater inside memoized `TurntableStage` + `React.memo` on all panels + `useCallback` handlers | **0** React tree re-renders during playback |
| 4 | `PianoRollCanvas` redrawing 88-row grid, hover cell & per-note `ctx.shadowBlur` at 60 FPS during playback & hover | Decoupled GPU `translate3d` playhead div, `useRef` hover cell, DPR capped `<= 2`, batched grid `beginPath()`, crisp 1.5px fill offset replacing `shadowBlur` | **0 Canvas 2D redraws during playback**; **0 React re-renders on hover** |
| 5 | `syncProject` re-scheduling every Tone.js note/drum event whenever mixer sliders moved | Split `applyMixer()` into its own `useEffect([project.mixer])` separate from `useEffect([project.piano, project.drums, loop])` | Dragging volume or toggling `M`/`S` never tears down `Tone.Transport` |
| 6 | Expensive `mix-blend-mode: screen` + CSS `filter: drop-shadow` on animated turntable + SVG `feTurbulence` grain overlay | Removed live `feTurbulence`, removed full-screen 3D grid perspective, replaced `mix-blend-mode: screen` with alpha gradient, removed runtime `filter` on tonearm, moved VU bars to GPU `transform: scaleY()` | Desktop playback rose **34.7 → 60.0 FPS**; Mobile `4×` CPU playback rose **17.5 → 47.3 FPS** |
| 7 | `DrumGridCanvas` linear `.find()` across `1,152+` nodes and nested `<button><span/></button>` per pad | Pre-indexed `O(1)` `useMemo` `Map<string, DrumHit>` + styled `<button className="drum-pad">` directly | Eliminated 576+ redundant DOM `<span>` nodes (`1,747 → 1,171` total DOM nodes) |
| 8 | Monolithic JS bundle | `vite.config.ts` `manualChunks` (`vendor-react`, `vendor-tone`, `vendor-icons`) + `React.lazy` `CreditsModal` | Largest file in `web/dist/` is **`0.377 MiB`** (< 25 MiB Cloudflare Pages limit) |

---

## 2. Measured Production Benchmark (`web/scripts/audit-ui-perf.mjs`)

- **Browser:** Microsoft Edge (Chromium Headless, `deviceScaleFactor: 2`) against production `vite preview` (`COOP: same-origin`, `COEP: credentialless`).
- **Errors:** `0` console errors, `0` page errors, `0` horizontal overflow (`1440×900`, `1280×800`, and `390×844`).

| Metric | Desktop `1440×900` (`1×` CPU) | Mobile `390×844` (`4×` CPU Throttled via CDP) |
|---|---|---|
| Total DOM Nodes | `1,171` | `1,171` |
| Cold Boot JS Heap (Used / Total) | `2.90 MB` / `5.56 MB` | `14.19 MB` / `25.21 MB` |
| Lazy `vendor-tone` skipped at boot | **Yes** (`0 B` until first audio click) | **Yes** |
| Canvas 2D redraws during playback | **`0`** | **`0`** |
| Playback FPS (Before Compositor & Sampler Fix) | `34.7 FPS` (`28.80 ms` avg, `32.83 ms` p95) | `17.5 FPS` (`57.06 ms` avg, `250.23 ms` p95) |
| **Playback FPS (Final Optimized Build)** | **`60.0 FPS`** (`16.66 ms` avg, `17.42 ms` p95) | **`47.3 FPS`** (`21.14 ms` avg, `33.70 ms` p95) |
| Harmonia INT8 4-bar (`cdn_cold`) | `TTFT 215 ms` · `38.4 tok/s` | — |
| Groove INT8 4-bar (`cdn_cold`) | `TTFT 10 ms` · `159.4 tok/s` | — |
