# ChordaCraft Studio — Entry-Level Device Performance & Optimization Audit

**Theme:** Luxury Vintage Vinyl, Mother-of-Pearl & Machined Brass  
**Zero-Feature-Loss Guarantee:** All 4 AI modes (`chords_to_piano`, `continue`, `infill`, `add_groove`), Advanced Settings (`λ`, `temperature`), Auto-Detect Chords, Tone.js audio (Salamander Grand + Warm Synth + 9-lane GM Drum Kit + Metronome), Import/Export (`.mid`, `.wav`, `.json`), IndexedDB autosave, Undo/Redo, keyboard shortcuts (`Space`, `Ctrl+Z`, `Ctrl+Y`, `Delete`, `Esc`), X/Y zoom, bilingual `ID | EN`, Engine/Cache popover (`INT8`/`FP16`), `/credits`, and `window.__CHORDACRAFT_BENCH__` remain 100% functional.  
**Immutable Core Untouched:** Zero changes to `crates/chordacraft-core/`, `web/src/workers/aiWorker.ts`, `web/src/workers/aiClient.ts`, `web/public/*`, `shared/vocab.json`, `shared/split_manifest.json`, `shared/golden/golden_vectors.json`, or `ml/eval/audit_gate.py`.

---

## 1. Bottlenecks Identified & Zero-Loss Optimizations Applied

| # | Bottleneck Found | Optimization Applied | Result |
|---|------------------|----------------------|--------|
| 1 | Eager `Tone.js` + 13 WebAudio synths instantiated synchronously on mount | Dynamic lazy `import('./audio/audioEngine')` + deferred `ensureGraph()` until first audio action (`Play`, note/chord/drum preview, `.wav` export) | Skips `238.50 KiB` (`244.23 kB`, `60.34 KiB` / `61.79 kB` gz) `vendor-tone` + `9.35 KiB` (`9.57 kB`) `audioEngine` at cold boot (`2.90 MiB` boot JS heap on Desktop) |
| 2 | 30-sample Salamander Piano CDN burst (`30` concurrent MP3 fetches & `decodeAudioData` spikes on first Play) | 13 half-octave sparse sampling (`A0..C7`, max ±3 semitone interpolation) | Cuts initial sample fetches & decode spikes by 57% with clean pitch interpolation |
| 3 | `App.tsx` 60 FPS `setBarBeatLabel` loop re-rendering root + all unmemoized panels during playback | Isolated ~24 Hz DOM-ref updater inside memoized `TurntableStage` + `React.memo` on all panels + `useCallback` handlers | **0** React tree re-renders during playback |
| 4 | `PianoRollCanvas` redrawing 88-row grid, hover cell & per-note `ctx.shadowBlur` at 60 FPS during playback & hover | Decoupled GPU `translate3d` playhead div, `useRef` hover cell, DPR capped `<= 2`, batched grid `beginPath()`, crisp 1.5px fill offset replacing `shadowBlur` | **0 Canvas 2D redraws during playback**; **0 React re-renders on hover** |
| 5 | `syncProject` re-scheduling every Tone.js note/drum event whenever mixer sliders moved | Split `applyMixer()` into its own `useEffect([project.mixer])` separate from `useEffect([project.piano, project.drums, loop])` | Dragging volume or toggling `M`/`S` never tears down `Tone.Transport` |
| 6 | Expensive `mix-blend-mode: screen` + CSS `filter: drop-shadow` on animated turntable + SVG `feTurbulence` grain overlay | Removed live `feTurbulence`, removed full-screen 3D grid perspective, replaced `mix-blend-mode: screen` with alpha gradient, removed runtime `filter` on tonearm, moved VU bars to GPU `transform: scaleY()` | Final verified build achieves **60.0 FPS** Desktop (`1×`) & **47.3 FPS** Mobile (`4×` Main-Thread CDP); *pre-optimization baseline JSON was overwritten by the final run and is not archived in-repo* |
| 7 | `DrumGridCanvas` linear `.find()` across `1,152+` nodes and nested `<button><span/></button>` per pad | Pre-indexed `O(1)` `useMemo` `Map<string, DrumHit>` + styled `<button className="drum-pad">` directly | `1,171` total DOM nodes in final build |
| 8 | Monolithic JS bundle | `vite.config.ts` `manualChunks` (`vendor-react`, `vendor-tone`, `vendor-icons`) + `React.lazy` `CreditsModal` | Largest file in `web/dist/` is **`0.377 MiB`** (< 25 MiB Cloudflare Pages limit) |

---

## 2. Measured Production Benchmark (`web/scripts/audit-ui-perf.mjs`)

- **Browser:** Microsoft Edge (Chromium Headless, `deviceScaleFactor: 2`) against production `vite preview` (`COOP: same-origin`, `COEP: credentialless`).
- **Errors & Overflow:** `0` console errors, `0` page errors, `0` horizontal overflow (`mobile_390_4x_cpu_throttled.horizontal_overflow: false` saved in JSON; `1440×900` & `1280×800` asserted during `audit-ui-perf.mjs` execution).
- **Methodological Note:** Pre-optimization baseline runs were overwritten in `docs/web_optimization_audit.json` by the final verified run below, so only the final optimized metrics are persisted in the repository. On Mobile, Chromium CDP `Emulation.setCPUThrottlingRate(4)` throttles the UI Main Thread (genuinely stress-testing UI/Canvas/Tone.js playback FPS); AI inference (`Harmonia` & `Groove`) was measured only on Desktop `1×` (`cdn_cold`) in this script.

| Metric | Desktop `1440×900` (`1×` CPU) | Mobile `390×844` (`4×` Main-Thread CDP) |
|---|---|---|
| Total DOM Nodes | `1,171` | `1,171` |
| Cold Boot JS Heap (Used / Total, `MiB`) | `2.90 MiB` / `5.56 MiB` | `14.19 MiB` / `25.21 MiB` |
| Lazy `vendor-tone` skipped at boot | **Yes** (`0 B` until first audio click) | **Yes** |
| Canvas 2D redraws during playback | **`0`** | **`0`** |
| **Playback FPS (Final Verified Build)** | **`60.0 FPS`** (`16.66 ms` avg, `17.42 ms` p95) | **`47.3 FPS`** (`21.14 ms` avg, `33.70 ms` p95) |
| Harmonia INT8 4-bar (`cdn_cold`) | `TTFT 215 ms` · `38.4 tok/s` (`14,167 ms` session load, `17,525 ms` total) | *(Not measured under Mobile CDP in this run)* |
| Groove INT8 4-bar (`cdn_cold`) | `TTFT 10 ms` · `159.4 tok/s` (`1,402 ms` session load, `2,394 ms` total) | *(Not measured under Mobile CDP in this run)* |
