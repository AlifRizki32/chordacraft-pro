import * as ort from 'onnxruntime-web';
import initWasm, {
  WasmGrammarSampler,
  WasmGrooveSampler,
  decode_groove_json,
  decode_harmonia_json,
  detect_chord_from_pitches,
  encode_harmonia_json,
  export_humanized_multitrack_midi_bytes,
  groove_token_to_id,
  harmonia_token_to_id,
  import_piano_midi_json,
} from '../wasm/chordacraft_core';
import { chordEventToTokenString } from '../data/presets';
import {
  DrumPiece,
  GenerateRequest,
  LoadSourceKind,
  ModelArtifactMeta,
  ModelsManifest,
  OrtRuntimeAssetMeta,
  PianoPiece,
  PrecisionBundle,
  WorkerOutboundMessage,
} from '../types/music';

const MODEL_CACHE_NAME = 'chordacraft-models-v1';
const FALLBACK_ORT_JSEP_WASM_URL =
  'https://huggingface.co/Jamaludinnnnm/chordacraft-onnx/resolve/main/ort/ort-wasm-simd-threaded.jsep.wasm';

interface VocabJsonShape {
  tempo_bins: number[];
  harmonia: { tokens: string[] };
  groove: { styles: string[]; tokens: string[] };
}

let wasmReady = false;
let ortWasmBinaryLoaded = false;
let manifest: ModelsManifest | null = null;
let vocabMeta: VocabJsonShape | null = null;
let cachedSessionKey: string | null = null;
let cachedSession: ort.InferenceSession | null = null;
let webGpuSupported = false;
let abortRequested = false;

function post(msg: WorkerOutboundMessage, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    (self as unknown as Worker).postMessage(msg, transfer);
  } else {
    (self as unknown as Worker).postMessage(msg);
  }
}

function quantizeTempoToken(bpm: number, tempoBins: number[]): string {
  let best = tempoBins[0] ?? 120;
  let bestDiff = Math.abs(best - bpm);
  for (const b of tempoBins) {
    const d = Math.abs(b - bpm);
    if (d < bestDiff) {
      bestDiff = d;
      best = b;
    }
  }
  return `Tempo_${best}`;
}

function pitchClassName(root: number): string {
  const pcs = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  return pcs[((root % 12) + 12) % 12] ?? 'C';
}

function buildHarmoniaHeaderTokens(piece: PianoPiece, task: 'Continue' | 'Fim', densityOverride?: number): number[] {
  if (!vocabMeta) throw new Error('Vocab not initialized');
  const h = piece.header;
  const keyStr = `Key_${pitchClassName(h.key_root)}:${h.key_is_minor ? 'min' : 'maj'}`;
  const dens = Math.max(1, Math.min(4, Math.round(densityOverride ?? h.density)));
  const tempoTok = quantizeTempoToken(h.tempo_bpm, vocabMeta.tempo_bins);
  const tsTok = `TimeSig_${h.time_sig_str === '3/4' || h.time_sig_str === '6/8' ? h.time_sig_str : '4/4'}`;

  const names = ['BOS', task === 'Fim' ? 'TASK_FIM' : 'TASK_CONT', keyStr, `Density_${dens}`, tsTok, tempoTok];
  return names.map((name) => {
    const id = harmonia_token_to_id(name);
    if (id === undefined) throw new Error(`Unknown Harmonia header token: ${name}`);
    return id;
  });
}

function buildGrooveHeaderTokens(
  styleIdx: number,
  tempoBpm: number,
  timeSigStr: string,
  hasFill: boolean,
  targetBars: number,
): number[] {
  if (!vocabMeta) throw new Error('Vocab not initialized');
  const styles = vocabMeta.groove.styles;
  const styleName = styles[Math.max(0, Math.min(styles.length - 1, styleIdx))] ?? 'rock';
  const tempoTok = quantizeTempoToken(tempoBpm, vocabMeta.tempo_bins);
  const tsTok = `TimeSig_${timeSigStr === '3/4' || timeSigStr === '6/8' ? timeSigStr : '4/4'}`;
  const modeTok = hasFill ? 'FILL' : 'BEAT';
  const barsN = Math.max(1, Math.min(16, Math.round(targetBars)));
  const names = ['BOS', `Style_${styleName}`, tempoTok, tsTok, modeTok, `Bars_${barsN}`];
  return names.map((name) => {
    const id = groove_token_to_id(name);
    if (id === undefined) throw new Error(`Unknown Groove header token: ${name}`);
    return id;
  });
}

async function detectWebGpu(): Promise<boolean> {
  try {
    const nav = navigator as unknown as { gpu?: { requestAdapter: () => Promise<unknown | null> } };
    if (!nav.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

async function computeSha256Hex(buffer: ArrayBuffer): Promise<string | null> {
  try {
    if (!globalThis.crypto?.subtle) return null;
    const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  } catch {
    return null;
  }
}

async function getCacheSummary(): Promise<{ keys: string[]; bytesTotal: number }> {
  if (!manifest || typeof caches === 'undefined') return { keys: [], bytesTotal: 0 };
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const keys: string[] = [];
    let bytesTotal = 0;
    for (const [k, meta] of Object.entries(manifest.models)) {
      const hit = await cache.match(meta.url);
      if (hit) {
        keys.push(k);
        bytesTotal += Number(hit.headers.get('Content-Length') || meta.size_bytes);
      }
    }
    const ortMeta = manifest.ort_runtime?.jsep_wasm;
    if (ortMeta) {
      const ortHit = await cache.match(ortMeta.url);
      if (ortHit) {
        keys.push('ort-wasm');
        bytesTotal += Number(ortHit.headers.get('Content-Length') || ortMeta.size_bytes);
      }
    }
    return { keys, bytesTotal };
  } catch {
    return { keys: [], bytesTotal: 0 };
  }
}

async function fetchBinaryWithCache(
  assetKey: string,
  meta: { filename: string; url: string; size_bytes: number; sha256?: string },
): Promise<{ bytes: Uint8Array; fromCache: boolean }> {
  const totalBytes = meta.size_bytes;
  post({
    type: 'download-progress',
    progress: {
      modelKey: assetKey,
      filename: meta.filename,
      loadedBytes: 0,
      totalBytes,
      percent: 0,
      phase: 'checking_cache',
    },
  });

  let cache: Cache | null = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const cachedResp = await cache.match(meta.url);
      if (cachedResp) {
        const buf = await cachedResp.arrayBuffer();
        if (!meta.size_bytes || buf.byteLength === meta.size_bytes) {
          post({
            type: 'download-progress',
            progress: {
              modelKey: assetKey,
              filename: meta.filename,
              loadedBytes: buf.byteLength,
              totalBytes: buf.byteLength,
              percent: 100,
              phase: 'ready',
            },
          });
          return { bytes: new Uint8Array(buf), fromCache: true };
        }
        await cache.delete(meta.url);
      }
    } catch {
      cache = null;
    }
  }

  const resp = await fetch(meta.url, { mode: 'cors', credentials: 'omit' });
  if (!resp.ok) {
    throw new Error(`Failed downloading ${meta.filename}: HTTP ${resp.status}`);
  }

  const contentLen = Number(resp.headers.get('Content-Length') || totalBytes);
  const expectedLen = contentLen > 0 ? contentLen : totalBytes;

  let bytes: Uint8Array;
  if (resp.body) {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    let lastEmit = 0;
    while (true) {
      if (abortRequested) {
        await reader.cancel();
        throw new Error('Download aborted by user');
      }
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        received += value.byteLength;
        const now = performance.now();
        if (now - lastEmit > 120 || (expectedLen > 0 && received >= expectedLen)) {
          lastEmit = now;
          post({
            type: 'download-progress',
            progress: {
              modelKey: assetKey,
              filename: meta.filename,
              loadedBytes: received,
              totalBytes: expectedLen || received,
              percent: expectedLen > 0 ? Math.min(99, Math.round((received / expectedLen) * 100)) : 50,
              phase: 'downloading',
            },
          });
        }
      }
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
  }

  post({
    type: 'download-progress',
    progress: {
      modelKey: assetKey,
      filename: meta.filename,
      loadedBytes: bytes.byteLength,
      totalBytes: bytes.byteLength,
      percent: 100,
      phase: 'verifying_sha256',
    },
  });

  const exactArrayBuffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(exactArrayBuffer).set(bytes);

  if (meta.sha256) {
    const sha = await computeSha256Hex(exactArrayBuffer);
    if (sha && sha !== meta.sha256) {
      throw new Error(`SHA-256 mismatch for ${meta.filename}: expected ${meta.sha256}, got ${sha}`);
    }
  }

  if (cache) {
    try {
      await cache.put(
        meta.url,
        new Response(exactArrayBuffer, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Cache quota exceeded — continue in-memory
    }
  }

  return { bytes, fromCache: false };
}

async function ensureProductionOrtWasmBinary(): Promise<boolean> {
  if (import.meta.env.DEV || ortWasmBinaryLoaded) {
    return true;
  }
  const ortMeta: OrtRuntimeAssetMeta = manifest?.ort_runtime?.jsep_wasm ?? {
    filename: 'ort-wasm-simd-threaded.jsep.wasm',
    size_bytes: 29520971,
    size_mb: 28.153,
    sha256: '',
    url: FALLBACK_ORT_JSEP_WASM_URL,
  };
  const { bytes, fromCache } = await fetchBinaryWithCache('ort-wasm', ortMeta);
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  ort.env.wasm.wasmBinary = ab;
  ortWasmBinaryLoaded = true;
  return fromCache;
}

async function getOrCreateSession(modelKey: string): Promise<{
  session: ort.InferenceSession;
  meta: ModelArtifactMeta;
  backend: string;
  loadSource: LoadSourceKind;
  sessionLoadMs: number;
}> {
  if (!manifest) throw new Error('models.json not loaded');
  const meta = manifest.models[modelKey];
  if (!meta) throw new Error(`Unknown model key in models.json: ${modelKey}`);

  const tLoad0 = performance.now();

  if (cachedSession && cachedSessionKey === modelKey) {
    return {
      session: cachedSession,
      meta,
      backend: modelKey.endsWith('fp16') && webGpuSupported ? 'webgpu' : 'wasm-simd',
      loadSource: 'memory_session',
      sessionLoadMs: Math.round(performance.now() - tLoad0),
    };
  }

  if (cachedSession) {
    try {
      await cachedSession.release();
    } catch {
      // ignore
    }
    cachedSession = null;
    cachedSessionKey = null;
  }

  const ortFromCache = await ensureProductionOrtWasmBinary();
  const { bytes: modelBytes, fromCache: modelFromCache } = await fetchBinaryWithCache(modelKey, meta);

  post({
    type: 'download-progress',
    progress: {
      modelKey,
      filename: meta.filename,
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      phase: 'compiling_session',
    },
  });

  const epList: string[] = modelKey.endsWith('fp16') && webGpuSupported ? ['webgpu', 'wasm'] : ['wasm'];
  let session: ort.InferenceSession;
  let usedBackend = 'wasm-simd';
  try {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: epList,
      graphOptimizationLevel: 'all',
    });
    usedBackend = epList[0] === 'webgpu' ? 'webgpu' : 'wasm-simd';
  } catch (err) {
    if (epList[0] === 'webgpu') {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      usedBackend = 'wasm-simd';
    } else {
      throw err;
    }
  }

  cachedSession = session;
  cachedSessionKey = modelKey;
  post({
    type: 'download-progress',
    progress: {
      modelKey,
      filename: meta.filename,
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      phase: 'ready',
    },
  });

  const loadSource: LoadSourceKind = modelFromCache && ortFromCache ? 'cache_hit' : 'cdn_cold';
  return {
    session,
    meta,
    backend: usedBackend,
    loadSource,
    sessionLoadMs: Math.round(performance.now() - tLoad0),
  };
}

function createEmptyKvFeed(numLayers: number, numKvHeads: number, headDim: number): Record<string, ort.Tensor> {
  const feed: Record<string, ort.Tensor> = {};
  for (let i = 0; i < numLayers; i += 1) {
    feed[`past_key_values.${i}.key`] = new ort.Tensor('float32', new Float32Array(0), [1, numKvHeads, 0, headDim]);
    feed[`past_key_values.${i}.value`] = new ort.Tensor('float32', new Float32Array(0), [1, numKvHeads, 0, headDim]);
  }
  return feed;
}

function disposeKvFeed(feed: Record<string, ort.Tensor>): void {
  for (const t of Object.values(feed)) {
    try {
      t.dispose();
    } catch {
      // ignore
    }
  }
}

function makeBigIntRange(start: number, count: number): BigInt64Array {
  const arr = new BigInt64Array(count);
  for (let i = 0; i < count; i += 1) {
    arr[i] = BigInt(start + i);
  }
  return arr;
}

function makeBigIntIds(tokens: number[]): BigInt64Array {
  const arr = new BigInt64Array(tokens.length);
  for (let i = 0; i < tokens.length; i += 1) {
    arr[i] = BigInt(tokens[i]);
  }
  return arr;
}

function trimHarmoniaTailIfIncomplete(seq: number[], prefixLen: number, stopName: 'EOS' | 'EOM'): number[] {
  if (!vocabMeta) return seq;
  const stopId = harmonia_token_to_id(stopName);
  const barId = harmonia_token_to_id('Bar');
  if (stopId === undefined || barId === undefined) return seq;
  const durIds = new Set<number>();
  vocabMeta.harmonia.tokens.forEach((tok, idx) => {
    if (tok.startsWith('Dur_')) durIds.add(idx);
  });
  let cut = seq.length;
  while (cut > prefixLen && !durIds.has(seq[cut - 1]) && seq[cut - 1] !== barId) {
    cut -= 1;
  }
  if (cut > prefixLen && seq[cut - 1] === barId && seq.slice(0, cut - 1).includes(barId)) {
    cut -= 1;
  }
  const out = seq.slice(0, cut);
  if (out[out.length - 1] !== stopId) out.push(stopId);
  return out;
}

function slideWindowAfterHeader(seq: number[], maxCtx: number, barTokenIds: Set<number>): number[] {
  const keepTarget = Math.max(64, maxCtx - 128);
  if (seq.length <= keepTarget) return seq;
  const header = seq.slice(0, 6);
  const tail = seq.slice(seq.length - (keepTarget - 6));
  const firstBar = tail.findIndex((t) => barTokenIds.has(t));
  return firstBar >= 0 ? [...header, ...tail.slice(firstBar)] : [...header, ...tail];
}

async function runHarmoniaGeneration(req: GenerateRequest): Promise<void> {
  const tOverall0 = performance.now();
  const modelKey = req.precision === 'fp16' ? 'harmonia-fp16' : 'harmonia-int8';
  const { session, meta, backend, loadSource, sessionLoadMs } = await getOrCreateSession(modelKey);
  const kv = meta.kv_cache;
  const seed = req.seed ?? Date.now() % 1_000_000;
  const barId = harmonia_token_to_id('Bar')!;
  const eosId = harmonia_token_to_id('EOS')!;
  const eomId = harmonia_token_to_id('EOM')!;
  const tsStr = req.piano.header.time_sig_str === '3/4' || req.piano.header.time_sig_str === '6/8' ? req.piano.header.time_sig_str : '4/4';

  let prefixTokens: number[] = [];
  let samplerTargetBars = req.targetBars;
  let isFim = false;
  const forcedChordBars: Array<{ barIdx: number; chordToken: string }> = [];

  if (req.mode === 'chords_to_piano') {
    const headerPiece: PianoPiece = {
      ...req.piano,
      header: { ...req.piano.header, task: 'Continue', density: req.density },
    };
    prefixTokens = buildHarmoniaHeaderTokens(headerPiece, 'Continue', req.density);
    samplerTargetBars = Math.max(1, Math.min(8, req.targetBars));
    for (let b = 0; b < samplerTargetBars; b += 1) {
      const ch = req.piano.bars[b]?.chords?.[0];
      const tokStr = chordEventToTokenString(ch);
      if (tokStr !== 'Chord_N') {
        forcedChordBars.push({ barIdx: b, chordToken: tokStr });
      }
    }
  } else if (req.mode === 'continue') {
    const basePiece: PianoPiece = {
      header: { ...req.piano.header, task: 'Continue', density: req.density },
      bars: req.piano.bars,
      fim_prefix_bars: [],
      fim_suffix_bars: [],
    };
    const encoded = Array.from(encode_harmonia_json(JSON.stringify(basePiece)));
    if (encoded.length > 0 && encoded[encoded.length - 1] === eosId) encoded.pop();
    prefixTokens = slideWindowAfterHeader(encoded, kv.max_context - 420, new Set([barId]));
    const prefixBars = prefixTokens.filter((t) => t === barId).length;
    samplerTargetBars = prefixBars + Math.max(1, Math.min(8, req.targetBars));
  } else if (req.mode === 'infill') {
    isFim = true;
    const totalBars = req.piano.bars.length;
    const s = Math.max(0, Math.min(totalBars - 1, req.infillStartBar));
    const e = Math.max(s, Math.min(totalBars - 1, req.infillEndBar));
    const midCount = Math.max(1, Math.min(8, e - s + 1));
    samplerTargetBars = midCount;

    const fimPiece: PianoPiece = {
      header: { ...req.piano.header, task: 'Fim', density: req.density },
      bars: [],
      fim_prefix_bars: req.piano.bars.slice(0, s),
      fim_suffix_bars: req.piano.bars.slice(e + 1),
    };
    const encoded = Array.from(encode_harmonia_json(JSON.stringify(fimPiece)));
    if (encoded.length > 0 && encoded[encoded.length - 1] === eomId) encoded.pop();
    prefixTokens = encoded;
    for (let i = 0; i < midCount; i += 1) {
      const ch = req.piano.bars[s + i]?.chords?.[0];
      const tokStr = chordEventToTokenString(ch);
      if (tokStr !== 'Chord_N') {
        forcedChordBars.push({ barIdx: i, chordToken: tokStr });
      }
    }
  } else {
    throw new Error(`Invalid Harmonia mode: ${req.mode}`);
  }

  const sampler = new WasmGrammarSampler(
    samplerTargetBars,
    isFim,
    tsStr,
    8,
    forcedChordBars.length > 0 ? req.chordGuidanceLambda : 0.0,
    req.temperature,
    req.topP,
    req.repetitionPenalty,
    BigInt(seed),
  );
  for (const fc of forcedChordBars) {
    const cid = harmonia_token_to_id(fc.chordToken);
    if (cid !== undefined) sampler.add_forced_chord(fc.barIdx, 0, cid);
  }
  sampler.feed_prefix(Uint16Array.from(prefixTokens));

  const seq = [...prefixTokens];
  let windowSeq = [...prefixTokens];
  const barSet = new Set([barId]);
  const maxNewTokens = Math.max(160, (isFim ? samplerTargetBars : req.targetBars) * 120);

  let kvFeed = createEmptyKvFeed(kv.num_layers, kv.num_kv_heads, kv.head_dim);
  const tInferStart = performance.now();
  let ttftMs = 0;
  let decodeStart = tInferStart;
  let generated = 0;

  try {
    const preIds = new ort.Tensor('int64', makeBigIntIds(windowSeq), [1, windowSeq.length]);
    const prePos = new ort.Tensor('int64', makeBigIntRange(0, windowSeq.length), [1, windowSeq.length]);
    const preOut = await session.run({ input_ids: preIds, position_ids: prePos, ...kvFeed });
    preIds.dispose();
    prePos.dispose();
    disposeKvFeed(kvFeed);

    const preLogitsTensor = preOut.logits;
    const preData = preLogitsTensor.data as Float32Array;
    let lastLogits = preData.slice((windowSeq.length - 1) * kv.vocab_size, windowSeq.length * kv.vocab_size);
    preLogitsTensor.dispose();

    kvFeed = {};
    for (let i = 0; i < kv.num_layers; i += 1) {
      kvFeed[`past_key_values.${i}.key`] = preOut[`present_key_values.${i}.key`];
      kvFeed[`past_key_values.${i}.value`] = preOut[`present_key_values.${i}.value`];
    }

    let nextTok = sampler.step(lastLogits);
    ttftMs = performance.now() - tInferStart;
    decodeStart = performance.now();
    seq.push(nextTok);
    windowSeq.push(nextTok);
    generated = 1;

    while (!sampler.is_finished() && generated < maxNewTokens) {
      if (abortRequested) break;

      if (windowSeq.length >= kv.max_context - 2) {
        windowSeq = slideWindowAfterHeader(windowSeq, kv.max_context, barSet);
        disposeKvFeed(kvFeed);
        const reEmpty = createEmptyKvFeed(kv.num_layers, kv.num_kv_heads, kv.head_dim);
        const rIds = new ort.Tensor('int64', makeBigIntIds(windowSeq), [1, windowSeq.length]);
        const rPos = new ort.Tensor('int64', makeBigIntRange(0, windowSeq.length), [1, windowSeq.length]);
        const rOut = await session.run({ input_ids: rIds, position_ids: rPos, ...reEmpty });
        rIds.dispose();
        rPos.dispose();
        disposeKvFeed(reEmpty);
        const rLogits = rOut.logits;
        const rData = rLogits.data as Float32Array;
        lastLogits = rData.slice((windowSeq.length - 1) * kv.vocab_size, windowSeq.length * kv.vocab_size);
        rLogits.dispose();
        kvFeed = {};
        for (let i = 0; i < kv.num_layers; i += 1) {
          kvFeed[`past_key_values.${i}.key`] = rOut[`present_key_values.${i}.key`];
          kvFeed[`past_key_values.${i}.value`] = rOut[`present_key_values.${i}.value`];
        }
      } else {
        const curPos = windowSeq.length - 1;
        const sIds = new ort.Tensor('int64', makeBigIntIds([nextTok]), [1, 1]);
        const sPos = new ort.Tensor('int64', makeBigIntRange(curPos, 1), [1, 1]);
        const sOut = await session.run({ input_ids: sIds, position_ids: sPos, ...kvFeed });
        sIds.dispose();
        sPos.dispose();
        disposeKvFeed(kvFeed);

        const sLogits = sOut.logits;
        lastLogits = new Float32Array(sLogits.data as Float32Array);
        sLogits.dispose();
        kvFeed = {};
        for (let i = 0; i < kv.num_layers; i += 1) {
          kvFeed[`past_key_values.${i}.key`] = sOut[`present_key_values.${i}.key`];
          kvFeed[`past_key_values.${i}.value`] = sOut[`present_key_values.${i}.value`];
        }
      }

      nextTok = sampler.step(lastLogits);
      seq.push(nextTok);
      windowSeq.push(nextTok);
      generated += 1;

      if (nextTok === barId || generated % 20 === 0) {
        const previewSeq = trimHarmoniaTailIfIncomplete(seq, prefixTokens.length, isFim ? 'EOM' : 'EOS');
        try {
          const decoded = JSON.parse(decode_harmonia_json(Uint16Array.from(previewSeq))) as PianoPiece;
          const fullPreview = buildFinalPianoPiece(req, decoded);
          const elapsed = Math.max(1, performance.now() - decodeStart);
          post({
            type: 'stream-update',
            requestId: req.requestId,
            mode: req.mode,
            piano: fullPreview,
            telemetry: {
              ttftMs: Math.round(ttftMs),
              sessionLoadMs,
              tokensGenerated: generated,
              tokPerSec: Number(((Math.max(0, generated - 1) * 1000) / elapsed).toFixed(1)),
              barsDone: sampler.bars_started(),
              elapsedMs: Math.round(performance.now() - tOverall0),
              backend,
              loadSource,
            },
          });
        } catch {
          // wait for complete triplet
        }
      }
    }

    const finalSeq = sampler.is_finished()
      ? seq
      : trimHarmoniaTailIfIncomplete(seq, prefixTokens.length, isFim ? 'EOM' : 'EOS');
    const decodedFinal = JSON.parse(decode_harmonia_json(Uint16Array.from(finalSeq))) as PianoPiece;
    const finalPiece = buildFinalPianoPiece(req, decodedFinal);
    const decMs = Math.max(1, performance.now() - decodeStart);
    const summary = await getCacheSummary();
    post({
      type: 'complete',
      requestId: req.requestId,
      mode: req.mode,
      piano: finalPiece,
      aborted: abortRequested,
      cachedModels: summary.keys,
      cachedBytesTotal: summary.bytesTotal,
      telemetry: {
        ttftMs: Math.round(ttftMs),
        sessionLoadMs,
        tokensGenerated: generated,
        tokPerSec: Number(((Math.max(0, generated - 1) * 1000) / decMs).toFixed(1)),
        barsDone: sampler.bars_started(),
        elapsedMs: Math.round(performance.now() - tOverall0),
        backend,
        loadSource,
      },
    });
  } finally {
    disposeKvFeed(kvFeed);
    sampler.free();
  }
}

function buildFinalPianoPiece(req: GenerateRequest, decoded: PianoPiece): PianoPiece {
  if (req.mode === 'infill') {
    const s = Math.max(0, Math.min(req.piano.bars.length - 1, req.infillStartBar));
    const e = Math.max(s, Math.min(req.piano.bars.length - 1, req.infillEndBar));
    const pre = req.piano.bars.slice(0, s);
    const suf = req.piano.bars.slice(e + 1);
    const expectedMid = e - s + 1;
    const mid = decoded.bars.slice(0, expectedMid);
    const mergedMid = mid.map((bar, idx) => ({
      chords: bar.chords.length > 0 ? bar.chords : req.piano.bars[s + idx]?.chords ?? [],
      notes: bar.notes,
    }));
    return {
      header: { ...req.piano.header, task: 'Continue', density: req.density },
      bars: [...pre, ...mergedMid, ...suf],
      fim_prefix_bars: [],
      fim_suffix_bars: [],
    };
  }
  return {
    header: { ...req.piano.header, task: 'Continue', density: req.density },
    bars: decoded.bars,
    fim_prefix_bars: [],
    fim_suffix_bars: [],
  };
}

function trimGrooveTailIfIncomplete(seq: number[], prefixLen: number): number[] {
  if (!vocabMeta) return seq;
  const eosId = groove_token_to_id('EOS')!;
  const barId = groove_token_to_id('Bar')!;
  const barFillId = groove_token_to_id('Bar_FILL')!;
  const velIds = new Set<number>();
  vocabMeta.groove.tokens.forEach((tok, idx) => {
    if (tok.startsWith('Vel_')) velIds.add(idx);
  });
  let cut = seq.length;
  while (cut > prefixLen && !velIds.has(seq[cut - 1]) && seq[cut - 1] !== barId && seq[cut - 1] !== barFillId) {
    cut -= 1;
  }
  if (cut > prefixLen && (seq[cut - 1] === barId || seq[cut - 1] === barFillId)) {
    cut -= 1;
  }
  const out = seq.slice(0, cut);
  if (out[out.length - 1] !== eosId) out.push(eosId);
  return out;
}

async function runGrooveGeneration(req: GenerateRequest): Promise<void> {
  const tOverall0 = performance.now();
  const modelKey = req.precision === 'fp16' && manifest?.models['groove-fp16'] ? 'groove-fp16' : 'groove-int8';
  const { session, meta, backend, loadSource, sessionLoadMs } = await getOrCreateSession(modelKey);
  const kv = meta.kv_cache;
  const seed = req.seed ?? Date.now() % 1_000_000;
  const targetBars = Math.max(1, Math.min(16, req.targetBars));
  const fillBar = req.grooveFillBar >= 0 && req.grooveFillBar < targetBars ? req.grooveFillBar : -1;
  const tsStr = req.piano.header.time_sig_str === '3/4' || req.piano.header.time_sig_str === '6/8' ? req.piano.header.time_sig_str : '4/4';

  const headerTokens = buildGrooveHeaderTokens(
    req.grooveStyleIdx,
    req.piano.header.tempo_bpm,
    tsStr,
    fillBar >= 0,
    targetBars,
  );
  const sampler = new WasmGrooveSampler(
    targetBars,
    fillBar,
    tsStr,
    Math.max(0.5, Math.min(1.05, req.temperature)),
    req.topP,
    BigInt(seed),
  );
  sampler.feed_prefix(Uint16Array.from(headerTokens));

  const barId = groove_token_to_id('Bar')!;
  const barFillId = groove_token_to_id('Bar_FILL')!;
  const maxNewTokens = Math.max(160, targetBars * 110);
  const seq = [...headerTokens];

  let kvFeed = createEmptyKvFeed(kv.num_layers, kv.num_kv_heads, kv.head_dim);
  const tInferStart = performance.now();
  let ttftMs = 0;
  let decodeStart = tInferStart;
  let generated = 0;

  try {
    const preIds = new ort.Tensor('int64', makeBigIntIds(seq), [1, seq.length]);
    const prePos = new ort.Tensor('int64', makeBigIntRange(0, seq.length), [1, seq.length]);
    const preOut = await session.run({ input_ids: preIds, position_ids: prePos, ...kvFeed });
    preIds.dispose();
    prePos.dispose();
    disposeKvFeed(kvFeed);

    const preLogits = preOut.logits;
    const preData = preLogits.data as Float32Array;
    let lastLogits = preData.slice((seq.length - 1) * kv.vocab_size, seq.length * kv.vocab_size);
    preLogits.dispose();
    kvFeed = {};
    for (let i = 0; i < kv.num_layers; i += 1) {
      kvFeed[`past_key_values.${i}.key`] = preOut[`present_key_values.${i}.key`];
      kvFeed[`past_key_values.${i}.value`] = preOut[`present_key_values.${i}.value`];
    }

    let nextTok = sampler.step(lastLogits);
    ttftMs = performance.now() - tInferStart;
    decodeStart = performance.now();
    seq.push(nextTok);
    generated = 1;

    while (!sampler.is_finished() && generated < maxNewTokens) {
      if (abortRequested || seq.length >= kv.max_context - 2) break;
      const curPos = seq.length - 1;
      const sIds = new ort.Tensor('int64', makeBigIntIds([nextTok]), [1, 1]);
      const sPos = new ort.Tensor('int64', makeBigIntRange(curPos, 1), [1, 1]);
      const sOut = await session.run({ input_ids: sIds, position_ids: sPos, ...kvFeed });
      sIds.dispose();
      sPos.dispose();
      disposeKvFeed(kvFeed);

      const sLogits = sOut.logits;
      lastLogits = new Float32Array(sLogits.data as Float32Array);
      sLogits.dispose();
      kvFeed = {};
      for (let i = 0; i < kv.num_layers; i += 1) {
        kvFeed[`past_key_values.${i}.key`] = sOut[`present_key_values.${i}.key`];
        kvFeed[`past_key_values.${i}.value`] = sOut[`present_key_values.${i}.value`];
      }

      nextTok = sampler.step(lastLogits);
      seq.push(nextTok);
      generated += 1;

      if (nextTok === barId || nextTok === barFillId || generated % 24 === 0) {
        const previewSeq = trimGrooveTailIfIncomplete(seq, headerTokens.length);
        try {
          const drums = JSON.parse(decode_groove_json(Uint16Array.from(previewSeq))) as DrumPiece;
          const elapsed = Math.max(1, performance.now() - decodeStart);
          post({
            type: 'stream-update',
            requestId: req.requestId,
            mode: req.mode,
            drums,
            telemetry: {
              ttftMs: Math.round(ttftMs),
              sessionLoadMs,
              tokensGenerated: generated,
              tokPerSec: Number(((Math.max(0, generated - 1) * 1000) / elapsed).toFixed(1)),
              barsDone: sampler.bars_started(),
              elapsedMs: Math.round(performance.now() - tOverall0),
              backend,
              loadSource,
            },
          });
        } catch {
          // wait for complete hit
        }
      }
    }

    const finalSeq = sampler.is_finished() ? seq : trimGrooveTailIfIncomplete(seq, headerTokens.length);
    const drumsFinal = JSON.parse(decode_groove_json(Uint16Array.from(finalSeq))) as DrumPiece;
    const decMs = Math.max(1, performance.now() - decodeStart);
    const summary = await getCacheSummary();
    post({
      type: 'complete',
      requestId: req.requestId,
      mode: req.mode,
      drums: drumsFinal,
      aborted: abortRequested,
      cachedModels: summary.keys,
      cachedBytesTotal: summary.bytesTotal,
      telemetry: {
        ttftMs: Math.round(ttftMs),
        sessionLoadMs,
        tokensGenerated: generated,
        tokPerSec: Number(((Math.max(0, generated - 1) * 1000) / decMs).toFixed(1)),
        barsDone: sampler.bars_started(),
        elapsedMs: Math.round(performance.now() - tOverall0),
        backend,
        loadSource,
      },
    });
  } finally {
    disposeKvFeed(kvFeed);
    sampler.free();
  }
}

async function ensureInitialized(): Promise<void> {
  if (!wasmReady) {
    await initWasm();
    wasmReady = true;
  }
  if (!manifest) {
    const mResp = await fetch('/models.json');
    if (!mResp.ok) throw new Error(`Failed loading /models.json: HTTP ${mResp.status}`);
    manifest = (await mResp.json()) as ModelsManifest;
  }
  if (!vocabMeta) {
    const vResp = await fetch('/vocab.json');
    if (!vResp.ok) throw new Error(`Failed loading /vocab.json: HTTP ${vResp.status}`);
    vocabMeta = (await vResp.json()) as VocabJsonShape;
  }

  if (import.meta.env.DEV) {
    ort.env.wasm.wasmPaths = new URL('/ort/', self.location.origin).href;
  } else {
    const jsepWasmUrl = manifest.ort_runtime?.jsep_wasm?.url ?? FALLBACK_ORT_JSEP_WASM_URL;
    ort.env.wasm.wasmPaths = {
      mjs: new URL('/ort/ort-wasm-simd-threaded.jsep.mjs', self.location.origin).href,
      wasm: jsepWasmUrl,
    } as unknown as string;
  }

  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = 1;
  webGpuSupported = await detectWebGpu();
}

self.addEventListener('message', async (event: MessageEvent) => {
  const data = event.data as Record<string, unknown>;
  const type = String(data.type ?? '');

  try {
    if (type === 'init') {
      await ensureInitialized();
      const summary = await getCacheSummary();
      post({
        type: 'ready',
        crossOriginIsolated: Boolean(self.crossOriginIsolated),
        wasmThreads: ort.env.wasm.numThreads ?? 1,
        webGpuAvailable: webGpuSupported,
        cachedModels: summary.keys,
        cachedBytesTotal: summary.bytesTotal,
        styles: vocabMeta?.groove.styles ?? [],
      });
      return;
    }

    if (type === 'cancel') {
      abortRequested = true;
      return;
    }

    if (type === 'clear-cache') {
      if (cachedSession) {
        await cachedSession.release().catch(() => {});
        cachedSession = null;
        cachedSessionKey = null;
      }
      ortWasmBinaryLoaded = false;
      ort.env.wasm.wasmBinary = undefined;
      if (typeof caches !== 'undefined') {
        await caches.delete(MODEL_CACHE_NAME);
      }
      const summary = await getCacheSummary();
      post({ type: 'cache-cleared', cachedModels: summary.keys, cachedBytesTotal: summary.bytesTotal });
      return;
    }

    if (type === 'preload') {
      await ensureInitialized();
      abortRequested = false;
      await ensureProductionOrtWasmBinary();
      const precision = (data.precision as PrecisionBundle) ?? 'int8';
      const keys = precision === 'fp16' ? ['harmonia-fp16', 'groove-int8'] : ['harmonia-int8', 'groove-int8'];
      for (const k of keys) {
        if (manifest?.models[k]) {
          await fetchBinaryWithCache(k, manifest.models[k]);
        }
      }
      const rpcId = String(data.rpcId ?? '');
      const summary = await getCacheSummary();
      self.postMessage({ type: 'rpc-ok', rpcId, result: summary });
      return;
    }

    if (type === 'generate') {
      await ensureInitialized();
      abortRequested = false;
      const req = data.request as GenerateRequest;
      if (req.mode === 'add_groove') {
        await runGrooveGeneration(req);
      } else {
        await runHarmoniaGeneration(req);
      }
      return;
    }

    if (type === 'detect-chords') {
      await ensureInitialized();
      const rpcId = String(data.rpcId);
      const bars = data.bars as Array<{ pitches: number[]; weights: number[] }>;
      const tokens = bars.map((b) =>
        b.pitches.length > 0 ? detect_chord_from_pitches(Uint8Array.from(b.pitches), Float32Array.from(b.weights)) ?? 'Chord_N' : 'Chord_N',
      );
      self.postMessage({ type: 'rpc-ok', rpcId, result: tokens });
      return;
    }

    if (type === 'export-midi') {
      await ensureInitialized();
      const rpcId = String(data.rpcId);
      const pianoJson = data.piano ? JSON.stringify(data.piano) : undefined;
      const drumsJson = data.drums ? JSON.stringify(data.drums) : undefined;
      const bytes = export_humanized_multitrack_midi_bytes(pianoJson, drumsJson, BigInt(Number(data.seed ?? 42)), 8.0);
      const copy = bytes.slice();
      self.postMessage({ type: 'rpc-ok', rpcId, result: copy.buffer }, { transfer: [copy.buffer] });
      return;
    }

    if (type === 'import-midi') {
      await ensureInitialized();
      const rpcId = String(data.rpcId);
      const bytes = new Uint8Array(data.buffer as ArrayBuffer);
      const pieceJson = import_piano_midi_json(bytes);
      self.postMessage({ type: 'rpc-ok', rpcId, result: JSON.parse(pieceJson) });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const requestId = (data.request as GenerateRequest | undefined)?.requestId;
    const rpcId = data.rpcId ? String(data.rpcId) : undefined;
    if (rpcId) {
      self.postMessage({ type: 'rpc-err', rpcId, message });
    } else {
      post({ type: 'error', requestId, message });
    }
  }
});
