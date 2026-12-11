import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(webRoot, '..');
const MAX_CF_PAGES_BYTES = 25 * 1024 * 1024; // Strict 25 MiB Cloudflare Pages per-file limit

function listFilesRecursive(dirPath, prefix = '') {
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });
  const results = [];
  for (const entry of entries) {
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      results.push(...listFilesRecursive(full, rel));
    } else if (entry.isFile()) {
      results.push({ rel, bytes: fs.statSync(full).size });
    }
  }
  return results;
}

async function main() {
  // 1. Verify same-origin JSON copies match canonical sources
  const pubModels = JSON.parse(fs.readFileSync(path.join(webRoot, 'public', 'models.json'), 'utf8'));
  const paperModels = JSON.parse(
    fs.readFileSync(path.join(repoRoot, 'docs', 'paper', '04_ablation_and_onnx', 'models.json'), 'utf8'),
  );
  assert.deepEqual(pubModels, paperModels, 'web/public/models.json must match Stage 05/06B models.json');
  assert.ok(
    pubModels.ort_runtime?.jsep_wasm?.url?.startsWith(
      'https://huggingface.co/Jamaludinnnnm/chordacraft-onnx/resolve/main/ort/',
    ),
    'models.json must include Hugging Face CDN ort_runtime.jsep_wasm.url',
  );

  const pubVocab = fs.readFileSync(path.join(webRoot, 'public', 'vocab.json'), 'utf8');
  const sharedVocab = fs.readFileSync(path.join(repoRoot, 'shared', 'vocab.json'), 'utf8');
  assert.equal(pubVocab, sharedVocab, 'web/public/vocab.json must match locked shared/vocab.json');

  // 2. Verify COOP/COEP _headers + SPA _redirects + ORT glue-only public/ort
  const headersTxt = fs.readFileSync(path.join(webRoot, 'public', '_headers'), 'utf8');
  assert.match(headersTxt, /Cross-Origin-Opener-Policy:\s*same-origin/);
  assert.match(headersTxt, /Cross-Origin-Embedder-Policy:\s*credentialless/);

  const redirectsTxt = fs.readFileSync(path.join(webRoot, 'public', '_redirects'), 'utf8');
  assert.match(redirectsTxt, /\/\*\s+\/index\.html\s+200/);

  const ortFiles = fs.readdirSync(path.join(webRoot, 'public', 'ort'));
  assert.ok(
    ortFiles.includes('ort-wasm-simd-threaded.jsep.mjs'),
    'Missing ort-wasm-simd-threaded.jsep.mjs in web/public/ort',
  );
  assert.ok(
    !ortFiles.some((f) => f.endsWith('.wasm')),
    'web/public/ort must NOT contain large .wasm binaries (must load from HF CDN in production)',
  );

  // 3. Verify Cloudflare Pages < 25 MiB per-file limit across web/dist/
  const distDir = path.join(webRoot, 'dist');
  assert.ok(fs.existsSync(distDir), 'web/dist/ does not exist — run npm run build before verify');
  const distFiles = listFilesRecursive(distDir).sort((a, b) => b.bytes - a.bytes);
  assert.ok(distFiles.some((f) => f.rel === 'index.html'), 'Missing dist/index.html');
  assert.ok(distFiles.some((f) => f.rel === '_headers'), 'Missing dist/_headers');
  assert.ok(distFiles.some((f) => f.rel === '_redirects'), 'Missing dist/_redirects');
  assert.ok(
    distFiles.some((f) => f.rel === 'ort/ort-wasm-simd-threaded.jsep.mjs'),
    'Missing dist/ort/ort-wasm-simd-threaded.jsep.mjs',
  );

  const largest = distFiles[0];
  console.log('[verify] Top 5 largest files in web/dist/:');
  for (const item of distFiles.slice(0, 5)) {
    console.log(`  - ${item.rel}: ${(item.bytes / (1024 * 1024)).toFixed(3)} MiB (${item.bytes} bytes)`);
  }
  assert.ok(
    largest.bytes < MAX_CF_PAGES_BYTES,
    `Cloudflare Pages 25 MiB limit violated by ${largest.rel} (${largest.bytes} bytes)`,
  );

  // 4. Verify aiWorker.ts matches exact tensor contract from models.json
  const workerSrc = fs.readFileSync(path.join(webRoot, 'src', 'workers', 'aiWorker.ts'), 'utf8');
  for (const needle of ['input_ids', 'position_ids', 'past_key_values.', 'present_key_values.', 'logits']) {
    assert.ok(workerSrc.includes(needle), `aiWorker.ts missing tensor contract token: ${needle}`);
  }
  assert.ok(pubModels.models['harmonia-int8'].kv_cache.input_names.includes('past_key_values.7.value'));
  assert.ok(pubModels.models['groove-int8'].kv_cache.output_names.includes('present_key_values.3.value'));

  // 5. Load & test compiled Rust WASM bundle cleanly inside Node WebAssembly
  const wasmJsPath = path.join(webRoot, 'src', 'wasm', 'chordacraft_core.js');
  const wasmBinPath = path.join(webRoot, 'src', 'wasm', 'chordacraft_core_bg.wasm');
  assert.ok(fs.existsSync(wasmJsPath) && fs.existsSync(wasmBinPath), 'Missing compiled WASM bundle');

  const wasmMod = await import(new URL(`file:///${wasmJsPath.replace(/\\/g, '/')}`).href);
  const wasmBytes = fs.readFileSync(wasmBinPath);
  await wasmMod.default({ module_or_path: wasmBytes });

  assert.equal(wasmMod.harmonia_vocab_size(), 383);
  assert.equal(wasmMod.groove_vocab_size(), 196);

  const cMajId = wasmMod.harmonia_token_to_id('Chord_C:maj');
  assert.ok(typeof cMajId === 'number' && cMajId > 0);

  // Test chord detector
  const det = wasmMod.detect_chord_from_pitches(Uint8Array.from([48, 60, 64, 67]), Float32Array.from([2, 1, 1, 1]));
  assert.equal(det, 'Chord_C:maj');

  // Test WasmGrammarSampler (Mode B forced chord + 80 steps)
  const gs = new wasmMod.WasmGrammarSampler(2, false, '4/4', 8, 1.8, 0.75, 0.9, 1.12, 42n);
  gs.add_forced_chord(0, 0, cMajId);
  gs.add_forced_chord(1, 0, cMajId);
  const hHeader = Uint16Array.from([
    wasmMod.harmonia_token_to_id('BOS'),
    wasmMod.harmonia_token_to_id('TASK_CONT'),
    wasmMod.harmonia_token_to_id('Key_C:maj'),
    wasmMod.harmonia_token_to_id('Density_2'),
    wasmMod.harmonia_token_to_id('TimeSig_4/4'),
    wasmMod.harmonia_token_to_id('Tempo_104'),
  ]);
  gs.feed_prefix(hHeader);
  const hSeq = Array.from(hHeader);
  const zeroH = new Float32Array(383);
  for (let i = 0; i < 80 && !gs.is_finished(); i += 1) {
    zeroH.fill(0);
    hSeq.push(gs.step(zeroH));
  }
  const hMidi = wasmMod.harmonia_tokens_to_humanized_midi_bytes(Uint16Array.from(hSeq), 77n, 8.0);
  assert.equal(String.fromCharCode(...hMidi.slice(0, 4)), 'MThd');
  gs.free();

  // Test WasmGrooveSampler (2 bars + Bar_FILL at bar 1)
  const ggs = new wasmMod.WasmGrooveSampler(2, 1, '4/4', 0.85, 0.9, 99n);
  const gHeader = Uint16Array.from([
    wasmMod.groove_token_to_id('BOS'),
    wasmMod.groove_token_to_id('Style_pop'),
    wasmMod.groove_token_to_id('Tempo_104'),
    wasmMod.groove_token_to_id('TimeSig_4/4'),
    wasmMod.groove_token_to_id('FILL'),
    wasmMod.groove_token_to_id('Bars_2'),
  ]);
  ggs.feed_prefix(gHeader);
  const gSeq = Array.from(gHeader);
  const zeroG = new Float32Array(196);
  for (let i = 0; i < 64 && !ggs.is_finished(); i += 1) {
    zeroG.fill(0);
    gSeq.push(ggs.step(zeroG));
  }
  ggs.free();

  // Test humanized multitrack MIDI export
  const decodedPiano = wasmMod.decode_harmonia_json(Uint16Array.from(hSeq));
  const multiBytes = wasmMod.export_humanized_multitrack_midi_bytes(decodedPiano, undefined, 42n, 8.0);
  assert.equal(String.fromCharCode(...multiBytes.slice(0, 4)), 'MThd');

  // 6. Verify ALL 200/200 golden vectors directly inside compiled Node/WASM
  const goldenPath = path.join(repoRoot, 'shared', 'golden', 'golden_vectors.json');
  const goldenRaw = fs.readFileSync(goldenPath, 'utf8');
  // Preserve 64-bit u64 hash fidelity beyond IEEE-754 MAX_SAFE_INTEGER by quoting integers inside ngram_4bar_hashes arrays
  const goldenSafe = goldenRaw.replace(
    /"ngram_4bar_hashes"\s*:\s*\[([^\]]*)\]/g,
    (_, body) => `"ngram_4bar_hashes":[${body.replace(/\b(\d+)\b/g, '"$1"')}]`,
  );
  const golden = JSON.parse(goldenSafe);
  assert.equal(golden.harmonia.length, 150, 'Expected 150 Harmonia golden vectors');
  assert.equal(golden.groove.length, 50, 'Expected 50 Groove golden vectors');

  for (let i = 0; i < golden.harmonia.length; i += 1) {
    const hv = golden.harmonia[i];
    const enc = wasmMod.encode_harmonia_json(JSON.stringify(hv.piece));
    assert.deepEqual(Array.from(enc), hv.tokens, `WASM Harmonia encode mismatch at idx ${i}`);
    const tr = wasmMod.transpose_tokens(enc, hv.shift, false);
    assert.deepEqual(Array.from(tr), hv.transposed_tokens, `WASM Harmonia transpose mismatch at idx ${i}`);
    const hashes = Array.from(wasmMod.compute_4bar_ngram_hashes(enc), (x) => x.toString());
    assert.deepEqual(hashes, hv.ngram_4bar_hashes, `WASM Harmonia 4-bar u64 hash mismatch at idx ${i}`);
  }
  for (let i = 0; i < golden.groove.length; i += 1) {
    const gv = golden.groove[i];
    const gEnc = wasmMod.encode_groove_json(JSON.stringify(gv.piece));
    assert.deepEqual(Array.from(gEnc), gv.tokens, `WASM Groove encode mismatch at idx ${i}`);
  }
  console.log('[verify] 200/200 golden vectors verified inside Node/WASM (150 Harmonia encode+transpose+u64-hashes + 50 Groove encode)');

  console.log('STAGE06B_WEB_PRODUCTION_VERIFIED_OK');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
