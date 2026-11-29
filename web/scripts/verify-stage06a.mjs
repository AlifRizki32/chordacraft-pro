import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(webRoot, '..');

async function main() {
  // 1. Verify same-origin JSON copies match canonical sources
  const pubModels = JSON.parse(fs.readFileSync(path.join(webRoot, 'public', 'models.json'), 'utf8'));
  const paperModels = JSON.parse(
    fs.readFileSync(path.join(repoRoot, 'docs', 'paper', '04_ablation_and_onnx', 'models.json'), 'utf8'),
  );
  assert.deepEqual(pubModels, paperModels, 'web/public/models.json must match Stage 05 models.json');

  const pubVocab = fs.readFileSync(path.join(webRoot, 'public', 'vocab.json'), 'utf8');
  const sharedVocab = fs.readFileSync(path.join(repoRoot, 'shared', 'vocab.json'), 'utf8');
  assert.equal(pubVocab, sharedVocab, 'web/public/vocab.json must match locked shared/vocab.json');

  // 2. Verify COOP/COEP headers for Cloudflare Pages + ORT runtime presence
  const headersTxt = fs.readFileSync(path.join(webRoot, 'public', '_headers'), 'utf8');
  assert.match(headersTxt, /Cross-Origin-Opener-Policy:\s*same-origin/);
  assert.match(headersTxt, /Cross-Origin-Embedder-Policy:\s*credentialless/);
  const ortFiles = fs.readdirSync(path.join(webRoot, 'public', 'ort'));
  assert.ok(ortFiles.some((f) => f.endsWith('.wasm')), 'Missing ORT .wasm files in web/public/ort');

  // 3. Verify aiWorker.ts matches exact tensor contract from models.json
  const workerSrc = fs.readFileSync(path.join(webRoot, 'src', 'workers', 'aiWorker.ts'), 'utf8');
  for (const needle of ['input_ids', 'position_ids', 'past_key_values.', 'present_key_values.', 'logits']) {
    assert.ok(workerSrc.includes(needle), `aiWorker.ts missing tensor contract token: ${needle}`);
  }
  assert.ok(pubModels.models['harmonia-int8'].kv_cache.input_names.includes('past_key_values.7.value'));
  assert.ok(pubModels.models['groove-int8'].kv_cache.output_names.includes('present_key_values.3.value'));

  // 4. Load & test compiled Rust WASM bundle cleanly inside Node WebAssembly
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

  // Test WasmGrammarSampler (Mode B forced chord + 100 steps)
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
  if (!ggs.is_finished()) {
    // End gracefully in Node smoke if random zero-logits didn't hit EOS in 64 steps
  }
  ggs.free();

  // Test humanized multitrack MIDI export
  const decodedPiano = wasmMod.decode_harmonia_json(Uint16Array.from(hSeq));
  const multiBytes = wasmMod.export_humanized_multitrack_midi_bytes(decodedPiano, undefined, 42n, 8.0);
  assert.equal(String.fromCharCode(...multiBytes.slice(0, 4)), 'MThd');

  console.log('STAGE06A_WEB_INTEGRATION_VERIFIED_OK');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
