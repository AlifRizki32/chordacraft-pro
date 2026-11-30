import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const ortDist = path.join(webRoot, 'node_modules', 'onnxruntime-web', 'dist');
const outDir = path.join(webRoot, 'public', 'ort');

if (!fs.existsSync(ortDist)) {
  console.warn('[copy:ort] node_modules/onnxruntime-web/dist not found yet; skipping.');
  process.exit(0);
}

fs.mkdirSync(outDir, { recursive: true });

// Remove any previously copied large .wasm files from public/ort so production dist/ stays strictly < 25 MiB
for (const existing of fs.readdirSync(outDir)) {
  fs.rmSync(path.join(outDir, existing), { force: true });
}

// Copy ONLY the tiny Emscripten .mjs glue modules (~72 KB total) needed same-origin in production;
// in dev mode Vite serves .wasm directly from node_modules, and in prod .wasm streams from HF CDN + Cache API.
const glueFiles = ['ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.mjs'];
let copied = 0;
for (const name of glueFiles) {
  const src = path.join(ortDist, name);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, path.join(outDir, name));
    copied += 1;
  }
}
console.log(`[copy:ort] Synced ${copied} tiny ORT glue .mjs files -> web/public/ort/ (0 large .wasm in dist)`);
