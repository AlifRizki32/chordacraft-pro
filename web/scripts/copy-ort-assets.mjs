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
const entries = fs.readdirSync(ortDist);
let copied = 0;
for (const name of entries) {
  if (name.endsWith('.wasm') || name.endsWith('.mjs')) {
    fs.copyFileSync(path.join(ortDist, name), path.join(outDir, name));
    copied += 1;
  }
}
console.log(`[copy:ort] Synced ${copied} ORT runtime files -> web/public/ort/`);
