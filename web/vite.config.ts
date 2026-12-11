import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const COOP_COEP_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

function serveOrtRuntimePlugin(): Plugin {
  const ortDistDir = path.resolve(__dirname, 'node_modules/onnxruntime-web/dist');
  const publicOrtDir = path.resolve(__dirname, 'public/ort');

  const ortMiddleware = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? '/';
    const cleanPath = rawUrl.split('?')[0];
    const fileName = path.basename(cleanPath);
    if (!fileName || (!fileName.endsWith('.mjs') && !fileName.endsWith('.wasm'))) {
      next();
      return;
    }

    const candidates = [path.join(ortDistDir, fileName), path.join(publicOrtDir, fileName)];
    const targetFile = candidates.find((p) => fs.existsSync(p) && fs.statSync(p).isFile());
    if (!targetFile) {
      next();
      return;
    }

    res.statusCode = 200;
    res.setHeader(
      'Content-Type',
      fileName.endsWith('.mjs') ? 'application/javascript; charset=utf-8' : 'application/wasm',
    );
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Cache-Control', 'no-cache');
    fs.createReadStream(targetFile).pipe(res);
  };

  return {
    name: 'serve-ort-runtime',
    configureServer(server) {
      server.middlewares.use('/ort', ortMiddleware);
    },
  };
}

export default defineConfig({
  plugins: [serveOrtRuntimePlugin(), react(), tailwindcss()],
  resolve: {
    alias: {
      // Force external-WASM entry (ort.min.mjs) instead of ort.bundle.min.mjs so Vite
      // never bundles the 28.15 MiB (29.52 MB decimal) JSEP .wasm into dist/assets/ (Cloudflare Pages 25 MiB limit).
      'onnxruntime-web': path.resolve(__dirname, 'node_modules/onnxruntime-web/dist/ort.min.mjs'),
    },
  },
  server: {
    headers: COOP_COEP_HEADERS,
    fs: {
      strict: false,
    },
  },
  preview: {
    headers: COOP_COEP_HEADERS,
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
  assetsInclude: ['**/*.wasm'],
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: {
          'vendor-react': ['react', 'react-dom'],
          'vendor-tone': ['tone'],
          'vendor-icons': ['lucide-react'],
        },
      },
    },
  },
});
