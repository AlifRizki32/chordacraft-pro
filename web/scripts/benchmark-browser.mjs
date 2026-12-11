import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(webRoot, '..');
const outJsonPath = path.join(repoRoot, 'docs', 'paper', '06_web_benchmark', 'browser_benchmark.json');

const PREVIEW_PORT = 4173;
const PREVIEW_URL = `http://localhost:${PREVIEW_PORT}`;

function findBrowserExecutable() {
  const candidates = [
    process.env.CHORDACRAFT_BROWSER_PATH,
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) {
    throw new Error(`No Chromium/Edge executable found. Checked: ${candidates.join(', ')}`);
  }
  return found;
}

async function waitForServer(url, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        return {
          coop: res.headers.get('cross-origin-opener-policy'),
          coep: res.headers.get('cross-origin-embedder-policy'),
        };
      }
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for vite preview at ${url}`);
}

async function readHeapMb(page) {
  return page.evaluate(() => {
    const mem = performance.memory;
    if (!mem) return null;
    return {
      used_js_heap_mb: Number((mem.usedJSHeapSize / (1024 * 1024)).toFixed(2)),
      total_js_heap_mb: Number((mem.totalJSHeapSize / (1024 * 1024)).toFixed(2)),
      js_heap_limit_mb: Number((mem.jsHeapSizeLimit / (1024 * 1024)).toFixed(2)),
    };
  });
}

async function main() {
  const browserExe = findBrowserExecutable();
  console.log(`[bench] Using Chromium engine: ${browserExe}`);

  // Spawn production static server (`vite preview`)
  const viteBin = path.join(webRoot, 'node_modules', 'vite', 'bin', 'vite.js');
  const serverProc = spawn(process.execPath, [viteBin, 'preview', '--port', String(PREVIEW_PORT), '--strictPort'], {
    cwd: webRoot,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const tempUserDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'chordacraft-bench-'));
  const consoleErrors = [];
  const pageErrors = [];

  try {
    const serverHeaders = await waitForServer(`${PREVIEW_URL}/`);
    console.log(`[bench] vite preview ready at ${PREVIEW_URL} (COOP=${serverHeaders.coop}, COEP=${serverHeaders.coep})`);

    const context = await chromium.launchPersistentContext(tempUserDataDir, {
      executablePath: browserExe,
      headless: true,
      viewport: { width: 1280, height: 800 },
      args: ['--enable-precise-memory-info', '--disable-background-timer-throttling'],
    });

    try {
      const page = context.pages()[0] ?? (await context.newPage());
      page.on('console', (msg) => {
        if (msg.type() === 'error') {
          const txt = msg.text();
          consoleErrors.push(txt);
          console.error(`[browser console.error] ${txt}`);
        }
      });
      page.on('pageerror', (err) => {
        pageErrors.push(err.message);
        console.error(`[browser pageerror] ${err.message}`);
      });

      // =========================================================================
      // SCENARIO 1: Desktop Browser (1280x800, 1x CPU, WASM SIMD, Cold CDN -> Warm Cache)
      // =========================================================================
      console.log('[bench] Scenario 1: Desktop Browser (1280x800, 1x CPU, WASM SIMD)...');
      await page.goto(`${PREVIEW_URL}/`, { waitUntil: 'networkidle' });
      const initInfo = await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      console.log('[bench] Worker initialized:', initInfo);
      assert.equal(initInfo.cachedBytesTotal, 0, 'Fresh profile must start with empty Cache API');

      // 1A. Cold Load (HF CDN: ORT WASM 28.15 MiB + Harmonia INT8 27.14 MiB = 55.30 MiB) + 4-Bar Chords -> Piano
      console.log('[bench] 1A. Harmonia INT8 4-bar COLD CDN load + inference...');
      const desktopHarmoniaCold4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'chords_to_piano',
          precision: 'int8',
          targetBars: 4,
          density: 2,
          temperature: 0.75,
          chordGuidanceLambda: 1.8,
          seed: 42,
        }),
      );
      console.log('[bench] 1A result:', desktopHarmoniaCold4);
      assert.equal(desktopHarmoniaCold4.loadSource, 'cdn_cold');
      assert.equal(desktopHarmoniaCold4.barsDone, 4);

      // 1B. Reload page -> Warm Cache API Load + Harmonia INT8 4-Bar
      await page.reload({ waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      console.log('[bench] 1B. Harmonia INT8 4-bar WARM Cache API load + inference...');
      const desktopHarmoniaWarm4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'chords_to_piano',
          precision: 'int8',
          targetBars: 4,
          density: 2,
          temperature: 0.75,
          chordGuidanceLambda: 1.8,
          seed: 42,
        }),
      );
      console.log('[bench] 1B result:', desktopHarmoniaWarm4);
      assert.equal(desktopHarmoniaWarm4.loadSource, 'cache_hit');
      assert.equal(desktopHarmoniaWarm4.barsDone, 4);

      // 1C. Harmonia INT8 8-Bar (In-Memory Session)
      console.log('[bench] 1C. Harmonia INT8 8-bar in-memory inference...');
      const desktopHarmoniaMem8 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'chords_to_piano',
          precision: 'int8',
          targetBars: 8,
          density: 2,
          temperature: 0.75,
          chordGuidanceLambda: 1.8,
          seed: 108,
        }),
      );
      console.log('[bench] 1C result:', desktopHarmoniaMem8);
      assert.equal(desktopHarmoniaMem8.loadSource, 'memory_session');
      assert.equal(desktopHarmoniaMem8.barsDone, 8);

      // 1D. Cold Load Groove INT8 (HF CDN 4.01 MiB) + 4-Bar Add Groove
      console.log('[bench] 1D. Groove INT8 4-bar COLD CDN load + inference...');
      const desktopGrooveCold4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'add_groove',
          precision: 'int8',
          targetBars: 4,
          grooveStyleIdx: 6,
          grooveFillBar: 3,
          temperature: 0.75,
          seed: 77,
        }),
      );
      console.log('[bench] 1D result:', desktopGrooveCold4);
      assert.equal(desktopGrooveCold4.loadSource, 'cdn_cold');
      assert.equal(desktopGrooveCold4.barsDone, 4);

      // 1E. Reload page -> Warm Cache API Load + Groove INT8 4-Bar
      await page.reload({ waitUntil: 'networkidle' });
      const cacheAfterBoth = await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      console.log('[bench] Cache state after Harmonia+Groove+ORT:', cacheAfterBoth);
      assert.ok(cacheAfterBoth.cachedBytesTotal > 55 * 1024 * 1024, 'Cache API must hold ORT + Harmonia + Groove (>55 MiB)');

      console.log('[bench] 1E. Groove INT8 4-bar WARM Cache API load + inference...');
      const desktopGrooveWarm4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'add_groove',
          precision: 'int8',
          targetBars: 4,
          grooveStyleIdx: 6,
          grooveFillBar: 3,
          temperature: 0.75,
          seed: 77,
        }),
      );
      console.log('[bench] 1E result:', desktopGrooveWarm4);
      assert.equal(desktopGrooveWarm4.loadSource, 'cache_hit');
      assert.equal(desktopGrooveWarm4.barsDone, 4);

      // 1F. Groove INT8 8-Bar (In-Memory Session)
      console.log('[bench] 1F. Groove INT8 8-bar in-memory inference...');
      const desktopGrooveMem8 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'add_groove',
          precision: 'int8',
          targetBars: 8,
          grooveStyleIdx: 6,
          grooveFillBar: 7,
          temperature: 0.75,
          seed: 88,
        }),
      );
      console.log('[bench] 1F result:', desktopGrooveMem8);
      assert.equal(desktopGrooveMem8.loadSource, 'memory_session');
      assert.equal(desktopGrooveMem8.barsDone, 8);

      const desktopMemory = await readHeapMb(page);

      // 1G. UI UX Smoke: i18n toggle (ID <-> EN) & /credits route + Escape close
      await page.click('[data-testid="lang-toggle"]');
      const toggledLang = await page.getAttribute('[data-testid="lang-toggle"]', 'data-lang');
      assert.equal(toggledLang, 'en');
      await page.click('[data-testid="credits-button"]');
      assert.equal(new URL(page.url()).pathname, '/credits');
      await page.waitForSelector('text=PDMX');
      await page.keyboard.press('Escape');
      assert.equal(new URL(page.url()).pathname, '/');

      // =========================================================================
      // SCENARIO 2: Mobile Throttled (390x844 viewport, 4x CPU Slowdown via CDP)
      // =========================================================================
      console.log('[bench] Scenario 2: Mobile Throttled (390x844, 4x CPU slowdown via CDP)...');
      await page.setViewportSize({ width: 390, height: 844 });
      const cdp = await context.newCDPSession(page);
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });

      await page.reload({ waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());

      console.log('[bench] 2A. Mobile 4x CPU Harmonia INT8 4-bar WARM load + inference...');
      const mobileHarmoniaWarm4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'chords_to_piano',
          precision: 'int8',
          targetBars: 4,
          density: 2,
          temperature: 0.75,
          chordGuidanceLambda: 1.8,
          seed: 42,
        }),
      );
      console.log('[bench] 2A result:', mobileHarmoniaWarm4);
      assert.equal(mobileHarmoniaWarm4.barsDone, 4);

      console.log('[bench] 2B. Mobile 4x CPU Groove INT8 4-bar WARM load + inference...');
      const mobileGrooveWarm4 = await page.evaluate(() =>
        window.__CHORDACRAFT_BENCH__.runGenerate({
          mode: 'add_groove',
          precision: 'int8',
          targetBars: 4,
          grooveStyleIdx: 6,
          grooveFillBar: 3,
          temperature: 0.75,
          seed: 77,
        }),
      );
      console.log('[bench] 2B result:', mobileGrooveWarm4);
      assert.equal(mobileGrooveWarm4.barsDone, 4);

      const mobileMemory = await readHeapMb(page);
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });

      const userAgent = await page.evaluate(() => navigator.userAgent);
      const hwConcurrency = await page.evaluate(() => navigator.hardwareConcurrency || 0);

      assert.equal(consoleErrors.length, 0, `Expected 0 console errors, got: ${consoleErrors.join(' | ')}`);
      assert.equal(pageErrors.length, 0, `Expected 0 page errors, got: ${pageErrors.join(' | ')}`);

      let maxDistBytes = 0;
      const walkDistMax = (dir) => {
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          const full = path.join(dir, entry.name);
          if (entry.isDirectory()) walkDistMax(full);
          else maxDistBytes = Math.max(maxDistBytes, fs.statSync(full).size);
        }
      };
      walkDistMax(path.join(webRoot, 'dist'));

      const report = {
        benchmark_version: '1.1.0',
        generated_at_utc: new Date().toISOString(),
        environment: {
          ui_theme: 'Vintage Vinyl, Mother-of-Pearl & Machined Brass',
          max_dist_file_mib: Number((maxDistBytes / (1024 * 1024)).toFixed(3)),
          os: `${os.platform()} ${os.release()} (${os.arch()})`,
          cpu_model: os.cpus()[0]?.model ?? 'unknown',
          logical_cores: hwConcurrency || os.cpus().length,
          browser_executable: path.basename(browserExe),
          user_agent: userAgent,
          server: 'vite preview (static dist/ + COOP same-origin + COEP credentialless)',
          coop_header: serverHeaders.coop,
          coep_header: serverHeaders.coep,
          cross_origin_isolated: initInfo.crossOriginIsolated,
          webgpu_available: initInfo.webGpuAvailable,
          wasm_worker_threads: initInfo.wasmThreads,
          cached_bundle_bytes: cacheAfterBoth.cachedBytesTotal,
          cached_bundle_mb: Number((cacheAfterBoth.cachedBytesTotal / (1024 * 1024)).toFixed(2)),
        },
        console_errors_count: consoleErrors.length,
        page_errors_count: pageErrors.length,
        scenarios: {
          desktop_1x_wasm_simd: {
            viewport: '1280x800',
            cpu_throttling_rate: 1,
            memory: desktopMemory,
            harmonia_int8: {
              cold_4bar: {
                session_load_ms: desktopHarmoniaCold4.sessionLoadMs,
                ttft_ms: desktopHarmoniaCold4.ttftMs,
                tok_per_sec: desktopHarmoniaCold4.tokPerSec,
                tokens_generated: desktopHarmoniaCold4.tokensGenerated,
                total_elapsed_ms: desktopHarmoniaCold4.elapsedMs,
                inference_only_ms: Math.max(1, desktopHarmoniaCold4.elapsedMs - desktopHarmoniaCold4.sessionLoadMs),
                load_source: desktopHarmoniaCold4.loadSource,
              },
              warm_4bar: {
                session_load_ms: desktopHarmoniaWarm4.sessionLoadMs,
                ttft_ms: desktopHarmoniaWarm4.ttftMs,
                tok_per_sec: desktopHarmoniaWarm4.tokPerSec,
                tokens_generated: desktopHarmoniaWarm4.tokensGenerated,
                total_elapsed_ms: desktopHarmoniaWarm4.elapsedMs,
                inference_only_ms: Math.max(1, desktopHarmoniaWarm4.elapsedMs - desktopHarmoniaWarm4.sessionLoadMs),
                load_source: desktopHarmoniaWarm4.loadSource,
              },
              memory_8bar: {
                session_load_ms: desktopHarmoniaMem8.sessionLoadMs,
                ttft_ms: desktopHarmoniaMem8.ttftMs,
                tok_per_sec: desktopHarmoniaMem8.tokPerSec,
                tokens_generated: desktopHarmoniaMem8.tokensGenerated,
                total_elapsed_ms: desktopHarmoniaMem8.elapsedMs,
                inference_only_ms: Math.max(1, desktopHarmoniaMem8.elapsedMs - desktopHarmoniaMem8.sessionLoadMs),
                load_source: desktopHarmoniaMem8.loadSource,
              },
            },
            groove_int8: {
              cold_4bar: {
                session_load_ms: desktopGrooveCold4.sessionLoadMs,
                ttft_ms: desktopGrooveCold4.ttftMs,
                tok_per_sec: desktopGrooveCold4.tokPerSec,
                tokens_generated: desktopGrooveCold4.tokensGenerated,
                total_elapsed_ms: desktopGrooveCold4.elapsedMs,
                inference_only_ms: Math.max(1, desktopGrooveCold4.elapsedMs - desktopGrooveCold4.sessionLoadMs),
                load_source: desktopGrooveCold4.loadSource,
              },
              warm_4bar: {
                session_load_ms: desktopGrooveWarm4.sessionLoadMs,
                ttft_ms: desktopGrooveWarm4.ttftMs,
                tok_per_sec: desktopGrooveWarm4.tokPerSec,
                tokens_generated: desktopGrooveWarm4.tokensGenerated,
                total_elapsed_ms: desktopGrooveWarm4.elapsedMs,
                inference_only_ms: Math.max(1, desktopGrooveWarm4.elapsedMs - desktopGrooveWarm4.sessionLoadMs),
                load_source: desktopGrooveWarm4.loadSource,
              },
              memory_8bar: {
                session_load_ms: desktopGrooveMem8.sessionLoadMs,
                ttft_ms: desktopGrooveMem8.ttftMs,
                tok_per_sec: desktopGrooveMem8.tokPerSec,
                tokens_generated: desktopGrooveMem8.tokensGenerated,
                total_elapsed_ms: desktopGrooveMem8.elapsedMs,
                inference_only_ms: Math.max(1, desktopGrooveMem8.elapsedMs - desktopGrooveMem8.sessionLoadMs),
                load_source: desktopGrooveMem8.loadSource,
              },
            },
          },
          mobile_4x_throttled_wasm_simd: {
            viewport: '390x844',
            cpu_throttling_rate: 4,
            memory: mobileMemory,
            harmonia_int8_warm_4bar: {
              session_load_ms: mobileHarmoniaWarm4.sessionLoadMs,
              ttft_ms: mobileHarmoniaWarm4.ttftMs,
              tok_per_sec: mobileHarmoniaWarm4.tokPerSec,
              tokens_generated: mobileHarmoniaWarm4.tokensGenerated,
              total_elapsed_ms: mobileHarmoniaWarm4.elapsedMs,
              inference_only_ms: Math.max(1, mobileHarmoniaWarm4.elapsedMs - mobileHarmoniaWarm4.sessionLoadMs),
              load_source: mobileHarmoniaWarm4.loadSource,
            },
            groove_int8_warm_4bar: {
              session_load_ms: mobileGrooveWarm4.sessionLoadMs,
              ttft_ms: mobileGrooveWarm4.ttftMs,
              tok_per_sec: mobileGrooveWarm4.tokPerSec,
              tokens_generated: mobileGrooveWarm4.tokensGenerated,
              total_elapsed_ms: mobileGrooveWarm4.elapsedMs,
              inference_only_ms: Math.max(1, mobileGrooveWarm4.elapsedMs - mobileGrooveWarm4.sessionLoadMs),
              load_source: mobileGrooveWarm4.loadSource,
            },
          },
        },
      };

      fs.mkdirSync(path.dirname(outJsonPath), { recursive: true });
      fs.writeFileSync(outJsonPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
      console.log(`[bench] Saved benchmark report -> ${outJsonPath}`);
      console.log('BROWSER_BENCHMARK_COMPLETED_0_ERRORS');
    } finally {
      await context.close();
    }
  } finally {
    serverProc.kill();
    try {
      fs.rmSync(tempUserDataDir, { recursive: true, force: true });
    } catch {
      // ignore locked temp cleanup on Windows
    }
  }
}

main().catch((err) => {
  console.error('[bench] FAILED:', err);
  process.exit(1);
});
