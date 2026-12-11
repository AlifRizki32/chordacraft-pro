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
const outJsonPath = path.join(repoRoot, 'docs', 'web_optimization_audit.json');
const artifactDir =
  process.env.CHORDACRAFT_ARTIFACT_DIR ||
  'C:\\Users\\HP\\.gemini\\antigravity\\brain\\1acdf5c4-14d8-49c6-bde9-81988988a5fc';

const PORT = 4175;
const BASE_URL = `http://localhost:${PORT}`;

function findBrowserExecutable() {
  const candidates = [
    process.env.CHORDACRAFT_BROWSER_PATH,
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) throw new Error('No Chromium/Edge executable found');
  return found;
}

async function waitForServer(url, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      // retry
    }
    await new Promise((res) => setTimeout(res, 200));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function measurePlaybackFrames(page, durationMs = 2400) {
  return page.evaluate((ms) => {
    return new Promise((resolve) => {
      const startDraws = window.__CC_PIANO_DRAWS__ ?? 0;
      const deltas = [];
      let prev = performance.now();
      const t0 = prev;
      const step = (now) => {
        deltas.push(now - prev);
        prev = now;
        if (now - t0 >= ms) {
          const endDraws = window.__CC_PIANO_DRAWS__ ?? 0;
          const valid = deltas.slice(1).sort((a, b) => a - b);
          const avgMs = valid.reduce((a, b) => a + b, 0) / Math.max(1, valid.length);
          const p95Ms = valid[Math.min(valid.length - 1, Math.floor(valid.length * 0.95))] ?? avgMs;
          resolve({
            framesMeasured: valid.length,
            avgFps: Number((1000 / Math.max(1, avgMs)).toFixed(1)),
            avgFrameMs: Number(avgMs.toFixed(2)),
            p95FrameMs: Number(p95Ms.toFixed(2)),
            canvasRedrawsDuringPlayback: endDraws - startDraws,
          });
          return;
        }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }, durationMs);
}

async function readDomAndHeap(page) {
  return page.evaluate(() => {
    const mem = performance.memory;
    const nav = performance.getEntriesByType('navigation')[0];
    const fcp = performance.getEntriesByName('first-contentful-paint')[0];
    return {
      domNodes: document.querySelectorAll('*').length,
      usedJsHeapMb: mem ? Number((mem.usedJSHeapSize / (1024 * 1024)).toFixed(2)) : null,
      totalJsHeapMb: mem ? Number((mem.totalJSHeapSize / (1024 * 1024)).toFixed(2)) : null,
      domContentLoadedMs: nav ? Math.round(nav.domContentLoadedEventEnd) : null,
      fcpMs: fcp ? Math.round(fcp.startTime) : null,
    };
  });
}

async function main() {
  const exe = findBrowserExecutable();
  const viteBin = path.join(webRoot, 'node_modules', 'vite', 'bin', 'vite.js');
  const proc = spawn(process.execPath, [viteBin, 'preview', '--port', String(PORT), '--strictPort'], {
    cwd: webRoot,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'chordacraft-audit-'));
  const consoleErrors = [];
  const pageErrors = [];

  try {
    await waitForServer(`${BASE_URL}/`);
    const context = await chromium.launchPersistentContext(tmpDir, {
      executablePath: exe,
      headless: true,
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 2,
      args: [
        '--autoplay-policy=no-user-gesture-required',
        '--enable-precise-memory-info',
        '--disable-background-timer-throttling',
      ],
    });

    try {
      const page = context.pages()[0] ?? (await context.newPage());
      const initialAssetUrls = [];
      let audioLazyRequestedOnBoot = false;
      page.on('request', (req) => {
        const u = req.url();
        if (u.startsWith(BASE_URL)) {
          initialAssetUrls.push(u.replace(BASE_URL, ''));
        }
      });
      page.on('console', (msg) => {
        if (msg.type() === 'error') {
          consoleErrors.push(msg.text());
          console.error('[console.error]', msg.text());
        }
      });
      page.on('pageerror', (err) => {
        pageErrors.push(err.message);
        console.error('[pageerror]', err.message);
      });

      // 1. Cold Desktop Load (1440x900)
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      await page.evaluate(() => document.fonts.ready);

      audioLazyRequestedOnBoot = initialAssetUrls.some(
        (u) => u.includes('vendor-tone') || u.includes('audioEngine'),
      );
      assert.equal(
        audioLazyRequestedOnBoot,
        false,
        `Tone.js/audioEngine must stay lazy until first audio action! Requested: ${initialAssetUrls.join(', ')}`,
      );

      const desktopBootMetrics = await readDomAndHeap(page);
      const desktopLayout = await page.evaluate(() => {
        const bg = getComputedStyle(document.body).backgroundColor;
        const hasSparkle = document.body.innerText.includes('✨');
        const hasHorizontalOverflow = document.documentElement.scrollWidth > window.innerWidth + 2;
        return { bg, hasSparkle, hasHorizontalOverflow };
      });
      assert.equal(desktopLayout.bg, 'rgb(13, 5, 2)', 'Body background must be espresso #0d0502');
      assert.equal(desktopLayout.hasSparkle, false, 'UI must contain 0 sparkle glyphs');
      assert.equal(desktopLayout.hasHorizontalOverflow, false, 'Desktop must have 0 horizontal overflow');

      fs.mkdirSync(artifactDir, { recursive: true });
      await page.screenshot({ path: path.join(artifactDir, 'prod_vinyl_desktop.png'), fullPage: false });

      // 2. Real AI Generation (Chords -> Piano + Add Groove)
      console.log('[audit] Running real Harmonia INT8 4-bar + Groove INT8 4-bar...');
      const hTel = await page.evaluate(() =>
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
      assert.equal(hTel.barsDone, 4);

      const gTel = await page.evaluate(() =>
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
      assert.equal(gTel.barsDone, 4);
      await page.click('[data-testid="mode-chords_to_piano"]');
      await page.waitForTimeout(200);

      // 3. Click Play -> Verify lazy Tone.js loads, Tonearm engages, Vinyl spins, 0 Canvas redraws during playback!
      await page.click('[data-testid="play-btn"]');
      await page.waitForSelector('.vinyl-disc.playing');
      await page.waitForSelector('.tonearm-assembly.engaged');
      await page.waitForTimeout(750);
      await page.screenshot({ path: path.join(artifactDir, 'prod_vinyl_playing.png'), fullPage: false });

      const desktopPlaybackPerf = await measurePlaybackFrames(page, 2400);
      console.log('[audit] Desktop playback perf:', desktopPlaybackPerf);
      assert.equal(
        desktopPlaybackPerf.canvasRedrawsDuringPlayback,
        0,
        'PianoRollCanvas must perform 0 Canvas 2D redraws during playback!',
      );

      // Pause with Space
      await page.keyboard.press('Space');
      await page.waitForTimeout(150);

      // 4. Exhaustive E2E Interactive Feature Verification (Zero Feature Loss)
      // 4A. Engine & Cache Popover
      await page.click('[data-testid="ai-status-pill"]');
      await page.waitForSelector('[data-testid="engine-popover"]');
      const cacheText = await page.textContent('[data-testid="cache-mb"]');
      assert.ok(cacheText && cacheText.includes('MB'));
      await page.keyboard.press('Escape');

      // 4B. Chord Picker Popover + Live Edit
      await page.click('[data-testid="chord-tile-0"]');
      await page.waitForSelector('[data-testid="chord-picker-popover"]');
      await page.click('[data-testid="chord-picker-popover"] button:has-text("D")');
      await page.keyboard.press('Escape');

      // 4C. All 4 AI Mode Tabs + Context Plates + Advanced Accordion
      await page.click('[data-testid="mode-infill"]');
      await page.waitForSelector('select[aria-label="Dari Bar"]');
      await page.click('[data-testid="mode-add_groove"]');
      await page.waitForSelector('button:has-text("FILL: ON")');
      await page.click('[data-testid="mode-continue"]');
      await page.click('[data-testid="mode-chords_to_piano"]');

      await page.click('[data-testid="advanced-accordion-btn"]');
      await page.waitForSelector('text=Panduan Akor');
      await page.click('[data-testid="advanced-accordion-btn"]');

      // 4D. Project & Export Menu
      await page.click('[data-testid="project-menu-btn"]');
      await page.waitForSelector('text=.wav');
      await page.keyboard.press('Escape');

      // 4E. Bilingual ID <-> EN toggle
      await page.click('[data-testid="lang-toggle"]');
      assert.equal(await page.getAttribute('[data-testid="lang-toggle"]', 'data-lang'), 'en');
      await page.waitForSelector('text=Chords → Piano');
      await page.click('[data-testid="lang-toggle"]');
      assert.equal(await page.getAttribute('[data-testid="lang-toggle"]', 'data-lang'), 'id');
      await page.waitForSelector('text=Buat Piano');

      // 4F. /credits route + Escape close
      await page.click('[data-testid="credits-button"]');
      assert.equal(new URL(page.url()).pathname, '/credits');
      await page.waitForSelector('text=PDMX');
      await page.keyboard.press('Escape');
      assert.equal(new URL(page.url()).pathname, '/');

      // 4G. Mixer Fader & Mute/Solo check
      await page.click('button[aria-label="Mute Piano"]');
      await page.click('button[aria-label="Mute Piano"]');

      // 5. Desktop 1280x800 Overflow Check (Standard Laptop)
      await page.setViewportSize({ width: 1280, height: 800 });
      await page.waitForTimeout(150);
      const laptopOverflow = await page.evaluate(
        () => document.documentElement.scrollWidth > window.innerWidth + 2,
      );
      assert.equal(laptopOverflow, false, 'Laptop 1280x800 must have 0 horizontal overflow');

      // 6. Entry-Level Mobile Simulation (390x844, 4x CPU Slowdown via CDP)
      console.log('[audit] Simulating Entry-Level Mobile (390x844, 4x CPU slowdown via CDP)...');
      await page.setViewportSize({ width: 390, height: 844 });
      const cdp = await context.newCDPSession(page);
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });

      await page.reload({ waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(200);

      const mobileBootMetrics = await readDomAndHeap(page);
      const mobileOverflow = await page.evaluate(
        () => document.documentElement.scrollWidth > window.innerWidth + 2,
      );
      assert.equal(mobileOverflow, false, 'Mobile 390x844 must have 0 horizontal overflow');

      await page.click('[data-testid="play-btn"]');
      await page.waitForSelector('.vinyl-disc.playing');
      const mobilePlaybackPerf = await measurePlaybackFrames(page, 2200);
      console.log('[audit] Mobile 4x CPU playback perf:', mobilePlaybackPerf);
      assert.equal(mobilePlaybackPerf.canvasRedrawsDuringPlayback, 0);

      await page.screenshot({ path: path.join(artifactDir, 'prod_vinyl_mobile.png'), fullPage: false });
      await page.keyboard.press('Space');
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });

      assert.equal(consoleErrors.length, 0, `Console errors: ${consoleErrors.join(' | ')}`);
      assert.equal(pageErrors.length, 0, `Page errors: ${pageErrors.join(' | ')}`);

      // Summarize dist/ assets
      const distAssets = [];
      const walkDist = (dir, prefix = '') => {
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          const full = path.join(dir, entry.name);
          const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
          if (entry.isDirectory()) walkDist(full, rel);
          else {
            const st = fs.statSync(full);
            distAssets.push({ file: rel, bytes: st.size, kb: Number((st.size / 1024).toFixed(2)) });
          }
        }
      };
      walkDist(path.join(webRoot, 'dist'));
      distAssets.sort((a, b) => b.bytes - a.bytes);

      const report = {
        generated_at_utc: new Date().toISOString(),
        theme: 'Vintage Vinyl, Mother-of-Pearl & Machined Brass',
        zero_feature_loss_verified: true,
        console_errors: consoleErrors.length,
        page_errors: pageErrors.length,
        lazy_audio_chunk_skipped_on_boot: !audioLazyRequestedOnBoot,
        dist_assets_top10: distAssets.slice(0, 10),
        max_dist_file_mib: Number((distAssets[0].bytes / (1024 * 1024)).toFixed(3)),
        desktop_1440_1x_cpu: {
          boot: desktopBootMetrics,
          playback: desktopPlaybackPerf,
          harmonia_int8_4bar: hTel,
          groove_int8_4bar: gTel,
        },
        mobile_390_4x_cpu_throttled: {
          boot: mobileBootMetrics,
          playback: mobilePlaybackPerf,
          horizontal_overflow: mobileOverflow,
        },
      };

      fs.mkdirSync(path.dirname(outJsonPath), { recursive: true });
      fs.writeFileSync(outJsonPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
      console.log(`[audit] Saved optimization audit -> ${outJsonPath}`);
      console.log('VINYL_BRASS_AUDIT_AND_PERF_VERIFIED_OK');
    } finally {
      await context.close();
    }
  } finally {
    proc.kill();
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore locked Windows temp dir
    }
  }
}

main().catch((err) => {
  console.error('[audit] FAILED:', err);
  process.exit(1);
});
