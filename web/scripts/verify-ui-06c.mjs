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
const fig7Path = path.join(repoRoot, 'docs', 'paper', 'figures', 'fig7_web_studio_ui.png');
const mobileShotPath = process.env.CHORDACRAFT_MOBILE_SHOT || '';

const PORT = 4174;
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
    await new Promise((res) => setTimeout(res, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function main() {
  const exe = findBrowserExecutable();
  const viteBin = path.join(webRoot, 'node_modules', 'vite', 'bin', 'vite.js');
  const proc = spawn(process.execPath, [viteBin, 'preview', '--port', String(PORT), '--strictPort'], {
    cwd: webRoot,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'chordacraft-ui06c-'));
  const consoleErrors = [];
  const pageErrors = [];

  try {
    await waitForServer(`${BASE_URL}/`);
    console.log(`[ui-06c] Preview ready at ${BASE_URL}`);

    const context = await chromium.launchPersistentContext(tmpDir, {
      executablePath: exe,
      headless: true,
      viewport: { width: 1280, height: 800 },
      deviceScaleFactor: 2,
      args: ['--autoplay-policy=no-user-gesture-required'],
    });

    try {
      const page = context.pages()[0] ?? (await context.newPage());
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

      // 1. Desktop 1280x800 Load + Theme & Zero-Slop Verification
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      await page.evaluate(() => document.fonts.ready);

      const styleCheck = await page.evaluate(() => {
        const bg = getComputedStyle(document.body).backgroundColor;
        const text = document.body.innerText;
        const hasSparkle = text.includes('✨');
        const hasHorizontalOverflow = document.documentElement.scrollWidth > window.innerWidth + 2;
        const headerRect = document.querySelector('header')?.getBoundingClientRect();
        const sidebarRect = document.querySelector('aside')?.getBoundingClientRect();
        const mainRect = document.querySelector('main')?.getBoundingClientRect();
        return {
          bg,
          hasSparkle,
          hasHorizontalOverflow,
          headerHeight: headerRect?.height ?? 0,
          sidebarWidth: sidebarRect?.width ?? 0,
          mainWidth: mainRect?.width ?? 0,
          sidebarOverlapMain:
            sidebarRect && mainRect ? sidebarRect.right > mainRect.left + 1 : false,
        };
      });
      console.log('[ui-06c] Desktop layout check:', styleCheck);
      assert.equal(styleCheck.bg, 'rgb(244, 246, 251)', 'Body background must be soft pearl #F4F6FB');
      assert.equal(styleCheck.hasSparkle, false, 'UI must contain zero sparkle glyphs');
      assert.equal(styleCheck.hasHorizontalOverflow, false, 'Desktop must have zero horizontal overflow');
      assert.equal(styleCheck.sidebarOverlapMain, false, 'Sidebar must not overlap main stage');
      assert.ok(styleCheck.headerHeight < 90, `Top dock should be a sleek single row (got ${styleCheck.headerHeight}px)`);

      // 2. Real AI Generation: Harmonia Chords -> Piano (4 bars) + Add Groove (4 bars)
      console.log('[ui-06c] Running real Chords -> Piano generation (4 bars)...');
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
      console.log('[ui-06c] Harmonia generated:', hTel);
      assert.equal(hTel.barsDone, 4);

      console.log('[ui-06c] Running real Add Groove generation (4 bars)...');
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
      console.log('[ui-06c] Groove generated:', gTel);
      assert.equal(gTel.barsDone, 4);

      // Return to Chords -> Piano mode cleanly so screenshot shows flagship Indigo CTA + rich Piano & Drums
      await page.click('[data-testid="mode-chords_to_piano"]');
      await page.waitForTimeout(350);

      // 3. Capture High-Resolution Publication Screenshot for SINTA 2 (`fig7_web_studio_ui.png`)
      fs.mkdirSync(path.dirname(fig7Path), { recursive: true });
      await page.screenshot({ path: fig7Path, fullPage: false });
      console.log(`[ui-06c] Saved crisp 2x Desktop UI screenshot -> ${fig7Path}`);

      // 4. Test Interactive Flows: Play/Pause, Popover Cache, Chord Picker, Advanced Accordion, Project Menu, ID/EN, /credits
      // 4A. Play + Space Pause
      await page.click('[data-testid="play-btn"]');
      await page.waitForTimeout(250);
      await page.keyboard.press('Space');
      await page.waitForTimeout(150);

      // 4B. Popover Engine & Cache
      await page.click('[data-testid="ai-status-pill"]');
      await page.waitForSelector('[data-testid="engine-popover"]');
      const cacheText = await page.textContent('[data-testid="cache-mb"]');
      console.log('[ui-06c] Popover Cache readout:', cacheText?.trim());
      assert.ok(cacheText && cacheText.includes('MB'));
      await page.keyboard.press('Escape');

      // 4C. Chord Picker Popover
      await page.click('[data-testid="chord-tile-0"]');
      await page.waitForSelector('[data-testid="chord-picker-popover"]');
      await page.keyboard.press('Escape');

      // 4D. Advanced Settings Accordion
      await page.click('[data-testid="advanced-accordion-btn"]');
      await page.waitForSelector('text=Panduan Akor');
      await page.click('[data-testid="advanced-accordion-btn"]');

      // 4E. Project & Export Dropdown
      await page.click('[data-testid="project-menu-btn"]');
      await page.waitForSelector('text=.wav');
      await page.keyboard.press('Escape');

      // 4F. Toggle ID -> EN -> ID
      await page.click('[data-testid="lang-toggle"]');
      assert.equal(await page.getAttribute('[data-testid="lang-toggle"]', 'data-lang'), 'en');
      await page.waitForSelector('text=Chords → Piano');
      await page.click('[data-testid="lang-toggle"]');
      assert.equal(await page.getAttribute('[data-testid="lang-toggle"]', 'data-lang'), 'id');
      await page.waitForSelector('text=Buat Piano');

      // 4G. /credits route + Escape close
      await page.click('[data-testid="credits-button"]');
      assert.equal(new URL(page.url()).pathname, '/credits');
      await page.waitForSelector('text=PDMX');
      await page.keyboard.press('Escape');
      assert.equal(new URL(page.url()).pathname, '/');

      // 5. Mobile 390x844 Layout & Responsiveness Check
      await page.setViewportSize({ width: 390, height: 844 });
      await page.reload({ waitUntil: 'networkidle' });
      await page.evaluate(() => window.__CHORDACRAFT_BENCH__.waitReady());
      await page.waitForTimeout(250);

      const mobileCheck = await page.evaluate(() => {
        const overflow = document.documentElement.scrollWidth > window.innerWidth + 2;
        const sidebarVisible = Boolean(document.querySelector('aside'));
        const mainRect = document.querySelector('main')?.getBoundingClientRect();
        return {
          overflow,
          sidebarVisible,
          mainWidth: mainRect?.width ?? 0,
          mainHeight: mainRect?.height ?? 0,
        };
      });
      console.log('[ui-06c] Mobile 390x844 layout check:', mobileCheck);
      assert.equal(mobileCheck.overflow, false, 'Mobile 390x844 must have zero horizontal overflow');
      assert.equal(mobileCheck.sidebarVisible, false, 'Mobile should default sidebar closed to maximize Piano Roll');
      assert.ok(mobileCheck.mainWidth >= 340, 'Mobile Piano Roll must occupy full viewport width');

      if (mobileShotPath) {
        fs.mkdirSync(path.dirname(mobileShotPath), { recursive: true });
        await page.screenshot({ path: mobileShotPath, fullPage: false });
        console.log(`[ui-06c] Saved mobile inspection screenshot -> ${mobileShotPath}`);
      }

      assert.equal(consoleErrors.length, 0, `Console errors detected: ${consoleErrors.join(' | ')}`);
      assert.equal(pageErrors.length, 0, `Page errors detected: ${pageErrors.join(' | ')}`);
      console.log('STAGE06C_VISUAL_AND_E2E_VERIFIED_OK');
    } finally {
      await context.close();
    }
  } finally {
    proc.kill();
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore Windows temp lock
    }
  }
}

main().catch((err) => {
  console.error('[ui-06c] FAILED:', err);
  process.exit(1);
});
