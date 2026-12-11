import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, Database, HardDriveDownload, Scale, Trash2 } from 'lucide-react';
import { Lang, TranslationDict } from '../i18n/translations';
import { DownloadProgress, GenerationTelemetry, PrecisionBundle } from '../types/music';

interface TransportBarProps {
  lang: Lang;
  t: TranslationDict;
  isExportingWav: boolean;
  isGenerating: boolean;
  precision: PrecisionBundle;
  cachedModels: string[];
  cachedBytesTotal: number;
  webGpuAvailable: boolean;
  downloadProgress: DownloadProgress | null;
  telemetry: GenerationTelemetry | null;
  onToggleLang: () => void;
  onOpenCredits: () => void;
  onImportMidi: (file: File) => void;
  onExportMidi: () => void;
  onExportWav: () => void;
  onExportJson: () => void;
  onImportJson: (file: File) => void;
  onChangePrecision: (p: PrecisionBundle) => void;
  onPreload: () => void;
  onClearCache: () => void;
}

export const TransportBar: React.FC<TransportBarProps> = React.memo(
  ({
    lang,
    t,
    isExportingWav,
    isGenerating,
    precision,
    cachedModels,
    cachedBytesTotal,
    webGpuAvailable,
    downloadProgress,
    telemetry,
    onToggleLang,
    onOpenCredits,
    onImportMidi,
    onExportMidi,
    onExportWav,
    onExportJson,
    onImportJson,
    onChangePrecision,
    onPreload,
    onClearCache,
  }) => {
    const midiFileRef = useRef<HTMLInputElement>(null);
    const jsonFileRef = useRef<HTMLInputElement>(null);
    const projectMenuRef = useRef<HTMLDivElement>(null);
    const engineMenuRef = useRef<HTMLDivElement>(null);

    const [projectMenuOpen, setProjectMenuOpen] = useState(false);
    const [enginePopoverOpen, setEnginePopoverOpen] = useState(false);

    const harmoniaKey = precision === 'fp16' ? 'harmonia-fp16' : 'harmonia-int8';
    const grooveKey = 'groove-int8';
    const bundleCached = cachedModels.includes(harmoniaKey) && cachedModels.includes(grooveKey);
    const isDownloading = Boolean(downloadProgress && downloadProgress.phase !== 'ready');
    const cacheMb = (cachedBytesTotal / (1024 * 1024)).toFixed(1);

    useEffect(() => {
      if (!projectMenuOpen && !enginePopoverOpen) return;
      const onPointerDown = (e: MouseEvent) => {
        const target = e.target as Node;
        if (projectMenuOpen && projectMenuRef.current && !projectMenuRef.current.contains(target)) {
          setProjectMenuOpen(false);
        }
        if (enginePopoverOpen && engineMenuRef.current && !engineMenuRef.current.contains(target)) {
          setEnginePopoverOpen(false);
        }
      };
      const onKey = (e: KeyboardEvent) => {
        if (e.key === 'Escape') {
          setProjectMenuOpen(false);
          setEnginePopoverOpen(false);
        }
      };
      window.addEventListener('mousedown', onPointerDown);
      window.addEventListener('keydown', onKey);
      return () => {
        window.removeEventListener('mousedown', onPointerDown);
        window.removeEventListener('keydown', onKey);
      };
    }, [projectMenuOpen, enginePopoverOpen]);

    const statusText = isDownloading
      ? `${t.statusDownloading} ${downloadProgress?.percent ?? 0}%`
      : isGenerating
        ? t.statusProcessing
        : bundleCached
          ? t.statusOfflineReady
          : t.statusCdnReady;

    const statusDotClass =
      isDownloading || isGenerating
        ? 'status-dot busy'
        : bundleCached
          ? 'status-dot'
          : 'status-dot idle';

    const loadSourceLabel =
      telemetry?.loadSource === 'cache_hit'
        ? t.loadModeWarm
        : telemetry?.loadSource === 'cdn_cold'
          ? t.loadModeCold
          : telemetry?.loadSource === 'memory_session'
            ? t.loadModeMemory
            : null;

    return (
      <header className="top-header">
        <div className="brand-block">
          <div className="eyebrow">{t.eyebrow}</div>
          <h1 className="hero-title">ChordaCraft Studio</h1>
        </div>

        <div className="header-actions">
          {/* Project & Export Brass Dropdown */}
          <div className="relative" ref={projectMenuRef}>
            <button
              type="button"
              data-testid="project-menu-btn"
              title={t.projectMenu}
              aria-expanded={projectMenuOpen}
              onClick={() => {
                setProjectMenuOpen((o) => !o);
                setEnginePopoverOpen(false);
              }}
              className="pill-dark"
            >
              <span>{t.projectMenu}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-[#d8b56a] transition-transform ${
                  projectMenuOpen ? 'rotate-180' : ''
                }`}
              />
            </button>

            <input
              ref={midiFileRef}
              type="file"
              accept=".mid,.midi"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportMidi(f);
                e.target.value = '';
              }}
            />
            <input
              ref={jsonFileRef}
              type="file"
              accept=".json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportJson(f);
                e.target.value = '';
              }}
            />

            {projectMenuOpen && (
              <div className="brass-popover project-menu" role="menu" aria-label={t.projectMenu}>
                <button
                  type="button"
                  onClick={() => {
                    midiFileRef.current?.click();
                    setProjectMenuOpen(false);
                  }}
                  className="menu-item-btn"
                >
                  <span>{t.importMidi.replace(' (.mid)', '')}</span>
                  <span className="menu-item-ext">.mid</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onExportMidi();
                    setProjectMenuOpen(false);
                  }}
                  className="menu-item-btn"
                >
                  <span>{t.exportMid.replace(' (.mid)', '')}</span>
                  <span className="menu-item-ext">.mid</span>
                </button>
                <button
                  type="button"
                  disabled={isExportingWav}
                  onClick={() => {
                    onExportWav();
                    setProjectMenuOpen(false);
                  }}
                  className="menu-item-btn"
                >
                  <span>{isExportingWav ? t.exportWavBusy : t.exportWav.replace(' (.wav)', '')}</span>
                  <span className="menu-item-ext">.wav</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onExportJson();
                    setProjectMenuOpen(false);
                  }}
                  className="menu-item-btn"
                >
                  <span>{t.saveJson.replace(' (.json)', '')}</span>
                  <span className="menu-item-ext">.json</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    jsonFileRef.current?.click();
                    setProjectMenuOpen(false);
                  }}
                  className="menu-item-btn"
                >
                  <span>{t.loadJson.replace(' (.json)', '')}</span>
                  <span className="menu-item-ext">.json</span>
                </button>
              </div>
            )}
          </div>

          {/* Engine & Local Cache Status Pill -> Brass Popover */}
          <div className="relative" ref={engineMenuRef}>
            <button
              type="button"
              data-testid="ai-status-pill"
              aria-expanded={enginePopoverOpen}
              onClick={() => {
                setEnginePopoverOpen((o) => !o);
                setProjectMenuOpen(false);
              }}
              className="pill-dark"
            >
              <span className={statusDotClass} />
              <span>{statusText}</span>
            </button>

            {enginePopoverOpen && (
              <div
                data-testid="engine-popover"
                role="dialog"
                aria-label={t.enginePopoverTitle}
                className="brass-popover"
              >
                <div className="popover-title">
                  <span>{t.enginePopoverTitle}</span>
                  <button
                    type="button"
                    onClick={() => setEnginePopoverOpen(false)}
                    aria-label={t.closeBtn}
                    className="stepper-btn"
                  >
                    ×
                  </button>
                </div>
                <p className="mb-2.5 text-[11px] font-semibold text-[#3d290c]">{t.enginePopoverSub}</p>

                <div className="pearl-mini-group two-col mb-2.5 px-0">
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangePrecision('int8')}
                    className={`pearl-mini-btn text-left ${precision === 'int8' ? 'active' : ''}`}
                    style={{ padding: '7px 8px' }}
                  >
                    <div className="text-[11px] font-extrabold">{t.int8Title}</div>
                    <div className="text-[9.5px] opacity-80">{t.int8Sub}</div>
                  </button>
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangePrecision('fp16')}
                    className={`pearl-mini-btn text-left ${precision === 'fp16' ? 'active' : ''}`}
                    style={{ padding: '7px 8px' }}
                  >
                    <div className="text-[11px] font-extrabold">{t.fp16Title}</div>
                    <div className="text-[9.5px] opacity-80">
                      {webGpuAvailable ? t.fp16WebGpu : t.fp16Wasm}
                    </div>
                  </button>
                </div>

                <div className="mb-2.5 flex items-center justify-between rounded-md border border-[#5a3d14]/35 bg-[#241706]/10 px-2.5 py-2 font-mono-num text-[11px] font-bold text-[#241806]">
                  <span className="flex items-center gap-1.5">
                    <Database className="h-3.5 w-3.5 text-[#3f2a0d]" />
                    <span>{t.cacheUsedLabel}</span>
                  </span>
                  <span data-testid="cache-mb">{cacheMb} MB</span>
                </div>

                {downloadProgress && downloadProgress.phase !== 'ready' && (
                  <div className="mb-2.5 rounded-md border border-[#4a3312]/35 bg-[#1b1104]/15 p-2">
                    <div className="mb-1 flex items-center justify-between text-[10px] font-bold text-[#241706]">
                      <span className="truncate">{t.phases[downloadProgress.phase]}</span>
                      <span className="font-mono-num">{downloadProgress.percent}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-[#1a1004]/30">
                      <div
                        className="h-full rounded-full bg-[#1f1405] transition-all"
                        style={{ width: `${downloadProgress.percent}%` }}
                      />
                    </div>
                  </div>
                )}

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isGenerating || bundleCached}
                    onClick={onPreload}
                    className="pearl-mini-btn flex flex-1 items-center justify-center gap-1.5 disabled:opacity-50"
                  >
                    <HardDriveDownload className="h-3.5 w-3.5" />
                    <span>{bundleCached ? t.readyOffline : t.downloadAndCache}</span>
                  </button>
                  <button
                    type="button"
                    data-testid="clear-cache-btn"
                    disabled={isGenerating || cachedModels.length === 0}
                    onClick={onClearCache}
                    title={t.clearCacheBtn}
                    className="pearl-mini-btn flex items-center justify-center gap-1 px-2.5 text-[#7f1d1d] disabled:opacity-40"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>{t.clearCacheBtn}</span>
                  </button>
                </div>

                {telemetry && (
                  <div className="mt-3 border-t border-[#4a3312]/25 pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between text-[10px] font-extrabold text-[#3d290c]">
                      <span>{t.telemetryTitle}</span>
                      {loadSourceLabel && (
                        <span className="rounded bg-[#221606]/85 px-1.5 py-0.5 text-[9px] text-[#f5de93]">
                          {loadSourceLabel}
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 text-center font-mono-num text-[10.5px]">
                      <div className="rounded bg-[#221606]/12 py-1">
                        <div className="text-[9px] font-bold opacity-75">{t.ttft}</div>
                        <div className="font-bold text-[#140d03]">{telemetry.ttftMs} ms</div>
                      </div>
                      <div className="rounded bg-[#221606]/12 py-1">
                        <div className="text-[9px] font-bold opacity-75">{t.speed}</div>
                        <div className="font-bold text-[#140d03]">{telemetry.tokPerSec} t/s</div>
                      </div>
                      <div className="rounded bg-[#221606]/12 py-1">
                        <div className="text-[9px] font-bold opacity-75">{t.barsDone}</div>
                        <div className="font-bold text-[#140d03]">{telemetry.barsDone}</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Bilingual Toggle ID | EN */}
          <button
            type="button"
            data-testid="lang-toggle"
            data-lang={lang}
            onClick={onToggleLang}
            title="Bahasa Indonesia / English"
            className="lang-toggle"
          >
            <span className={`lang-btn ${lang === 'id' ? 'active' : ''}`}>ID</span>
            <span className={`lang-btn ${lang === 'en' ? 'active' : ''}`}>EN</span>
          </button>

          {/* Credits Route Button */}
          <button
            type="button"
            data-testid="credits-button"
            onClick={onOpenCredits}
            title={t.creditsFullTitle}
            className="credits-link"
          >
            <Scale className="h-3.5 w-3.5" />
            <span>{t.creditsBtn}</span>
          </button>
        </div>
      </header>
    );
  },
);

TransportBar.displayName = 'TransportBar';
