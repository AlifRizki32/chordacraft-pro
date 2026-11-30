import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  Cpu,
  Database,
  Download,
  FileAudio2,
  FileJson,
  FileUp,
  FolderOpen,
  HardDriveDownload,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  Repeat,
  Scale,
  Square,
  Timer,
  Trash2,
} from 'lucide-react';
import { DISPLAY_PITCH_CLASSES, STARTER_PRESETS } from '../data/presets';
import { Lang, TranslationDict } from '../i18n/translations';
import {
  DownloadProgress,
  GenerationTelemetry,
  PrecisionBundle,
  TimeSigStr,
} from '../types/music';

interface TransportBarProps {
  lang: Lang;
  t: TranslationDict;
  sidebarOpen: boolean;
  isPlaying: boolean;
  loop: boolean;
  bpm: number;
  timeSig: TimeSigStr;
  keyRoot: number;
  keyIsMinor: boolean;
  metronomeEnabled: boolean;
  barBeatLabel: string;
  isExportingWav: boolean;
  isGenerating: boolean;
  precision: PrecisionBundle;
  cachedModels: string[];
  cachedBytesTotal: number;
  webGpuAvailable: boolean;
  downloadProgress: DownloadProgress | null;
  telemetry: GenerationTelemetry | null;
  onToggleSidebar: () => void;
  onToggleLang: () => void;
  onOpenCredits: () => void;
  onTogglePlay: () => void;
  onStop: () => void;
  onToggleLoop: () => void;
  onChangeBpm: (bpm: number) => void;
  onChangeTimeSig: (ts: TimeSigStr) => void;
  onChangeKey: (root: number, isMinor: boolean) => void;
  onToggleMetronome: () => void;
  onSelectPreset: (presetId: string) => void;
  onImportMidi: (file: File) => void;
  onExportMidi: () => void;
  onExportWav: () => void;
  onExportJson: () => void;
  onImportJson: (file: File) => void;
  onChangePrecision: (p: PrecisionBundle) => void;
  onPreload: () => void;
  onClearCache: () => void;
}

export const TransportBar: React.FC<TransportBarProps> = ({
  lang,
  t,
  sidebarOpen,
  isPlaying,
  loop,
  bpm,
  timeSig,
  keyRoot,
  keyIsMinor,
  metronomeEnabled,
  barBeatLabel,
  isExportingWav,
  isGenerating,
  precision,
  cachedModels,
  cachedBytesTotal,
  webGpuAvailable,
  downloadProgress,
  telemetry,
  onToggleSidebar,
  onToggleLang,
  onOpenCredits,
  onTogglePlay,
  onStop,
  onToggleLoop,
  onChangeBpm,
  onChangeTimeSig,
  onChangeKey,
  onToggleMetronome,
  onSelectPreset,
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

  // Close popovers on outside click or Escape
  useEffect(() => {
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

  const statusDotClass = isDownloading || isGenerating
    ? 'bg-sky-500 animate-pulse'
    : bundleCached
      ? 'bg-emerald-500'
      : 'bg-indigo-400';

  const loadSourceLabel =
    telemetry?.loadSource === 'cache_hit'
      ? t.loadModeWarm
      : telemetry?.loadSource === 'cdn_cold'
        ? t.loadModeCold
        : telemetry?.loadSource === 'memory_session'
          ? t.loadModeMemory
          : null;

  return (
    <header className="relative z-30 mx-2.5 mt-2.5 shrink-0 sm:mx-3.5">
      <div className="card-3d flex flex-wrap items-center justify-between gap-1.5 rounded-2xl px-2.5 py-2 lg:flex-nowrap">
        {/* LEFT: Sidebar Toggle + Clean 3D Brand + Preset Vibe + Project & Export Dropdown */}
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleSidebar}
            title={sidebarOpen ? t.togglePanelHide : t.togglePanelShow}
            aria-label={sidebarOpen ? t.togglePanelHide : t.togglePanelShow}
            className="btn-3d-soft flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-slate-600"
          >
            {sidebarOpen ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeftOpen className="h-4 w-4" />}
          </button>

          <div className="flex shrink-0 items-center gap-1.5 pr-0.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#5B5CE6] to-[#8B5CF6] shadow-[0_6px_14px_-4px_rgba(91,92,230,0.55),inset_0_1px_0_rgba(255,255,255,0.45)]">
              <svg viewBox="0 0 28 28" className="h-5 w-5" fill="none" aria-hidden="true">
                <rect x="4" y="12" width="4.5" height="11" rx="2.25" fill="#FFFFFF" />
                <rect x="11.75" y="5" width="4.5" height="18" rx="2.25" fill="#FFFFFF" />
                <rect x="19.5" y="9" width="4.5" height="14" rx="2.25" fill="#E0E7FF" />
              </svg>
            </div>
            <span className="whitespace-nowrap text-sm font-extrabold tracking-tight text-slate-800">
              ChordaCraft
            </span>
          </div>

          <select
            aria-label={t.presetVibe}
            defaultValue=""
            onChange={(e) => {
              if (e.target.value) {
                onSelectPreset(e.target.value);
                e.target.value = '';
              }
            }}
            className="btn-3d-soft hidden h-8 w-[124px] shrink-0 cursor-pointer rounded-xl px-2 text-xs font-semibold text-slate-700 focus:border-indigo-400 focus:outline-none sm:block xl:w-[144px]"
          >
            <option value="" disabled>
              {t.presetVibe}
            </option>
            {STARTER_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          {/* Single Project & Export Dropdown */}
          <div className="relative shrink-0" ref={projectMenuRef}>
            <button
              type="button"
              data-testid="project-menu-btn"
              title={t.projectMenu}
              onClick={() => {
                setProjectMenuOpen((o) => !o);
                setEnginePopoverOpen(false);
              }}
              className="btn-3d-soft flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-xl px-2.5 text-xs font-semibold text-slate-700"
            >
              <FolderOpen className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
              <span className="hidden md:inline 2xl:hidden">
                {lang === 'id' ? 'Proyek' : 'Project'}
              </span>
              <span className="hidden 2xl:inline">{t.projectMenu}</span>
              <ChevronDown className={`h-3.5 w-3.5 shrink-0 text-slate-400 transition ${projectMenuOpen ? 'rotate-180' : ''}`} />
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
              <div className="card-3d-popover absolute left-0 top-10 z-50 w-56 p-1.5 text-xs">
                <div className="mb-1 border-b border-slate-200/80 pb-1 sm:hidden">
                  <select
                    aria-label={t.presetVibe}
                    defaultValue=""
                    onChange={(e) => {
                      if (e.target.value) {
                        onSelectPreset(e.target.value);
                        e.target.value = '';
                        setProjectMenuOpen(false);
                      }
                    }}
                    className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs font-semibold text-slate-700"
                  >
                    <option value="" disabled>
                      {t.presetVibe}
                    </option>
                    {STARTER_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    midiFileRef.current?.click();
                    setProjectMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left font-medium text-slate-700 transition hover:bg-indigo-50/80 hover:text-indigo-700"
                >
                  <FileUp className="h-3.5 w-3.5 text-indigo-500" />
                  <span>{t.importMidi}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onExportMidi();
                    setProjectMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left font-medium text-slate-700 transition hover:bg-indigo-50/80 hover:text-indigo-700"
                >
                  <Download className="h-3.5 w-3.5 text-indigo-500" />
                  <span>{t.exportMid}</span>
                </button>
                <button
                  type="button"
                  disabled={isExportingWav}
                  onClick={() => {
                    onExportWav();
                    setProjectMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left font-medium text-slate-700 transition hover:bg-emerald-50/80 hover:text-emerald-700 disabled:opacity-50"
                >
                  {isExportingWav ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-500" />
                  ) : (
                    <FileAudio2 className="h-3.5 w-3.5 text-emerald-500" />
                  )}
                  <span>{isExportingWav ? t.exportWavBusy : t.exportWav}</span>
                </button>

                <div className="my-1 h-px bg-slate-200/75" />

                <button
                  type="button"
                  onClick={() => {
                    onExportJson();
                    setProjectMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left font-medium text-slate-700 transition hover:bg-slate-100"
                >
                  <FileJson className="h-3.5 w-3.5 text-slate-500" />
                  <span>{t.saveJson}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    jsonFileRef.current?.click();
                    setProjectMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left font-medium text-slate-700 transition hover:bg-slate-100"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-slate-500" />
                  <span>{t.loadJson}</span>
                </button>
              </div>
            )}
          </div>
        </div>

        {/* CENTER: 3D Transport Capsule + Interactive Bright Monospace LCD */}
        <div className="clay-inset order-3 flex w-full shrink-0 flex-wrap items-center justify-center gap-1 rounded-2xl px-1.5 py-1 lg:order-2 lg:w-auto lg:flex-nowrap">
          <button
            type="button"
            data-testid="play-btn"
            onClick={onTogglePlay}
            title={`${t.play} / ${t.pause} (Space)`}
            className={`flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-xl px-2.5 text-xs font-bold ${
              isPlaying ? 'btn-3d-drum' : 'btn-3d-sky'
            }`}
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5 fill-current" /> : <Play className="h-3.5 w-3.5 fill-current" />}
            <span>{isPlaying ? t.pause : t.play}</span>
          </button>

          <button
            type="button"
            onClick={onStop}
            title={t.stopTitle}
            className="btn-3d-soft flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-slate-600"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
          </button>

          <button
            type="button"
            onClick={onToggleLoop}
            title={t.loopTitle}
            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl transition ${
              loop ? 'tile-3d-indigo' : 'btn-3d-soft text-slate-500'
            }`}
          >
            <Repeat className="h-3.5 w-3.5" />
          </button>

          {/* Bright Interactive Monospace LCD Capsule */}
          <div className="flex shrink-0 items-center gap-1 rounded-xl border border-slate-200/90 bg-white/95 px-2 py-1 shadow-[inset_0_1px_3px_rgba(15,23,42,0.06)]">
            <span className="font-mono-num min-w-[42px] text-[11px] font-bold text-sky-600">
              {barBeatLabel}
            </span>
            <span className="text-slate-300">|</span>

            <label className="flex items-center gap-0.5 text-[11px] font-semibold text-slate-500">
              <input
                type="number"
                aria-label="BPM"
                min={40}
                max={220}
                value={bpm}
                onChange={(e) => onChangeBpm(Math.max(40, Math.min(220, Number(e.target.value) || 120)))}
                className="font-mono-num w-10 rounded-md bg-slate-100/80 px-1 py-0.5 text-center text-[11px] font-bold text-slate-800 focus:bg-indigo-50 focus:outline-none"
              />
              <span className="text-[9px] font-bold tracking-wide text-slate-400">BPM</span>
            </label>

            <span className="text-slate-300">|</span>

            <select
              aria-label="Time Signature"
              value={timeSig}
              onChange={(e) => onChangeTimeSig(e.target.value as TimeSigStr)}
              className="font-mono-num cursor-pointer rounded-md bg-transparent px-0.5 py-0.5 text-[11px] font-bold text-slate-700 hover:bg-slate-100 focus:outline-none"
            >
              <option value="4/4">4/4</option>
              <option value="3/4">3/4</option>
              <option value="6/8">6/8</option>
            </select>

            <span className="text-slate-300">|</span>

            <select
              aria-label="Song Key"
              value={`${keyRoot}:${keyIsMinor ? 'min' : 'maj'}`}
              onChange={(e) => {
                const [r, q] = e.target.value.split(':');
                onChangeKey(Number(r), q === 'min');
              }}
              className="font-mono-num cursor-pointer rounded-md bg-transparent px-0.5 py-0.5 text-[11px] font-bold text-indigo-700 hover:bg-indigo-50 focus:outline-none"
            >
              {DISPLAY_PITCH_CLASSES.map((pc, idx) => (
                <React.Fragment key={pc}>
                  <option value={`${idx}:maj`}>{pc} Maj</option>
                  <option value={`${idx}:min`}>{pc} Min</option>
                </React.Fragment>
              ))}
            </select>
          </div>

          <button
            type="button"
            onClick={onToggleMetronome}
            title={t.clickLabel}
            className={`flex h-8 shrink-0 items-center justify-center gap-1 whitespace-nowrap rounded-xl px-2 text-xs font-semibold transition ${
              metronomeEnabled ? 'tile-3d-amber' : 'btn-3d-soft text-slate-600'
            }`}
          >
            <Timer className="h-3.5 w-3.5" />
            <span className="hidden 2xl:inline">{t.clickLabel}</span>
          </button>
        </div>

        {/* RIGHT: AI Status Pill (Engine & Cache Popover) + ID|EN Segmented Pill + Credits */}
        <div className="order-2 flex shrink-0 items-center gap-1.5 lg:order-3">
          {/* Sleek AI Offline / Cache Status Pill -> Opens 3D Engine Popover */}
          <div className="relative shrink-0" ref={engineMenuRef}>
            <button
              type="button"
              data-testid="ai-status-pill"
              onClick={() => {
                setEnginePopoverOpen((o) => !o);
                setProjectMenuOpen(false);
              }}
              className="btn-3d-soft flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-[11px] font-semibold text-slate-700"
            >
              <span className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass}`} />
              <span className="max-w-[116px] truncate">{statusText}</span>
              <ChevronDown
                className={`h-3 w-3 shrink-0 text-slate-400 transition ${enginePopoverOpen ? 'rotate-180' : ''}`}
              />
            </button>

            {enginePopoverOpen && (
              <div
                data-testid="engine-popover"
                className="card-3d-popover absolute right-0 top-10 z-50 w-80 p-4 text-xs"
              >
                <div className="mb-3 flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 font-bold text-slate-800">
                      <Cpu className="h-4 w-4 text-indigo-500" />
                      <span>{t.enginePopoverTitle}</span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-slate-500">{t.enginePopoverSub}</p>
                  </div>
                </div>

                {/* Precision Selector */}
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangePrecision('int8')}
                    className={`rounded-xl px-2.5 py-2 text-left transition ${
                      precision === 'int8' ? 'tile-3d-indigo' : 'btn-3d-soft text-slate-600'
                    }`}
                  >
                    <div className="text-xs font-bold">{t.int8Title}</div>
                    <div className="mt-0.5 text-[10px] opacity-80">{t.int8Sub}</div>
                  </button>
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangePrecision('fp16')}
                    className={`rounded-xl px-2.5 py-2 text-left transition ${
                      precision === 'fp16' ? 'tile-3d-indigo' : 'btn-3d-soft text-slate-600'
                    }`}
                  >
                    <div className="text-xs font-bold">{t.fp16Title}</div>
                    <div className="mt-0.5 text-[10px] opacity-80">
                      {webGpuAvailable ? t.fp16WebGpu : t.fp16Wasm}
                    </div>
                  </button>
                </div>

                {/* Cache Storage Bar */}
                <div className="clay-inset mt-3 flex items-center justify-between rounded-xl px-3 py-2 text-[11px]">
                  <span className="flex items-center gap-1.5 font-medium text-slate-600">
                    <Database className="h-3.5 w-3.5 text-emerald-500" />
                    <span>{t.cacheUsedLabel}</span>
                  </span>
                  <span className="font-mono-num font-bold text-emerald-600" data-testid="cache-mb">
                    {cacheMb} MB
                  </span>
                </div>

                {/* Download Progress inside Popover */}
                {downloadProgress && downloadProgress.phase !== 'ready' && (
                  <div className="mt-2.5 rounded-xl bg-indigo-50/75 p-2.5">
                    <div className="mb-1 flex items-center justify-between text-[10px] font-semibold text-indigo-800">
                      <span className="truncate">{t.phases[downloadProgress.phase]}</span>
                      <span className="font-mono-num">{downloadProgress.percent}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-white/90 shadow-inner">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#5B5CE6] to-[#38BDF8] transition-all"
                        style={{ width: `${downloadProgress.percent}%` }}
                      />
                    </div>
                  </div>
                )}

                {/* Actions */}
                <div className="mt-3 flex items-center gap-2">
                  <button
                    type="button"
                    disabled={isGenerating || bundleCached}
                    onClick={onPreload}
                    className="btn-3d-soft flex flex-1 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-[11px] font-bold text-indigo-700 disabled:opacity-50"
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
                    className="btn-3d-soft flex items-center justify-center gap-1 rounded-xl px-2.5 py-2 text-[11px] font-semibold text-rose-600 hover:border-rose-300 disabled:opacity-40"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>{t.clearCacheBtn}</span>
                  </button>
                </div>

                {/* Optional Compact Telemetry Summary tucked neatly inside Popover */}
                {telemetry && (
                  <div className="mt-3 border-t border-slate-200/80 pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between text-[10px] font-bold text-slate-500">
                      <span>{t.telemetryTitle}</span>
                      {loadSourceLabel && (
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-emerald-700">
                          {loadSourceLabel}
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 text-center font-mono-num text-[11px]">
                      <div className="rounded-lg bg-slate-100/90 py-1">
                        <div className="text-[9px] text-slate-500">{t.ttft}</div>
                        <div className="font-bold text-sky-600">{telemetry.ttftMs} ms</div>
                      </div>
                      <div className="rounded-lg bg-slate-100/90 py-1">
                        <div className="text-[9px] text-slate-500">{t.speed}</div>
                        <div className="font-bold text-indigo-600">{telemetry.tokPerSec} t/s</div>
                      </div>
                      <div className="rounded-lg bg-slate-100/90 py-1">
                        <div className="text-[9px] text-slate-500">{t.barsDone}</div>
                        <div className="font-bold text-slate-700">{telemetry.barsDone}</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Segmented ID | EN Pill */}
          <button
            type="button"
            data-testid="lang-toggle"
            data-lang={lang}
            onClick={onToggleLang}
            title="Bahasa Indonesia / English"
            className="clay-inset flex h-8 items-center rounded-full p-0.5 text-[11px] font-bold"
          >
            <span
              className={`rounded-full px-2 py-1 transition ${
                lang === 'id'
                  ? 'bg-white text-indigo-700 shadow-sm'
                  : 'text-slate-500 hover:text-slate-700'
              }`}
            >
              ID
            </span>
            <span
              className={`rounded-full px-2 py-1 transition ${
                lang === 'en'
                  ? 'bg-white text-indigo-700 shadow-sm'
                  : 'text-slate-500 hover:text-slate-700'
              }`}
            >
              EN
            </span>
          </button>

          {/* Credits Button */}
          <button
            type="button"
            data-testid="credits-button"
            onClick={onOpenCredits}
            title={t.creditsFullTitle}
            className="btn-3d-soft flex h-8 items-center gap-1.5 rounded-xl px-2.5 text-xs font-semibold text-slate-700"
          >
            <Scale className="h-3.5 w-3.5 text-indigo-500" />
            <span className="hidden sm:inline">{t.creditsBtn}</span>
          </button>
        </div>
      </div>
    </header>
  );
};
