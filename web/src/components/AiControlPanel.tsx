import React from 'react';
import {
  Cpu,
  Database,
  Drum,
  HardDriveDownload,
  Info,
  Layers,
  Piano,
  Sparkles,
  Square,
  Trash2,
  Wand2,
} from 'lucide-react';
import { GROOVE_STYLES } from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import {
  AiMode,
  DownloadProgress,
  GenerationTelemetry,
  PrecisionBundle,
} from '../types/music';

interface AiControlPanelProps {
  t: TranslationDict;
  mode: AiMode;
  precision: PrecisionBundle;
  targetBars: number;
  density: number;
  temperature: number;
  chordGuidanceLambda: number;
  infillStartBar: number;
  infillEndBar: number;
  totalBars: number;
  grooveStyleIdx: number;
  grooveFillBar: number;
  isGenerating: boolean;
  cachedModels: string[];
  cachedBytesTotal: number;
  webGpuAvailable: boolean;
  downloadProgress: DownloadProgress | null;
  telemetry: GenerationTelemetry | null;
  errorMsg: string | null;
  onChangeMode: (m: AiMode) => void;
  onChangePrecision: (p: PrecisionBundle) => void;
  onChangeTargetBars: (n: number) => void;
  onChangeDensity: (d: number) => void;
  onChangeTemperature: (t: number) => void;
  onChangeChordGuidance: (l: number) => void;
  onChangeInfillRange: (start: number, end: number) => void;
  onChangeGrooveStyle: (idx: number) => void;
  onChangeGrooveFillBar: (barIdx: number) => void;
  onGenerate: () => void;
  onCancel: () => void;
  onPreload: () => void;
  onClearCache: () => void;
  onAutoDetectChords: () => void;
}

const MODE_ICONS: Record<AiMode, React.ReactNode> = {
  chords_to_piano: <Piano className="h-3.5 w-3.5 shrink-0" />,
  continue: <Sparkles className="h-3.5 w-3.5 shrink-0" />,
  infill: <Layers className="h-3.5 w-3.5 shrink-0" />,
  add_groove: <Drum className="h-3.5 w-3.5 shrink-0" />,
};

const MODE_IDS: AiMode[] = ['chords_to_piano', 'continue', 'infill', 'add_groove'];

export const AiControlPanel: React.FC<AiControlPanelProps> = ({
  t,
  mode,
  precision,
  targetBars,
  density,
  temperature,
  chordGuidanceLambda,
  infillStartBar,
  infillEndBar,
  totalBars,
  grooveStyleIdx,
  grooveFillBar,
  isGenerating,
  cachedModels,
  cachedBytesTotal,
  webGpuAvailable,
  downloadProgress,
  telemetry,
  errorMsg,
  onChangeMode,
  onChangePrecision,
  onChangeTargetBars,
  onChangeDensity,
  onChangeTemperature,
  onChangeChordGuidance,
  onChangeInfillRange,
  onChangeGrooveStyle,
  onChangeGrooveFillBar,
  onGenerate,
  onCancel,
  onPreload,
  onClearCache,
  onAutoDetectChords,
}) => {
  const harmoniaKey = precision === 'fp16' ? 'harmonia-fp16' : 'harmonia-int8';
  const grooveKey = 'groove-int8';
  const bundleCached = cachedModels.includes(harmoniaKey) && cachedModels.includes(grooveKey);
  const cacheMb = (cachedBytesTotal / (1024 * 1024)).toFixed(1);

  const loadSourceLabel =
    telemetry?.loadSource === 'cache_hit'
      ? t.loadModeWarm
      : telemetry?.loadSource === 'cdn_cold'
        ? t.loadModeCold
        : telemetry?.loadSource === 'memory_session'
          ? t.loadModeMemory
          : null;

  return (
    <aside className="flex max-h-[45vh] w-full shrink-0 flex-col gap-2.5 overflow-y-auto border-b border-slate-800 bg-[#111622] p-3 text-xs lg:max-h-none lg:w-[300px] lg:border-r lg:border-b-0">
      {/* Model Precision & Browser Cache API */}
      <div className="rounded-lg border border-slate-800 bg-[#161d2d] p-2.5">
        <div className="mb-2 flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 font-semibold text-slate-200">
            <Cpu className="h-3.5 w-3.5 text-sky-400" />
            <span>{t.runtimeTitle}</span>
          </div>
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
              bundleCached ? 'bg-emerald-500/15 text-emerald-300' : 'bg-slate-700/60 text-slate-300'
            }`}
          >
            {bundleCached ? t.cachedBadge : t.cdnBadge}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={isGenerating}
            onClick={() => onChangePrecision('int8')}
            className={`rounded border px-2 py-1.5 text-left transition ${
              precision === 'int8'
                ? 'border-sky-500 bg-sky-500/15 text-sky-100'
                : 'border-slate-700 bg-[#111622] text-slate-400 hover:border-slate-600'
            }`}
          >
            <div className="font-semibold">{t.int8Title}</div>
            <div className="text-[10px] text-slate-400">{t.int8Sub}</div>
          </button>

          <button
            type="button"
            disabled={isGenerating}
            onClick={() => onChangePrecision('fp16')}
            className={`rounded border px-2 py-1.5 text-left transition ${
              precision === 'fp16'
                ? 'border-indigo-500 bg-indigo-500/15 text-indigo-100'
                : 'border-slate-700 bg-[#111622] text-slate-400 hover:border-slate-600'
            }`}
          >
            <div className="font-semibold">{t.fp16Title}</div>
            <div className="text-[10px] text-slate-400">
              {webGpuAvailable ? t.fp16WebGpu : t.fp16Wasm}
            </div>
          </button>
        </div>

        <div className="mt-2 flex items-center justify-between rounded bg-[#0d121d] px-2 py-1 text-[10px] text-slate-300">
          <span className="flex items-center gap-1 text-slate-400">
            <Database className="h-3 w-3 text-emerald-400" />
            <span>{t.cacheUsedLabel}:</span>
          </span>
          <span className="font-mono-num font-semibold text-emerald-300" data-testid="cache-mb">
            {cacheMb} MB
          </span>
        </div>

        <div className="mt-2 flex items-center gap-1.5">
          <button
            type="button"
            disabled={isGenerating || bundleCached}
            onClick={onPreload}
            className="flex flex-1 items-center justify-center gap-1 rounded border border-slate-700 bg-[#111622] px-2 py-1 text-[11px] text-slate-200 hover:border-sky-500 disabled:opacity-45"
          >
            <HardDriveDownload className="h-3.5 w-3.5 text-sky-400" />
            <span>{bundleCached ? t.readyOffline : t.downloadAndCache}</span>
          </button>
          <button
            type="button"
            data-testid="clear-cache-btn"
            disabled={isGenerating || cachedModels.length === 0}
            onClick={onClearCache}
            title={t.clearCacheTitle}
            className="flex items-center justify-center rounded border border-slate-700 bg-[#111622] p-1 text-slate-400 hover:border-rose-500/60 hover:text-rose-300 disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>

        {downloadProgress && downloadProgress.phase !== 'ready' && (
          <div className="mt-2 rounded bg-[#0d121d] p-2">
            <div className="mb-1 flex items-center justify-between text-[10px]">
              <span className="truncate font-medium text-sky-300">{downloadProgress.filename}</span>
              <span className="font-mono-num text-slate-300">
                {downloadProgress.percent}% · {(downloadProgress.loadedBytes / (1024 * 1024)).toFixed(1)} /{' '}
                {(downloadProgress.totalBytes / (1024 * 1024)).toFixed(1)} MB
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-gradient-to-r from-sky-500 to-indigo-400 transition-all"
                style={{ width: `${downloadProgress.percent}%` }}
              />
            </div>
            <div className="mt-1 text-[10px] text-slate-400">
              {t.phases[downloadProgress.phase]}
            </div>
          </div>
        )}
      </div>

      {/* 4 AI Mode Selector */}
      <div className="rounded-lg border border-slate-800 bg-[#161d2d] p-2.5">
        <div className="mb-2 font-semibold text-slate-200">{t.aiModeHeader}</div>
        <div className="grid grid-cols-2 gap-1.5">
          {MODE_IDS.map((mId) => (
            <button
              key={mId}
              type="button"
              disabled={isGenerating}
              onClick={() => onChangeMode(mId)}
              className={`flex items-center gap-1.5 rounded border px-2 py-1.5 text-left text-[11px] font-medium transition ${
                mode === mId
                  ? mId === 'add_groove'
                    ? 'border-pink-500 bg-pink-500/15 text-pink-200'
                    : mId === 'infill'
                      ? 'border-amber-500 bg-amber-500/15 text-amber-200'
                      : 'border-sky-500 bg-sky-500/15 text-sky-100'
                  : 'border-slate-700 bg-[#111622] text-slate-400 hover:border-slate-600'
              }`}
            >
              {MODE_ICONS[mId]}
              <span className="truncate">{t.modes[mId].label}</span>
            </button>
          ))}
        </div>
        <p className="mt-1.5 text-[11px] leading-snug text-slate-400">
          {t.modes[mode].desc}
        </p>

        {/* Mode-specific Parameters */}
        <div className="mt-3 flex flex-col gap-2.5 border-t border-slate-800 pt-2.5">
          {mode !== 'infill' && (
            <div className="flex items-center justify-between">
              <span className="text-slate-300">
                {mode === 'continue' ? t.barsToAppend : t.targetLength}
              </span>
              <div className="flex gap-1">
                {[4, 8].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => onChangeTargetBars(n)}
                    className={`rounded border px-2.5 py-0.5 font-mono-num text-[11px] ${
                      targetBars === n
                        ? 'border-sky-500 bg-sky-500/20 text-sky-200'
                        : 'border-slate-700 bg-[#111622] text-slate-400'
                    }`}
                  >
                    {n} {t.barsUnit}
                  </button>
                ))}
              </div>
            </div>
          )}

          {mode === 'infill' && (
            <div className="flex flex-col gap-1.5 rounded border border-amber-500/30 bg-amber-500/5 p-2">
              <div className="flex items-center justify-between text-[11px] text-amber-200">
                <span>{t.infillSpan}</span>
                <span className="font-mono-num font-semibold">
                  Bar {infillStartBar + 1} → Bar {infillEndBar + 1}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
                  <span>{t.startBar}</span>
                  <select
                    value={infillStartBar}
                    onChange={(e) => {
                      const s = Number(e.target.value);
                      onChangeInfillRange(s, Math.max(s, infillEndBar));
                    }}
                    className="rounded border border-slate-700 bg-[#111622] px-1.5 py-1 text-xs text-slate-200"
                  >
                    {Array.from({ length: totalBars }, (_, i) => (
                      <option key={i} value={i}>
                        Bar {i + 1}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
                  <span>{t.endBar}</span>
                  <select
                    value={infillEndBar}
                    onChange={(e) => {
                      const end = Number(e.target.value);
                      onChangeInfillRange(Math.min(infillStartBar, end), end);
                    }}
                    className="rounded border border-slate-700 bg-[#111622] px-1.5 py-1 text-xs text-slate-200"
                  >
                    {Array.from({ length: totalBars }, (_, i) => (
                      <option key={i} value={i} disabled={i < infillStartBar}>
                        Bar {i + 1}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          )}

          {mode !== 'add_groove' ? (
            <>
              <div title={t.densityTooltip}>
                <div className="mb-1 flex justify-between text-[11px]">
                  <span className="flex items-center gap-1 text-slate-300">
                    <span>{t.noteDensity}</span>
                    <Info className="h-3 w-3 text-slate-500" />
                  </span>
                  <span className="font-mono-num text-sky-300">
                    {density} · {t.densityLevels[density - 1]}
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={4}
                  step={1}
                  value={density}
                  onChange={(e) => onChangeDensity(Number(e.target.value))}
                  className="w-full accent-sky-500"
                />
              </div>

              {(mode === 'chords_to_piano' || mode === 'infill') && (
                <div title={t.chordGuidanceTooltip}>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="flex items-center gap-1 text-slate-300">
                      <span>{t.chordGuidance}</span>
                      <Info className="h-3 w-3 text-slate-500" />
                    </span>
                    <span className="font-mono-num text-sky-300">{chordGuidanceLambda.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.2}
                    value={chordGuidanceLambda}
                    onChange={(e) => onChangeChordGuidance(Number(e.target.value))}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}
            </>
          ) : (
            <>
              <label className="flex flex-col gap-1 text-[11px]">
                <span className="text-slate-300">{t.grooveStyle}</span>
                <select
                  value={grooveStyleIdx}
                  onChange={(e) => onChangeGrooveStyle(Number(e.target.value))}
                  className="rounded border border-slate-700 bg-[#111622] px-2 py-1 text-xs capitalize text-slate-100"
                >
                  {GROOVE_STYLES.map((st, idx) => (
                    <option key={st} value={idx}>
                      {st}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex flex-col gap-1 text-[11px]" title={t.grooveFillTooltip}>
                <span className="flex items-center gap-1 text-slate-300">
                  <span>{t.grooveFillBar}</span>
                  <Info className="h-3 w-3 text-slate-500" />
                </span>
                <select
                  value={grooveFillBar}
                  onChange={(e) => onChangeGrooveFillBar(Number(e.target.value))}
                  className="rounded border border-slate-700 bg-[#111622] px-2 py-1 text-xs text-slate-100"
                >
                  <option value={-1}>{t.noFillBar}</option>
                  {Array.from({ length: targetBars }, (_, i) => (
                    <option key={i} value={i}>
                      Bar {i + 1} {i === targetBars - 1 ? t.finalFillSuffix : ''}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}

          <div title={t.temperatureTooltip}>
            <div className="mb-1 flex justify-between text-[11px]">
              <span className="flex items-center gap-1 text-slate-300">
                <span>{t.temperature}</span>
                <Info className="h-3 w-3 text-slate-500" />
              </span>
              <span className="font-mono-num text-sky-300">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={1.1}
              step={0.05}
              value={temperature}
              onChange={(e) => onChangeTemperature(Number(e.target.value))}
              className="w-full accent-sky-500"
            />
          </div>
        </div>

        {/* Action Buttons */}
        <div className="mt-3 flex flex-col gap-2">
          {!isGenerating ? (
            <button
              type="button"
              data-testid="generate-btn"
              onClick={onGenerate}
              className={`flex w-full items-center justify-center gap-2 rounded-lg py-2.5 text-xs font-bold text-slate-950 shadow-md transition ${
                mode === 'add_groove'
                  ? 'bg-gradient-to-r from-pink-400 to-rose-400 hover:from-pink-300 hover:to-rose-300'
                  : mode === 'infill'
                    ? 'bg-gradient-to-r from-amber-400 to-orange-400 hover:from-amber-300 hover:to-orange-300'
                    : 'bg-gradient-to-r from-sky-400 to-indigo-400 hover:from-sky-300 hover:to-indigo-300'
              }`}
            >
              <Wand2 className="h-4 w-4" />
              <span>
                {t.generateBtn} {t.modes[mode].label}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onCancel}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-rose-500 py-2.5 text-xs font-bold text-white shadow-md hover:bg-rose-400"
            >
              <Square className="h-3.5 w-3.5" />
              <span>{t.cancelBtn}</span>
            </button>
          )}

          <button
            type="button"
            disabled={isGenerating}
            onClick={onAutoDetectChords}
            className="flex w-full items-center justify-center gap-1.5 rounded border border-slate-700 bg-[#111622] py-1.5 text-[11px] text-slate-300 hover:border-amber-500/60 hover:text-amber-200 disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            <span>{t.autoDetectChords}</span>
          </button>
        </div>

        {errorMsg && (
          <div className="mt-2 rounded border border-rose-500/40 bg-rose-950/40 p-2 text-[11px] text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Live Inference Telemetry */}
      <div className="rounded-lg border border-slate-800 bg-[#161d2d] p-2.5">
        <div className="mb-1.5 flex items-center justify-between gap-1 text-[11px] font-semibold text-slate-300">
          <span>{t.telemetryTitle}</span>
          <span className="font-mono-num text-[10px] text-slate-400">
            {telemetry?.backend ?? (precision === 'fp16' ? 'fp16-ready' : 'int8-ready')}
          </span>
        </div>

        {loadSourceLabel && (
          <div
            data-testid="load-source-badge"
            className={`mb-1.5 rounded px-2 py-0.5 text-center text-[10px] font-semibold ${
              telemetry?.loadSource === 'cdn_cold'
                ? 'bg-amber-500/15 text-amber-300'
                : 'bg-emerald-500/15 text-emerald-300'
            }`}
          >
            {loadSourceLabel} ({telemetry?.sessionLoadMs ?? 0} ms)
          </div>
        )}

        <div className="grid grid-cols-2 gap-1.5 font-mono-num text-[11px]">
          <div className="rounded bg-[#0d121d] px-2 py-1">
            <div className="text-[10px] text-slate-500">{t.ttft}</div>
            <div className="font-semibold text-sky-300">{telemetry ? `${telemetry.ttftMs} ms` : '—'}</div>
          </div>
          <div className="rounded bg-[#0d121d] px-2 py-1">
            <div className="text-[10px] text-slate-500">{t.speed}</div>
            <div className="font-semibold text-emerald-300">{telemetry ? `${telemetry.tokPerSec} tok/s` : '—'}</div>
          </div>
          <div className="rounded bg-[#0d121d] px-2 py-1">
            <div className="text-[10px] text-slate-500">{t.tokens}</div>
            <div className="font-semibold text-slate-200">{telemetry ? telemetry.tokensGenerated : '—'}</div>
          </div>
          <div className="rounded bg-[#0d121d] px-2 py-1">
            <div className="text-[10px] text-slate-500">{t.barsDone}</div>
            <div className="font-semibold text-amber-300">{telemetry ? telemetry.barsDone : '—'}</div>
          </div>
        </div>
      </div>
    </aside>
  );
};
