import React, { useRef } from 'react';
import {
  Download,
  FileJson,
  FileUp,
  Languages,
  Loader2,
  Music2,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  Redo2,
  Repeat,
  Scale,
  Square,
  Timer,
  Undo2,
  Volume2,
} from 'lucide-react';
import { PianoSourceKind } from '../audio/audioEngine';
import { DISPLAY_PITCH_CLASSES, STARTER_PRESETS } from '../data/presets';
import { Lang, TranslationDict } from '../i18n/translations';
import { TimeSigStr } from '../types/music';

interface TransportBarProps {
  title: string;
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
  canUndo: boolean;
  canRedo: boolean;
  isExportingWav: boolean;
  crossOriginIsolated: boolean;
  wasmThreads: number;
  pianoSource: PianoSourceKind;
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
  onUndo: () => void;
  onRedo: () => void;
  onSelectPreset: (presetId: string) => void;
  onImportMidi: (file: File) => void;
  onExportMidi: () => void;
  onExportWav: () => void;
  onExportJson: () => void;
  onImportJson: (file: File) => void;
}

export const TransportBar: React.FC<TransportBarProps> = ({
  title,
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
  canUndo,
  canRedo,
  isExportingWav,
  crossOriginIsolated,
  wasmThreads,
  pianoSource,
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
  onUndo,
  onRedo,
  onSelectPreset,
  onImportMidi,
  onExportMidi,
  onExportWav,
  onExportJson,
  onImportJson,
}) => {
  const midiFileRef = useRef<HTMLInputElement>(null);
  const jsonFileRef = useRef<HTMLInputElement>(null);

  return (
    <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-[#111622] px-3 py-1.5 text-xs">
      {/* Sidebar Toggle + Brand + Preset */}
      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={onToggleSidebar}
          title={sidebarOpen ? t.togglePanelHide : t.togglePanelShow}
          aria-label={sidebarOpen ? t.togglePanelHide : t.togglePanelShow}
          className="flex h-7 w-7 items-center justify-center rounded border border-slate-700 bg-[#192132] text-slate-200 hover:border-sky-500 hover:text-sky-300"
        >
          {sidebarOpen ? <PanelLeftClose className="h-3.5 w-3.5" /> : <PanelLeftOpen className="h-3.5 w-3.5" />}
        </button>

        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-gradient-to-br from-sky-500 to-indigo-600 text-white shadow-sm">
            <Music2 className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center gap-1.5 font-semibold tracking-tight text-slate-100">
              <span>ChordaCraft Studio</span>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                {t.localBadge}
              </span>
            </div>
            <div className="max-w-[170px] truncate text-[10px] text-slate-400">{title}</div>
          </div>
        </div>

        <select
          aria-label="Starter Preset"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) {
              onSelectPreset(e.target.value);
              e.target.value = '';
            }
          }}
          className="max-w-[180px] rounded border border-slate-700 bg-[#192132] px-2 py-1 text-xs text-slate-200 hover:border-slate-500 focus:border-sky-500 focus:outline-none"
        >
          <option value="" disabled>
            {t.loadPreset}
          </option>
          {STARTER_PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
      </div>

      {/* Transport + Musical Clock */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0d121d] px-2 py-1">
        <button
          type="button"
          onClick={onTogglePlay}
          title={`${t.play} / ${t.pause} (Space)`}
          className={`flex h-7 items-center gap-1 rounded px-2.5 font-semibold transition ${
            isPlaying
              ? 'bg-amber-500 text-slate-950 hover:bg-amber-400'
              : 'bg-sky-500 text-slate-950 hover:bg-sky-400'
          }`}
        >
          {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isPlaying ? t.pause : t.play}</span>
        </button>

        <button
          type="button"
          onClick={onStop}
          title={t.stopTitle}
          className="flex h-7 w-7 items-center justify-center rounded border border-slate-700 bg-[#192132] text-slate-300 hover:border-slate-500 hover:text-white"
        >
          <Square className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={onToggleLoop}
          title={t.loopTitle}
          className={`flex h-7 w-7 items-center justify-center rounded border transition ${
            loop
              ? 'border-sky-500/70 bg-sky-500/20 text-sky-300'
              : 'border-slate-700 bg-[#192132] text-slate-400 hover:text-slate-200'
          }`}
        >
          <Repeat className="h-3.5 w-3.5" />
        </button>

        <div className="font-mono-num min-w-[60px] rounded bg-[#141b29] px-2 py-1 text-center text-xs font-semibold text-sky-300">
          {barBeatLabel}
        </div>

        <label className="flex items-center gap-1 text-slate-400">
          <span>BPM</span>
          <input
            type="number"
            min={40}
            max={220}
            value={bpm}
            onChange={(e) => onChangeBpm(Math.max(40, Math.min(220, Number(e.target.value) || 120)))}
            className="font-mono-num w-13 rounded border border-slate-700 bg-[#192132] px-1.5 py-0.5 text-center text-slate-100 focus:border-sky-500 focus:outline-none"
          />
        </label>

        <select
          aria-label="Time Signature"
          value={timeSig}
          onChange={(e) => onChangeTimeSig(e.target.value as TimeSigStr)}
          className="rounded border border-slate-700 bg-[#192132] px-1.5 py-0.5 text-slate-200 focus:border-sky-500 focus:outline-none"
        >
          <option value="4/4">4/4</option>
          <option value="3/4">3/4</option>
          <option value="6/8">6/8</option>
        </select>

        <select
          aria-label="Song Key"
          value={`${keyRoot}:${keyIsMinor ? 'min' : 'maj'}`}
          onChange={(e) => {
            const [r, q] = e.target.value.split(':');
            onChangeKey(Number(r), q === 'min');
          }}
          className="rounded border border-slate-700 bg-[#192132] px-1.5 py-0.5 text-slate-200 focus:border-sky-500 focus:outline-none"
        >
          {DISPLAY_PITCH_CLASSES.map((pc, idx) => (
            <React.Fragment key={pc}>
              <option value={`${idx}:maj`}>{pc} Maj</option>
              <option value={`${idx}:min`}>{pc} Min</option>
            </React.Fragment>
          ))}
        </select>

        <button
          type="button"
          onClick={onToggleMetronome}
          title={t.clickLabel}
          className={`flex h-7 items-center gap-1 rounded border px-2 transition ${
            metronomeEnabled
              ? 'border-amber-500/70 bg-amber-500/20 text-amber-300'
              : 'border-slate-700 bg-[#192132] text-slate-400 hover:text-slate-200'
          }`}
        >
          <Timer className="h-3.5 w-3.5" />
          <span className="hidden xl:inline">{t.clickLabel}</span>
        </button>

        <button
          type="button"
          onClick={onUndo}
          disabled={!canUndo}
          title={t.undoTitle}
          className="flex h-7 items-center justify-center rounded border border-slate-700 bg-[#192132] px-1.5 text-slate-300 hover:border-slate-500 disabled:opacity-40"
        >
          <Undo2 className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={onRedo}
          disabled={!canRedo}
          title={t.redoTitle}
          className="flex h-7 items-center justify-center rounded border border-slate-700 bg-[#192132] px-1.5 text-slate-300 hover:border-slate-500 disabled:opacity-40"
        >
          <Redo2 className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Export / Import + Lang + Credits */}
      <div className="flex flex-wrap items-center gap-1.5">
        <div
          title={
            crossOriginIsolated
              ? `Cross-Origin Isolated (WASM SIMD ${wasmThreads}T worker)`
              : 'Standard WASM SIMD 1T worker'
          }
          className="hidden items-center gap-1 rounded border border-slate-800 bg-[#0d121d] px-2 py-1 text-[10px] text-slate-300 2xl:flex"
        >
          <span className={`h-2 w-2 rounded-full ${crossOriginIsolated ? 'bg-emerald-400' : 'bg-amber-400'}`} />
          <span>WASM SIMD</span>
        </div>

        <div
          title="Active Piano Sound Source"
          className="hidden items-center gap-1 rounded border border-slate-800 bg-[#0d121d] px-2 py-1 text-[10px] text-slate-300 xl:flex"
        >
          <Volume2 className="h-3 w-3 text-sky-400" />
          <span>{pianoSource === 'loading' ? 'Loading…' : pianoSource}</span>
        </div>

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
        <button
          type="button"
          onClick={() => midiFileRef.current?.click()}
          title={t.importMidi}
          className="flex h-7 items-center gap-1 rounded border border-slate-700 bg-[#192132] px-2 text-slate-200 hover:border-slate-500"
        >
          <FileUp className="h-3.5 w-3.5" />
          <span>MIDI</span>
        </button>

        <button
          type="button"
          onClick={onExportMidi}
          className="flex h-7 items-center gap-1 rounded border border-sky-700/60 bg-sky-950/50 px-2 text-sky-200 hover:bg-sky-900/60"
        >
          <Download className="h-3.5 w-3.5" />
          <span>{t.exportMid}</span>
        </button>

        <button
          type="button"
          onClick={onExportWav}
          disabled={isExportingWav}
          className="flex h-7 items-center gap-1 rounded border border-emerald-700/60 bg-emerald-950/50 px-2 text-emerald-200 hover:bg-emerald-900/60 disabled:opacity-50"
        >
          {isExportingWav ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
          <span>{t.exportWav}</span>
        </button>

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
        <button
          type="button"
          onClick={onExportJson}
          title={`${t.saveJson} .JSON`}
          className="flex h-7 items-center gap-1 rounded border border-slate-700 bg-[#192132] px-2 text-slate-300 hover:border-slate-500"
        >
          <FileJson className="h-3.5 w-3.5" />
          <span className="hidden md:inline">{t.saveJson}</span>
        </button>
        <button
          type="button"
          onClick={() => jsonFileRef.current?.click()}
          title={`${t.loadJson} .JSON`}
          className="flex h-7 items-center gap-1 rounded border border-slate-700 bg-[#192132] px-2 text-slate-300 hover:border-slate-500"
        >
          <FileUp className="h-3.5 w-3.5" />
          <span className="hidden md:inline">{t.loadJson}</span>
        </button>

        <button
          type="button"
          data-testid="lang-toggle"
          onClick={onToggleLang}
          title="Bahasa Indonesia / English"
          className="flex h-7 items-center gap-1 rounded border border-indigo-500/40 bg-indigo-950/40 px-2 font-semibold text-indigo-200 hover:border-indigo-400"
        >
          <Languages className="h-3.5 w-3.5" />
          <span>{lang.toUpperCase()}</span>
        </button>

        <button
          type="button"
          data-testid="credits-button"
          onClick={onOpenCredits}
          title={t.creditsBtn}
          className="flex h-7 items-center gap-1 rounded border border-slate-700 bg-[#192132] px-2 text-slate-300 hover:border-sky-500/60 hover:text-sky-200"
        >
          <Scale className="h-3.5 w-3.5 text-sky-400" />
          <span className="hidden sm:inline">{lang === 'id' ? 'Kredit' : 'Credits'}</span>
        </button>
      </div>
    </header>
  );
};
