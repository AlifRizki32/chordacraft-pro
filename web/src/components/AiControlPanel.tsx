import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AudioLines, ChevronDown, Disc3, Drum, FastForward, Layers, Piano, SlidersHorizontal, Square } from 'lucide-react';
import {
  CHORD_QUALITIES,
  DISPLAY_PITCH_CLASSES,
  QUICK_GROOVE_STYLES,
  STARTER_PRESETS,
  formatChordLabel,
} from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import {
  AiMode,
  ChordEvent,
  DownloadProgress,
  GenerationTelemetry,
  PianoBar,
  TimeSigStr,
} from '../types/music';

interface AiControlPanelProps {
  t: TranslationDict;
  mode: AiMode;
  bpm: number;
  timeSig: TimeSigStr;
  keyRoot: number;
  keyIsMinor: boolean;
  bars: PianoBar[];
  activeBarIdx: number;
  targetBars: number;
  density: number;
  temperature: number;
  chordGuidanceLambda: number;
  infillStartBar: number;
  infillEndBar: number;
  grooveStyleIdx: number;
  grooveFillBar: number;
  isGenerating: boolean;
  downloadProgress: DownloadProgress | null;
  telemetry: GenerationTelemetry | null;
  errorMsg: string | null;
  onChangeMode: (m: AiMode) => void;
  onSelectPreset: (presetId: string) => void;
  onSelectActiveBar: (barIdx: number) => void;
  onChangeBarChord: (barIdx: number, chord: ChordEvent) => void;
  onPreviewChord: (rootPc: number, quality: string) => void;
  onChangeBpm: (bpm: number) => void;
  onChangeTimeSig: (ts: TimeSigStr) => void;
  onChangeKey: (root: number, isMinor: boolean) => void;
  onChangeTargetBars: (n: number) => void;
  onChangeDensity: (d: number) => void;
  onChangeTemperature: (temp: number) => void;
  onChangeChordGuidance: (l: number) => void;
  onChangeInfillRange: (start: number, end: number) => void;
  onChangeGrooveStyle: (idx: number) => void;
  onChangeGrooveFillBar: (barIdx: number) => void;
  onGenerate: () => void;
  onCancel: () => void;
  onAutoDetectChords: () => void;
}

const MODE_IDS: AiMode[] = ['chords_to_piano', 'continue', 'infill', 'add_groove'];
const TIME_SIGS: TimeSigStr[] = ['4/4', '3/4', '6/8'];

const MODE_ICONS: Record<AiMode, React.ReactNode> = {
  chords_to_piano: <Piano className="h-3.5 w-3.5 shrink-0" />,
  continue: <FastForward className="h-3.5 w-3.5 shrink-0" />,
  infill: <Layers className="h-3.5 w-3.5 shrink-0" />,
  add_groove: <Drum className="h-3.5 w-3.5 shrink-0" />,
};

function qualityDisplayLabel(q: string): string {
  if (q === 'maj') return 'Maj';
  if (q === 'min') return 'Min';
  if (q === 'maj7') return 'Maj7';
  if (q === 'min7') return 'Min7';
  if (q === 'dim') return 'Dim';
  if (q === 'sus4') return 'Sus4';
  return q;
}

export const AiControlPanel: React.FC<AiControlPanelProps> = React.memo(
  ({
    t,
    mode,
    bpm,
    timeSig,
    keyRoot,
    keyIsMinor,
    bars,
    activeBarIdx,
    targetBars,
    density,
    temperature,
    chordGuidanceLambda,
    infillStartBar,
    infillEndBar,
    grooveStyleIdx,
    grooveFillBar,
    isGenerating,
    downloadProgress,
    telemetry,
    errorMsg,
    onChangeMode,
    onSelectPreset,
    onSelectActiveBar,
    onChangeBarChord,
    onPreviewChord,
    onChangeBpm,
    onChangeTimeSig,
    onChangeKey,
    onChangeTargetBars,
    onChangeDensity,
    onChangeTemperature,
    onChangeChordGuidance,
    onChangeInfillRange,
    onChangeGrooveStyle,
    onChangeGrooveFillBar,
    onGenerate,
    onCancel,
    onAutoDetectChords,
  }) => {
    const [advancedOpen, setAdvancedOpen] = useState(false);
    const [chordPickerBar, setChordPickerBar] = useState<number | null>(null);
    const pickerRef = useRef<HTMLDivElement>(null);

    const isDrumMode = mode === 'add_groove';
    const fillEnabled = grooveFillBar >= 0;
    const totalBars = Math.max(1, bars.length);

    useEffect(() => {
      if (chordPickerBar === null) return;
      const onPointerDown = (e: MouseEvent) => {
        if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
          const targetEl = e.target as HTMLElement | null;
          if (!targetEl?.closest('[data-keycap-slot="true"]')) {
            setChordPickerBar(null);
          }
        }
      };
      const onKey = (e: KeyboardEvent) => {
        if (e.key === 'Escape') {
          setChordPickerBar(null);
        }
      };
      window.addEventListener('mousedown', onPointerDown);
      window.addEventListener('keydown', onKey);
      return () => {
        window.removeEventListener('mousedown', onPointerDown);
        window.removeEventListener('keydown', onKey);
      };
    }, [chordPickerBar]);

    const activeChordObj = useMemo(() => {
      if (chordPickerBar === null) return null;
      return bars[chordPickerBar]?.chords?.[0] ?? { pos: 0, root: null, quality: null };
    }, [chordPickerBar, bars]);

    const activeProgressPct = (() => {
      if (downloadProgress && downloadProgress.phase !== 'ready') {
        return Math.max(8, downloadProgress.percent);
      }
      if (isGenerating) {
        const denom = mode === 'infill' ? Math.max(1, infillEndBar - infillStartBar + 1) : Math.max(1, targetBars);
        const done = telemetry?.barsDone ?? 0;
        return Math.min(95, Math.max(14, Math.round((done / denom) * 100)));
      }
      return 0;
    })();

    const ctaLabel = isGenerating
      ? downloadProgress && downloadProgress.phase !== 'ready'
        ? `${t.phases[downloadProgress.phase]} (${activeProgressPct}%)`
        : `${t.statusProcessing} ${activeProgressPct}%`
      : t.modes[mode].cta;

    const currentKeyName = DISPLAY_PITCH_CLASSES[((keyRoot % 12) + 12) % 12] ?? 'C';

    const stepBpm = (delta: number) => {
      onChangeBpm(Math.max(40, Math.min(200, bpm + delta)));
    };

    const cycleTimeSig = () => {
      const idx = TIME_SIGS.indexOf(timeSig);
      onChangeTimeSig(TIME_SIGS[(idx + 1) % TIME_SIGS.length]);
    };

    return (
      <div className="controls-column">
        {/* 1. CARVED MOTHER-OF-PEARL CHORD PROGRESSION STRIP */}
        <div className="chord-strip-panel">
          <div className="strip-topbar">
            <span className="strip-label">{t.chordStripLabel}</span>
            <select
              aria-label={t.presetVibe}
              defaultValue=""
              onChange={(e) => {
                if (e.target.value) {
                  onSelectPreset(e.target.value);
                  setChordPickerBar(null);
                  e.target.value = '';
                }
              }}
              className="preset-select"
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

          <div
            className="pearl-keycaps-row"
            style={{ '--bar-cols': Math.min(8, Math.max(4, bars.length)) } as React.CSSProperties}
          >
            {Array.from({ length: Math.min(16, Math.max(bars.length, 4)) }, (_, idx) => {
              const bar = bars[idx];
              const exists = Boolean(bar);
              const ch = bar?.chords?.[0];
              const label = !exists ? '—' : ch && ch.root !== null && ch.quality ? formatChordLabel(ch) : '—';
              const isActive = idx === activeBarIdx || idx === chordPickerBar;
              const isInfill = mode === 'infill' && idx >= infillStartBar && idx <= infillEndBar;
              return (
                <button
                  key={idx}
                  type="button"
                  data-keycap-slot="true"
                  data-testid={`chord-tile-${idx}`}
                  disabled={!exists}
                  onClick={() => {
                    if (!exists) return;
                    onSelectActiveBar(idx);
                    const nextPicker = chordPickerBar === idx ? null : idx;
                    setChordPickerBar(nextPicker);
                    if (ch && ch.root !== null && ch.quality) {
                      onPreviewChord(ch.root, ch.quality);
                    }
                  }}
                  className={`keycap-slot ${isActive ? 'active' : ''} ${
                    isInfill ? 'ring-1 ring-[#f5d882]/80' : ''
                  } ${!exists ? 'opacity-45 cursor-default' : ''}`}
                >
                  <div className="keycap-wrap">
                    <div className="pearl-trapezoid">{label}</div>
                  </div>
                  <div className="keycap-underline" />
                  <span className="keycap-bar-num">BAR {idx + 1}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* BRASS CHORD PICKER POPOVER */}
        {chordPickerBar !== null && activeChordObj && (
          <div
            ref={pickerRef}
            data-testid="chord-picker-popover"
            role="dialog"
            aria-label={`${t.editChordTitle} ${chordPickerBar + 1}`}
            className="chord-picker-popover"
          >
            <div className="popover-title">
              <span>
                {t.editChordTitle} {chordPickerBar + 1}
              </span>
              <button
                type="button"
                onClick={() => setChordPickerBar(null)}
                aria-label={t.closeBtn}
                className="stepper-btn"
              >
                ×
              </button>
            </div>

            <div className="picker-roots">
              {DISPLAY_PITCH_CLASSES.map((pc, rootIdx) => (
                <button
                  key={pc}
                  type="button"
                  onClick={() => {
                    const q = activeChordObj.quality ?? 'maj';
                    onChangeBarChord(chordPickerBar, { pos: 0, root: rootIdx, quality: q });
                    onPreviewChord(rootIdx, q);
                  }}
                  className={`picker-btn ${activeChordObj.root === rootIdx ? 'active' : ''}`}
                >
                  {pc}
                </button>
              ))}
            </div>

            <div className="picker-qualities">
              {CHORD_QUALITIES.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => {
                    const r = activeChordObj.root ?? 0;
                    onChangeBarChord(chordPickerBar, { pos: 0, root: r, quality: q });
                    onPreviewChord(r, q);
                  }}
                  className={`picker-btn ${activeChordObj.quality === q ? 'active' : ''}`}
                >
                  {qualityDisplayLabel(q)}
                </button>
              ))}
              <button
                type="button"
                onClick={() => {
                  onChangeBarChord(chordPickerBar, { pos: 0, root: null, quality: null });
                  setChordPickerBar(null);
                }}
                className="picker-btn text-[#7f1d1d]"
              >
                {t.setNoChord}
              </button>
            </div>
          </div>
        )}

        {/* 2. WATCHMAKER BRUSHED-BRASS PLATES (2x2 GRID) */}
        <div className="brass-plates-grid">
          {/* PLATE 1: TEMPO & TIME SIG */}
          <div className="brass-plate">
            <span className="screw tl" />
            <span className="screw tr" />
            <span className="screw bl" />
            <span className="screw br" />
            <div className="plate-header">
              <span>{t.plateTempo}</span>
              <button
                type="button"
                onClick={cycleTimeSig}
                title="Ubah Birama / Change Meter"
                className="key-cycle-btn"
                style={{ padding: '2px 7px', fontSize: '10px' }}
              >
                {timeSig}
              </button>
            </div>
            <div className="plate-body-row">
              <div>
                <span className="plate-big-val">{bpm}</span>
                <span className="plate-unit ml-1.5">BPM</span>
              </div>
              <div className="mini-brass-steppers">
                <button
                  type="button"
                  aria-label="Kurangi BPM"
                  onClick={(e) => stepBpm(e.shiftKey ? -10 : -2)}
                  className="stepper-btn"
                >
                  −
                </button>
                <button
                  type="button"
                  aria-label="Tambah BPM"
                  onClick={(e) => stepBpm(e.shiftKey ? 10 : 2)}
                  className="stepper-btn"
                >
                  +
                </button>
              </div>
            </div>
          </div>

          {/* PLATE 2: KEY SIGNATURE */}
          <div className="brass-plate">
            <span className="screw tl" />
            <span className="screw tr" />
            <span className="screw bl" />
            <span className="screw br" />
            <div className="plate-header">
              <span>{t.plateKey}</span>
              <button
                type="button"
                onClick={() => onChangeKey(keyRoot, !keyIsMinor)}
                className="key-cycle-btn"
                style={{ padding: '2px 7px', fontSize: '10px' }}
              >
                {keyIsMinor ? 'MIN' : 'MAJ'} ↻
              </button>
            </div>
            <div className="plate-body-row">
              <div>
                <span className="plate-big-val">{currentKeyName}</span>
                <span className="plate-unit ml-1.5">{keyIsMinor ? 'MIN' : 'MAJ'}</span>
              </div>
              <button
                type="button"
                onClick={() => onChangeKey((keyRoot + 1) % 12, keyIsMinor)}
                className="key-cycle-btn"
              >
                {currentKeyName} → {DISPLAY_PITCH_CLASSES[(keyRoot + 1) % 12]}
              </button>
            </div>
          </div>

          {/* PLATE 3: NOTE DENSITY (Piano Modes) OR GROOVE STYLE + FILL (Drum Mode) */}
          <div className="brass-plate" title={isDrumMode ? t.grooveFillTooltip : t.densityTooltip}>
            <span className="screw tl" />
            <span className="screw tr" />
            <span className="screw bl" />
            <span className="screw br" />
            <div className="plate-header">
              <span>{isDrumMode ? t.grooveStyle : t.noteDensity}</span>
              {isDrumMode && (
                <button
                  type="button"
                  role="switch"
                  aria-checked={fillEnabled}
                  onClick={() => onChangeGrooveFillBar(fillEnabled ? -1 : Math.max(0, targetBars - 1))}
                  className={`key-cycle-btn ${fillEnabled ? '!bg-[#221606] !text-[#f5de93]' : ''}`}
                  style={{ padding: '2px 7px', fontSize: '9.5px' }}
                >
                  FILL: {fillEnabled ? 'ON' : 'OFF'}
                </button>
              )}
            </div>

            {!isDrumMode ? (
              <div className="pearl-mini-group">
                {t.densityLevels.map((lbl, idx) => {
                  const lvl = idx + 1;
                  return (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => onChangeDensity(lvl)}
                      className={`pearl-mini-btn ${density === lvl ? 'active' : ''}`}
                    >
                      {lbl}
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="pearl-mini-group five-col">
                {QUICK_GROOVE_STYLES.map((st) => (
                  <button
                    key={st.label}
                    type="button"
                    onClick={() => onChangeGrooveStyle(st.idx)}
                    className={`pearl-mini-btn ${grooveStyleIdx === st.idx ? 'active' : ''}`}
                  >
                    {st.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* PLATE 4: TARGET LENGTH (Standard) OR INFILL BAR RANGE */}
          <div className="brass-plate">
            <span className="screw tl" />
            <span className="screw tr" />
            <span className="screw bl" />
            <span className="screw br" />
            <div className="plate-header">
              <span>
                {mode === 'infill'
                  ? t.infillSpan
                  : mode === 'continue'
                    ? t.barsToAppend
                    : t.targetLength}
              </span>
              {mode === 'infill' && (
                <span className="font-mono-num text-[10px] font-bold">
                  {infillStartBar + 1}→{infillEndBar + 1}
                </span>
              )}
            </div>

            {mode !== 'infill' ? (
              <div className="pearl-mini-group two-col">
                {[4, 8].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => onChangeTargetBars(n)}
                    className={`pearl-mini-btn ${targetBars === n ? 'active' : ''}`}
                  >
                    {n} {t.barsUnit}
                  </button>
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-1.5 px-1.5 relative z-[1]">
                <select
                  aria-label={t.startBar}
                  value={infillStartBar}
                  onChange={(e) => {
                    const s = Number(e.target.value);
                    onChangeInfillRange(s, Math.max(s, infillEndBar));
                  }}
                  className="pearl-mini-btn text-left px-2"
                >
                  {Array.from({ length: totalBars }, (_, i) => (
                    <option key={i} value={i}>
                      {t.startBar} {i + 1}
                    </option>
                  ))}
                </select>
                <select
                  aria-label={t.endBar}
                  value={infillEndBar}
                  onChange={(e) => {
                    const end = Number(e.target.value);
                    onChangeInfillRange(Math.min(infillStartBar, end), end);
                  }}
                  className="pearl-mini-btn text-left px-2"
                >
                  {Array.from({ length: totalBars }, (_, i) => (
                    <option key={i} value={i} disabled={i < infillStartBar}>
                      {t.endBar} {i + 1}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        </div>

        {/* 3. AI ACTION SELECTOR (4 ENGRAVED BRASS TABS) + ADVANCED SETTINGS + DETECT CHORDS */}
        <div className="ai-mode-box">
          <div className="ai-tabs-row">
            {MODE_IDS.map((mId) => (
              <button
                key={mId}
                type="button"
                data-testid={`mode-${mId}`}
                title={t.modes[mId].tooltip}
                disabled={isGenerating}
                onClick={() => onChangeMode(mId)}
                className={`brass-tab ${mode === mId ? 'active' : ''}`}
              >
                {MODE_ICONS[mId]}
                <span className="truncate">{t.modes[mId].label}</span>
              </button>
            ))}
          </div>

          <p className="helper-copy">{t.modes[mode].desc}</p>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#d8b56a]/15 pt-2">
            <button
              type="button"
              data-testid="advanced-accordion-btn"
              onClick={() => setAdvancedOpen((o) => !o)}
              className="inline-flex items-center gap-1.5 text-[11px] font-bold text-[#d8b56a] hover:text-[#f5d882]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>{t.advancedSettings}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${advancedOpen ? 'rotate-180' : ''}`}
              />
            </button>

            <button
              type="button"
              disabled={isGenerating}
              onClick={onAutoDetectChords}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#6b4822] bg-[#1e1008] px-2.5 py-1 text-[11px] font-bold text-[#e9d2a2] hover:border-[#c9a043] disabled:opacity-45"
            >
              <AudioLines className="h-3.5 w-3.5 text-[#f5d882]" />
              <span>{t.autoDetectChords}</span>
            </button>
          </div>

          {advancedOpen && (
            <div className="grid gap-3 border-t border-[#d8b56a]/15 pt-2.5 sm:grid-cols-2">
              {(mode === 'chords_to_piano' || mode === 'infill') && (
                <div>
                  <div className="mb-1 flex justify-between text-[11px] font-semibold text-[#e9d2a2]">
                    <span>{t.chordGuidance}</span>
                    <span className="font-mono-num text-[#f5d882]">{chordGuidanceLambda.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.2}
                    value={chordGuidanceLambda}
                    style={{ '--val': `${(chordGuidanceLambda / 3) * 100}%` } as React.CSSProperties}
                    onChange={(e) => onChangeChordGuidance(Number(e.target.value))}
                    className="brass-fader"
                  />
                  <p className="mt-0.5 text-[10px] text-[#a8906e]">{t.chordGuidanceHint}</p>
                </div>
              )}

              <div>
                <div className="mb-1 flex justify-between text-[11px] font-semibold text-[#e9d2a2]">
                  <span>{t.temperature}</span>
                  <span className="font-mono-num text-[#f5d882]">{temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={1.1}
                  step={0.05}
                  value={temperature}
                  style={{ '--val': `${((temperature - 0.5) / 0.6) * 100}%` } as React.CSSProperties}
                  onChange={(e) => onChangeTemperature(Number(e.target.value))}
                  className="brass-fader"
                />
                <p className="mt-0.5 text-[10px] text-[#a8906e]">{t.temperatureHint}</p>
              </div>
            </div>
          )}
        </div>

        {/* 4. CHAMFERED SOLID BRASS INGOT PRIMARY CTA + CANCEL */}
        <div className="cta-row">
          <button
            type="button"
            data-testid="generate-btn"
            disabled={isGenerating}
            onClick={onGenerate}
            className="cta-brass"
          >
            <span className="cta-progress" style={{ width: `${activeProgressPct}%` }} />
            <span className="cta-label">
              {isDrumMode ? <Disc3 className="h-4 w-4" /> : MODE_ICONS[mode]}
              <span>{ctaLabel}</span>
            </span>
          </button>

          {isGenerating && (
            <button type="button" onClick={onCancel} className="cancel-btn flex items-center gap-1.5">
              <Square className="h-3 w-3 fill-current" />
              <span>{t.cancelBtn}</span>
            </button>
          )}
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-[#b91c1c]/65 bg-[#450a0a]/90 px-3 py-2 text-xs font-semibold text-[#fecaca]">
            {errorMsg}
          </div>
        )}
      </div>
    );
  },
);

AiControlPanel.displayName = 'AiControlPanel';
