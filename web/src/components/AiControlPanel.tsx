import React, { useState } from 'react';
import {
  AudioLines,
  ChevronDown,
  Disc3,
  Drum,
  FastForward,
  Layers,
  Piano,
  SlidersHorizontal,
  Square,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { PianoVoicePreference } from '../audio/audioEngine';
import { QUICK_GROOVE_STYLES } from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import {
  AiMode,
  DownloadProgress,
  GenerationTelemetry,
  MixerState,
} from '../types/music';

interface AiControlPanelProps {
  t: TranslationDict;
  mode: AiMode;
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
  downloadProgress: DownloadProgress | null;
  telemetry: GenerationTelemetry | null;
  errorMsg: string | null;
  mixer: MixerState;
  pianoVoicePref: PianoVoicePreference;
  onChangeMode: (m: AiMode) => void;
  onChangeTargetBars: (n: number) => void;
  onChangeDensity: (d: number) => void;
  onChangeTemperature: (t: number) => void;
  onChangeChordGuidance: (l: number) => void;
  onChangeInfillRange: (start: number, end: number) => void;
  onChangeGrooveStyle: (idx: number) => void;
  onChangeGrooveFillBar: (barIdx: number) => void;
  onGenerate: () => void;
  onCancel: () => void;
  onAutoDetectChords: () => void;
  onChangeMixer: (mixer: MixerState) => void;
  onChangePianoVoice: (pref: PianoVoicePreference) => void;
  onClearPiano: () => void;
  onClearDrums: () => void;
}

const MODE_IDS: AiMode[] = ['chords_to_piano', 'continue', 'infill', 'add_groove'];

const MODE_ICONS: Record<AiMode, React.ReactNode> = {
  chords_to_piano: <Piano className="h-4 w-4 shrink-0" />,
  continue: <FastForward className="h-4 w-4 shrink-0" />,
  infill: <Layers className="h-4 w-4 shrink-0" />,
  add_groove: <Drum className="h-4 w-4 shrink-0" />,
};

export const AiControlPanel: React.FC<AiControlPanelProps> = ({
  t,
  mode,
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
  downloadProgress,
  telemetry,
  errorMsg,
  mixer,
  pianoVoicePref,
  onChangeMode,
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
  onChangeMixer,
  onChangePianoVoice,
  onClearPiano,
  onClearDrums,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const isDrumMode = mode === 'add_groove';
  const fillEnabled = grooveFillBar >= 0;

  // Integrated progress percentage for primary CTA during download or bar streaming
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

  return (
    <aside className="card-3d flex max-h-[48vh] w-full shrink-0 flex-col justify-between gap-3.5 overflow-y-auto p-4 text-xs lg:max-h-none lg:w-[320px]">
      <div className="flex flex-col gap-3.5">
        {/* STEP 1: Choose Action (2x2 Tactile 3D Grid — Zero Sparkles) */}
        <section>
          <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
            {t.step1Title}
          </div>
          <div className="grid grid-cols-2 gap-2">
            {MODE_IDS.map((mId) => {
              const active = mode === mId;
              const activeTileClass =
                mId === 'add_groove'
                  ? 'tile-3d-coral'
                  : mId === 'infill'
                    ? 'tile-3d-amber'
                    : 'tile-3d-indigo';
              return (
                <button
                  key={mId}
                  type="button"
                  data-testid={`mode-${mId}`}
                  title={t.modes[mId].tooltip}
                  disabled={isGenerating}
                  onClick={() => onChangeMode(mId)}
                  className={`flex items-center gap-2 rounded-2xl px-3 py-2.5 text-left text-xs font-bold transition ${
                    active ? activeTileClass : 'btn-3d-soft text-slate-600'
                  }`}
                >
                  {MODE_ICONS[mId]}
                  <span className="truncate">{t.modes[mId].label}</span>
                </button>
              );
            })}
          </div>
          <p className="mt-2 rounded-xl bg-slate-100/75 px-3 py-2 text-[11px] leading-relaxed text-slate-600">
            {t.modes[mode].desc}
          </p>
        </section>

        {/* STEP 2: Shape the Musical Feel */}
        <section className="flex flex-col gap-3 border-t border-slate-200/75 pt-3">
          <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
            {t.step2Title}
          </div>

          {/* Target Length 3D Segmented Pill OR Infill Bar Picker */}
          {mode !== 'infill' ? (
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-slate-700">
                {mode === 'continue' ? t.barsToAppend : t.targetLength}
              </span>
              <div className="clay-inset flex rounded-xl p-1">
                {[4, 8].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => onChangeTargetBars(n)}
                    className={`font-mono-num rounded-lg px-3 py-1 text-[11px] font-bold transition ${
                      targetBars === n
                        ? isDrumMode
                          ? 'bg-white text-rose-600 shadow-sm'
                          : 'bg-white text-indigo-700 shadow-sm'
                        : 'text-slate-500 hover:text-slate-700'
                    }`}
                  >
                    {n} {t.barsUnit}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="rounded-2xl border border-amber-200/90 bg-amber-50/75 p-2.5">
              <div className="mb-1.5 flex items-center justify-between text-[11px] font-bold text-amber-800">
                <span>{t.infillSpan}</span>
                <span className="font-mono-num">
                  Bar {infillStartBar + 1} → {infillEndBar + 1}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-0.5 text-[10px] font-semibold text-amber-700">
                  <span>{t.startBar}</span>
                  <select
                    value={infillStartBar}
                    onChange={(e) => {
                      const s = Number(e.target.value);
                      onChangeInfillRange(s, Math.max(s, infillEndBar));
                    }}
                    className="rounded-xl border border-amber-200 bg-white px-2 py-1 text-xs font-bold text-slate-700 focus:outline-none"
                  >
                    {Array.from({ length: totalBars }, (_, i) => (
                      <option key={i} value={i}>
                        Bar {i + 1}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] font-semibold text-amber-700">
                  <span>{t.endBar}</span>
                  <select
                    value={infillEndBar}
                    onChange={(e) => {
                      const end = Number(e.target.value);
                      onChangeInfillRange(Math.min(infillStartBar, end), end);
                    }}
                    className="rounded-xl border border-amber-200 bg-white px-2 py-1 text-xs font-bold text-slate-700 focus:outline-none"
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

          {/* Mode-Specific Controls: Piano Density 4 Tactile Steps OR Drum Styles + Fill Toggle */}
          {!isDrumMode ? (
            <div title={t.densityTooltip}>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="font-semibold text-slate-700">{t.noteDensity}</span>
                <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-bold text-indigo-600">
                  {t.densityLevels[density - 1]}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {t.densityLevels.map((lbl, idx) => {
                  const lvl = idx + 1;
                  const active = density === lvl;
                  return (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => onChangeDensity(lvl)}
                      className={`rounded-xl px-1 py-2 text-center text-[10px] font-bold transition ${
                        active ? 'tile-3d-indigo' : 'btn-3d-soft text-slate-600'
                      }`}
                    >
                      {lbl}
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              <div>
                <div className="mb-1.5 font-semibold text-slate-700">{t.grooveStyle}</div>
                <div className="flex flex-wrap gap-1.5">
                  {QUICK_GROOVE_STYLES.map((st) => {
                    const active = grooveStyleIdx === st.idx;
                    return (
                      <button
                        key={st.label}
                        type="button"
                        onClick={() => onChangeGrooveStyle(st.idx)}
                        className={`rounded-xl px-2.5 py-1.5 text-[11px] font-bold transition ${
                          active ? 'tile-3d-coral' : 'btn-3d-soft text-slate-600'
                        }`}
                      >
                        {st.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div
                title={t.grooveFillTooltip}
                className="clay-inset flex items-center justify-between rounded-xl px-3 py-2"
              >
                <span className="font-semibold text-slate-700">{t.grooveFillToggle}</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={fillEnabled}
                  onClick={() => onChangeGrooveFillBar(fillEnabled ? -1 : Math.max(0, targetBars - 1))}
                  className={`relative h-6 w-11 rounded-full transition ${
                    fillEnabled
                      ? 'bg-gradient-to-r from-[#F46B6B] to-[#FB923C] shadow-inner'
                      : 'bg-slate-300'
                  }`}
                >
                  <span
                    className={`absolute top-0.5 left-0.5 h-5 w-5 rounded-full bg-white shadow-md transition-transform ${
                      fillEnabled ? 'translate-x-5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>
            </div>
          )}

          {/* Progressive Disclosure Accordion: Advanced Settings (Collapsed by Default) */}
          <div className="rounded-2xl border border-slate-200/80 bg-white/70">
            <button
              type="button"
              data-testid="advanced-accordion-btn"
              onClick={() => setAdvancedOpen((o) => !o)}
              className="flex w-full items-center justify-between px-3 py-2 text-[11px] font-bold text-slate-600 hover:text-indigo-700"
            >
              <span className="flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
                <span>{t.advancedSettings}</span>
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-400 transition ${advancedOpen ? 'rotate-180' : ''}`}
              />
            </button>

            {advancedOpen && (
              <div className="flex flex-col gap-2.5 border-t border-slate-200/70 px-3 py-2.5">
                {(mode === 'chords_to_piano' || mode === 'infill') && (
                  <div>
                    <div className="mb-1 flex justify-between text-[11px] font-semibold text-slate-700">
                      <span>{t.chordGuidance}</span>
                      <span className="font-mono-num text-indigo-600">{chordGuidanceLambda.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={3}
                      step={0.2}
                      value={chordGuidanceLambda}
                      onChange={(e) => onChangeChordGuidance(Number(e.target.value))}
                      className="slider-clay w-full"
                    />
                    <p className="mt-1 text-[10px] text-slate-500">{t.chordGuidanceHint}</p>
                  </div>
                )}

                <div>
                  <div className="mb-1 flex justify-between text-[11px] font-semibold text-slate-700">
                    <span>{t.temperature}</span>
                    <span className="font-mono-num text-indigo-600">{temperature.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={1.1}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => onChangeTemperature(Number(e.target.value))}
                    className={`slider-clay w-full ${isDrumMode ? 'slider-clay-coral' : ''}`}
                  />
                  <p className="mt-1 text-[10px] text-slate-500">{t.temperatureHint}</p>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* STEP 3: Full-Width 3D Primary CTA + Integrated Progress + Secondary Action */}
        <section className="flex flex-col gap-2">
          {!isGenerating ? (
            <button
              type="button"
              data-testid="generate-btn"
              onClick={onGenerate}
              className={`flex w-full items-center justify-center gap-2 rounded-2xl py-3 text-sm font-extrabold tracking-tight ${
                isDrumMode ? 'btn-3d-drum' : 'btn-3d-piano'
              }`}
            >
              {isDrumMode ? <Disc3 className="h-4 w-4" /> : MODE_ICONS[mode]}
              <span>{t.modes[mode].cta}</span>
            </button>
          ) : (
            <div className="flex flex-col gap-1.5">
              <div className="relative overflow-hidden rounded-2xl border border-indigo-200 bg-white/90 p-2.5 shadow-sm">
                <div className="mb-1.5 flex items-center justify-between text-[11px] font-bold text-slate-700">
                  <span className="truncate">
                    {downloadProgress && downloadProgress.phase !== 'ready'
                      ? t.phases[downloadProgress.phase]
                      : t.statusProcessing}
                  </span>
                  <span className="font-mono-num text-indigo-600">{activeProgressPct}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 shadow-inner">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isDrumMode
                        ? 'bg-gradient-to-r from-[#F46B6B] to-[#FB923C]'
                        : 'bg-gradient-to-r from-[#5B5CE6] to-[#38BDF8]'
                    }`}
                    style={{ width: `${activeProgressPct}%` }}
                  />
                </div>
              </div>
              <button
                type="button"
                onClick={onCancel}
                className="btn-3d-soft flex w-full items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-bold text-rose-600 hover:border-rose-300"
              >
                <Square className="h-3 w-3 fill-current" />
                <span>{t.cancelBtn}</span>
              </button>
            </div>
          )}

          <button
            type="button"
            disabled={isGenerating}
            onClick={onAutoDetectChords}
            className="btn-3d-soft flex w-full items-center justify-center gap-1.5 rounded-xl py-2 text-[11px] font-bold text-slate-600 hover:text-indigo-700 disabled:opacity-45"
          >
            <AudioLines className="h-3.5 w-3.5 text-indigo-500" />
            <span>{t.autoDetectChords}</span>
          </button>

          {errorMsg && (
            <div className="rounded-xl border border-rose-200 bg-rose-50/90 px-3 py-2 text-[11px] font-medium text-rose-700">
              {errorMsg}
            </div>
          )}
        </section>
      </div>

      {/* STEP 4: Integrated Instrument Mixer Card (Balances Sidebar Height Cleanly) */}
      <section className="rounded-2xl border border-slate-200/80 bg-white/80 p-3 shadow-[inset_0_1px_0_rgba(255,255,255,0.95)]">
        <div className="mb-2.5 flex items-center justify-between">
          <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
            {t.mixerTitle}
          </span>
        </div>

        {/* Piano Channel */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between gap-1.5">
            <span className="flex items-center gap-1.5 text-xs font-bold text-indigo-700">
              <span className="h-2 w-2 rounded-full bg-indigo-500" />
              {t.pianoTrack}
            </span>

            {/* Grand Piano / Warm Synth Voice Toggle */}
            <div className="clay-inset flex rounded-lg p-0.5 text-[10px] font-bold">
              <button
                type="button"
                onClick={() => onChangePianoVoice('grand')}
                className={`rounded-md px-1.5 py-0.5 transition ${
                  pianoVoicePref === 'grand' ? 'bg-white text-indigo-700 shadow-xs' : 'text-slate-500'
                }`}
              >
                {t.voiceGrand}
              </button>
              <button
                type="button"
                onClick={() => onChangePianoVoice('synth')}
                className={`rounded-md px-1.5 py-0.5 transition ${
                  pianoVoicePref === 'synth' ? 'bg-white text-indigo-700 shadow-xs' : 'text-slate-500'
                }`}
              >
                {t.voiceSynth}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {mixer.pianoMuted ? (
              <VolumeX className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            ) : (
              <Volume2 className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
            )}
            <input
              type="range"
              aria-label="Piano Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.pianoVolumeDb}
              onChange={(e) => onChangeMixer({ ...mixer, pianoVolumeDb: Number(e.target.value) })}
              className="slider-clay flex-1"
            />
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, pianoMuted: !mixer.pianoMuted })}
              className={`h-6 w-6 rounded-lg text-[10px] font-extrabold transition ${
                mixer.pianoMuted ? 'tile-3d-coral' : 'btn-3d-soft text-slate-500'
              }`}
            >
              M
            </button>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, pianoSolo: !mixer.pianoSolo })}
              className={`h-6 w-6 rounded-lg text-[10px] font-extrabold transition ${
                mixer.pianoSolo ? 'tile-3d-amber' : 'btn-3d-soft text-slate-500'
              }`}
            >
              S
            </button>
            <button
              type="button"
              onClick={onClearPiano}
              title={t.clearPianoTitle}
              className="btn-3d-soft flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 hover:text-rose-600"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        </div>

        <div className="my-2.5 h-px bg-slate-200/75" />

        {/* Drum Channel */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-bold text-rose-600">
              <span className="h-2 w-2 rounded-full bg-[#F46B6B]" />
              {t.drumsTrack}
            </span>
            <span className="font-mono-num text-[10px] font-semibold text-slate-400">
              {mixer.drumsVolumeDb > 0 ? `+${mixer.drumsVolumeDb}` : mixer.drumsVolumeDb} dB
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {mixer.drumsMuted ? (
              <VolumeX className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            ) : (
              <Volume2 className="h-3.5 w-3.5 shrink-0 text-[#F46B6B]" />
            )}
            <input
              type="range"
              aria-label="Drums Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.drumsVolumeDb}
              onChange={(e) => onChangeMixer({ ...mixer, drumsVolumeDb: Number(e.target.value) })}
              className="slider-clay slider-clay-coral flex-1"
            />
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, drumsMuted: !mixer.drumsMuted })}
              className={`h-6 w-6 rounded-lg text-[10px] font-extrabold transition ${
                mixer.drumsMuted ? 'tile-3d-coral' : 'btn-3d-soft text-slate-500'
              }`}
            >
              M
            </button>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, drumsSolo: !mixer.drumsSolo })}
              className={`h-6 w-6 rounded-lg text-[10px] font-extrabold transition ${
                mixer.drumsSolo ? 'tile-3d-amber' : 'btn-3d-soft text-slate-500'
              }`}
            >
              S
            </button>
            <button
              type="button"
              onClick={onClearDrums}
              title={t.clearDrumsTitle}
              className="btn-3d-soft flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 hover:text-rose-600"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        </div>
      </section>
    </aside>
  );
};
