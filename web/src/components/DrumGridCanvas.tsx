import React, { useEffect, useRef } from 'react';
import { Trash2, Volume2, VolumeX } from 'lucide-react';
import { DRUM_LANES, groovePositionsPerBar } from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import { DrumHit, DrumPiece, MixerState } from '../types/music';

interface DrumGridCanvasProps {
  t: TranslationDict;
  drums: DrumPiece;
  pxPerBar: number;
  mixer: MixerState;
  getTransportSeconds: () => number;
  barDurationSec: number;
  isPlaying: boolean;
  scrollLeft: number;
  onScrollLeftChange: (left: number) => void;
  onChangeDrums: (drums: DrumPiece) => void;
  onChangeMixer: (mixer: MixerState) => void;
  onPreviewDrum: (gmPitch: number, velocity?: number) => void;
  onClearPiano: () => void;
}

const LANE_H = 18;
const GUTTER_W = 58;

export const DrumGridCanvas: React.FC<DrumGridCanvasProps> = ({
  t,
  drums,
  pxPerBar,
  mixer,
  getTransportSeconds,
  barDurationSec,
  isPlaying,
  scrollLeft,
  onScrollLeftChange,
  onChangeDrums,
  onChangeMixer,
  onPreviewDrum,
  onClearPiano,
}) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);

  const ts = drums.header.time_sig_str || '4/4';
  const gPosPerBar = groovePositionsPerBar(ts);
  const stepsPerBar = ts === '3/4' || ts === '6/8' ? 12 : 16;
  const stepWidthPos = gPosPerBar / stepsPerBar; // 6 ticks per 16th note
  const totalBars = Math.max(1, drums.bars.length);
  const totalW = totalBars * pxPerBar;
  const stepW = pxPerBar / stepsPerBar;

  useEffect(() => {
    const el = scrollRef.current;
    if (el && Math.abs(el.scrollLeft - scrollLeft) > 2) {
      el.scrollLeft = scrollLeft;
    }
  }, [scrollLeft]);

  useEffect(() => {
    const updatePlayhead = () => {
      if (!playheadRef.current) return;
      const x = barDurationSec > 0 ? (getTransportSeconds() / barDurationSec) * pxPerBar : 0;
      playheadRef.current.style.transform = `translateX(${Math.max(0, Math.min(totalW, x))}px)`;
    };
    updatePlayhead();
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => {
      updatePlayhead();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, getTransportSeconds, barDurationSec, pxPerBar, totalW]);

  const toggleHit = (barIdx: number, stepIdx: number, gmPitch: number) => {
    const targetPos = Math.round(stepIdx * stepWidthPos);
    const bar = drums.bars[barIdx];
    if (!bar) return;
    const existingIdx = bar.hits.findIndex(
      (h) => h.gm_pitch === gmPitch && Math.abs(h.pos - targetPos) < Math.max(2, stepWidthPos / 2),
    );

    const nextBars = drums.bars.map((b, idx) => {
      if (idx !== barIdx) return b;
      if (existingIdx >= 0) {
        return { ...b, hits: b.hits.filter((_, hIdx) => hIdx !== existingIdx) };
      }
      const newHit: DrumHit = { pos: targetPos, gm_pitch: gmPitch, velocity: 100 };
      onPreviewDrum(gmPitch, 100);
      return { ...b, hits: [...b.hits, newHit].sort((a, z) => a.pos - z.pos) };
    });

    onChangeDrums({ ...drums, bars: nextBars });
  };

  const toggleFillBar = (barIdx: number) => {
    const nextBars = drums.bars.map((b, idx) => (idx === barIdx ? { ...b, is_fill: !b.is_fill } : b));
    onChangeDrums({ ...drums, bars: nextBars });
  };

  const clearDrums = () => {
    onChangeDrums({
      ...drums,
      bars: drums.bars.map((b) => ({ ...b, hits: [] })),
    });
  };

  return (
    <section className="flex flex-col border-t border-slate-800 bg-[#0e131e]">
      {/* Compact Studio Mixer Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-[#131926] px-3 py-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-4">
          {/* Piano Channel */}
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sky-300">{t.pianoTrack}</span>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, pianoMuted: !mixer.pianoMuted })}
              className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${
                mixer.pianoMuted
                  ? 'border-rose-500/70 bg-rose-500/20 text-rose-300'
                  : 'border-slate-700 bg-[#192132] text-slate-300'
              }`}
            >
              M
            </button>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, pianoSolo: !mixer.pianoSolo })}
              className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${
                mixer.pianoSolo
                  ? 'border-amber-500/70 bg-amber-500/20 text-amber-300'
                  : 'border-slate-700 bg-[#192132] text-slate-300'
              }`}
            >
              S
            </button>
            {mixer.pianoMuted ? <VolumeX className="h-3.5 w-3.5 text-slate-500" /> : <Volume2 className="h-3.5 w-3.5 text-sky-400" />}
            <input
              type="range"
              aria-label="Piano Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.pianoVolumeDb}
              onChange={(e) => onChangeMixer({ ...mixer, pianoVolumeDb: Number(e.target.value) })}
              className="w-20 accent-sky-400"
            />
            <button
              type="button"
              onClick={onClearPiano}
              title={t.clearPianoTitle}
              className="rounded border border-slate-700 bg-[#192132] p-1 text-slate-400 hover:border-rose-500/60 hover:text-rose-300"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>

          <div className="h-4 w-px bg-slate-700" />

          {/* Drums Channel */}
          <div className="flex items-center gap-2">
            <span className="font-semibold text-pink-300">{t.drumsTrack}</span>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, drumsMuted: !mixer.drumsMuted })}
              className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${
                mixer.drumsMuted
                  ? 'border-rose-500/70 bg-rose-500/20 text-rose-300'
                  : 'border-slate-700 bg-[#192132] text-slate-300'
              }`}
            >
              M
            </button>
            <button
              type="button"
              onClick={() => onChangeMixer({ ...mixer, drumsSolo: !mixer.drumsSolo })}
              className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${
                mixer.drumsSolo
                  ? 'border-amber-500/70 bg-amber-500/20 text-amber-300'
                  : 'border-slate-700 bg-[#192132] text-slate-300'
              }`}
            >
              S
            </button>
            {mixer.drumsMuted ? <VolumeX className="h-3.5 w-3.5 text-slate-500" /> : <Volume2 className="h-3.5 w-3.5 text-pink-400" />}
            <input
              type="range"
              aria-label="Drums Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.drumsVolumeDb}
              onChange={(e) => onChangeMixer({ ...mixer, drumsVolumeDb: Number(e.target.value) })}
              className="w-20 accent-pink-400"
            />
            <button
              type="button"
              onClick={clearDrums}
              title={t.clearDrumsTitle}
              className="rounded border border-slate-700 bg-[#192132] p-1 text-slate-400 hover:border-rose-500/60 hover:text-rose-300"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        </div>

        <span className="hidden text-[10px] text-slate-400 xl:inline">
          {t.canvasHint}
        </span>
      </div>

      {/* Synchronized Horizontal Drum Grid */}
      <div
        ref={scrollRef}
        onScroll={(e) => onScrollLeftChange(e.currentTarget.scrollLeft)}
        className="relative max-h-[210px] overflow-x-auto overflow-y-auto"
      >
        <div style={{ width: GUTTER_W + totalW }} className="relative">
          {/* Drum Bar Header (FILL flag indicator) */}
          <div className="sticky top-0 z-10 flex border-b border-slate-800 bg-[#111622]">
            <div
              style={{ width: GUTTER_W }}
              className="sticky left-0 z-20 shrink-0 border-r border-slate-800 bg-[#111622] px-1.5 py-0.5 text-[10px] font-semibold text-pink-300"
            >
              GROOVE
            </div>
            <div className="flex" style={{ width: totalW }}>
              {drums.bars.map((bar, barIdx) => (
                <div
                  key={barIdx}
                  style={{ width: pxPerBar }}
                  className="flex items-center justify-between border-r border-slate-800 px-2 py-0.5 text-[10px]"
                >
                  <span className="font-mono-num text-slate-400">Bar {barIdx + 1}</span>
                  <button
                    type="button"
                    onClick={() => toggleFillBar(barIdx)}
                    className={`rounded px-1.5 py-0 text-[9px] font-bold ${
                      bar.is_fill
                        ? 'bg-pink-500/25 text-pink-300 border border-pink-500/50'
                        : 'bg-slate-800/80 text-slate-500 hover:text-slate-300'
                    }`}
                  >
                    {bar.is_fill ? 'Bar_FILL' : t.normalBar}
                  </button>
                </div>
              ))}
            </div>
          </div>

          {/* 9 Drum Class Lanes */}
          <div className="relative">
            {DRUM_LANES.map((lane) => (
              <div key={lane.gmPitch} style={{ height: LANE_H }} className="flex border-b border-slate-800/70">
                <button
                  type="button"
                  onClick={() => onPreviewDrum(lane.gmPitch, 105)}
                  style={{ width: GUTTER_W }}
                  className="sticky left-0 z-10 flex shrink-0 items-center justify-between border-r border-slate-800 bg-[#131926] px-1.5 text-[10px] font-medium text-slate-300 hover:bg-slate-800"
                >
                  <span className="truncate">{lane.short}</span>
                  <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: lane.color }} />
                </button>

                <div className="flex" style={{ width: totalW }}>
                  {drums.bars.map((bar, barIdx) =>
                    Array.from({ length: stepsPerBar }, (_, stepIdx) => {
                      const targetPos = Math.round(stepIdx * stepWidthPos);
                      const hit = bar.hits.find(
                        (h) =>
                          h.gm_pitch === lane.gmPitch &&
                          Math.abs(h.pos - targetPos) < Math.max(2, stepWidthPos / 2),
                      );
                      const isBeat = stepIdx % 4 === 0;
                      const isBarStart = stepIdx === 0;
                      return (
                        <button
                          key={`${barIdx}-${stepIdx}`}
                          type="button"
                          onClick={() => toggleHit(barIdx, stepIdx, lane.gmPitch)}
                          style={{ width: stepW, height: LANE_H - 1 }}
                          className={`flex items-center justify-center border-r transition ${
                            isBarStart
                              ? 'border-slate-700'
                              : isBeat
                                ? 'border-slate-800'
                                : 'border-slate-900/80'
                          } ${stepIdx % 8 < 4 ? 'bg-[#0b101b]' : 'bg-[#0e1422]'} hover:bg-slate-800/70`}
                        >
                          {hit && (
                            <span
                              className="block h-3 w-[75%] rounded-sm shadow-sm"
                              style={{
                                backgroundColor: lane.color,
                                opacity: 0.55 + 0.45 * (hit.velocity / 127),
                              }}
                            />
                          )}
                        </button>
                      );
                    }),
                  )}
                </div>
              </div>
            ))}

            {/* 60 FPS Playhead */}
            <div
              ref={playheadRef}
              style={{ left: GUTTER_W }}
              className="pointer-events-none absolute top-0 bottom-0 z-10 w-0.5 bg-rose-500/90"
            />
          </div>
        </div>
      </div>
    </section>
  );
};
