import React, { useEffect, useRef } from 'react';
import { DRUM_LANES, groovePositionsPerBar } from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import { DrumHit, DrumPiece } from '../types/music';
import { STUDIO_GUTTER_W } from './PianoRollCanvas';

interface DrumGridCanvasProps {
  t: TranslationDict;
  drums: DrumPiece;
  pxPerBar: number;
  getTransportSeconds: () => number;
  barDurationSec: number;
  isPlaying: boolean;
  scrollLeft: number;
  onScrollLeftChange: (left: number) => void;
  onChangeDrums: (drums: DrumPiece) => void;
  onPreviewDrum: (gmPitch: number, velocity?: number) => void;
}

const LANE_H = 22;

export const DrumGridCanvas: React.FC<DrumGridCanvasProps> = ({
  t,
  drums,
  pxPerBar,
  getTransportSeconds,
  barDurationSec,
  isPlaying,
  scrollLeft,
  onScrollLeftChange,
  onChangeDrums,
  onPreviewDrum,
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

  return (
    <section className="card-3d flex shrink-0 flex-col overflow-hidden">
      {/* Synchronized Horizontal 3D Step-Sequencer Drum Grid */}
      <div
        ref={scrollRef}
        onScroll={(e) => onScrollLeftChange(e.currentTarget.scrollLeft)}
        className="relative max-h-[234px] overflow-x-auto overflow-y-auto bg-[#FAFBFD]"
      >
        <div style={{ width: STUDIO_GUTTER_W + totalW }} className="relative">
          {/* Sticky Drum Bar Header with Crisp 3D FILL Badges */}
          <div className="sticky top-0 z-20 flex border-b border-slate-200/90 bg-white/95 backdrop-blur-md">
            <div
              style={{ width: STUDIO_GUTTER_W }}
              className="sticky left-0 z-30 flex shrink-0 items-center justify-center gap-1 border-r border-slate-200/90 bg-white/95 px-1.5 py-1.5 text-[9px] font-extrabold tracking-wider text-rose-500"
            >
              <span className="h-2 w-2 rounded-full bg-[#F46B6B]" />
              <span>DRUM</span>
            </div>

            <div className="flex" style={{ width: totalW }}>
              {drums.bars.map((bar, barIdx) => (
                <div
                  key={barIdx}
                  style={{ width: pxPerBar }}
                  className="flex items-center justify-between border-r border-slate-200/80 px-2.5 py-1 text-[10px]"
                >
                  <span className="font-mono-num font-bold text-slate-500">Bar {barIdx + 1}</span>
                  <button
                    type="button"
                    onClick={() => toggleFillBar(barIdx)}
                    className={`rounded-full px-2.5 py-0.5 text-[9px] font-extrabold tracking-wide transition ${
                      bar.is_fill
                        ? 'btn-3d-drum'
                        : 'btn-3d-soft text-slate-400 hover:text-slate-600'
                    }`}
                  >
                    {bar.is_fill ? t.fillBadge : t.normalBar}
                  </button>
                </div>
              ))}
            </div>
          </div>

          {/* 9 Tactile GM Drum Step-Sequencer Lanes */}
          <div className="relative">
            {DRUM_LANES.map((lane) => (
              <div
                key={lane.gmPitch}
                style={{ height: LANE_H }}
                className="flex border-b border-slate-200/65 last:border-b-0"
              >
                <button
                  type="button"
                  onClick={() => onPreviewDrum(lane.gmPitch, 105)}
                  style={{ width: STUDIO_GUTTER_W }}
                  title={lane.label}
                  className="sticky left-0 z-10 flex shrink-0 items-center justify-between border-r border-slate-200/90 bg-white/95 px-2 text-[10px] font-extrabold tracking-tight text-slate-600 transition hover:bg-rose-50/70 hover:text-rose-700"
                >
                  <span className="font-mono-num truncate">{lane.short}</span>
                  <span
                    className="h-2 w-2 shrink-0 rounded-full shadow-xs"
                    style={{ background: `linear-gradient(135deg, ${lane.color}, ${lane.colorEnd})` }}
                  />
                </button>

                <div className="flex items-center" style={{ width: totalW }}>
                  {drums.bars.map((bar, barIdx) =>
                    Array.from({ length: stepsPerBar }, (_, stepIdx) => {
                      const targetPos = Math.round(stepIdx * stepWidthPos);
                      const hit = bar.hits.find(
                        (h) =>
                          h.gm_pitch === lane.gmPitch &&
                          Math.abs(h.pos - targetPos) < Math.max(2, stepWidthPos / 2),
                      );
                      const isBarStart = stepIdx === 0;
                      const isBeatGroupAlt = stepIdx % 8 >= 4;
                      const velNorm = hit ? Math.max(0.35, Math.min(1, hit.velocity / 127)) : 0;

                      return (
                        <button
                          key={`${barIdx}-${stepIdx}`}
                          type="button"
                          aria-label={`${lane.label} Bar ${barIdx + 1} Step ${stepIdx + 1}`}
                          onClick={() => toggleHit(barIdx, stepIdx, lane.gmPitch)}
                          style={{ width: stepW, height: LANE_H }}
                          className={`flex items-center justify-center p-[2.5px] transition ${
                            isBarStart ? 'border-l border-slate-300/90 first:border-l-0' : ''
                          } ${isBeatGroupAlt ? 'bg-slate-100/55' : 'bg-white/40'} hover:bg-indigo-50/60`}
                        >
                          {hit ? (
                            <span
                              className="block h-[14px] w-full max-w-[14px] rounded-[5px] transition-transform hover:scale-110"
                              style={{
                                background: `linear-gradient(145deg, ${lane.color} 0%, ${lane.colorEnd} 100%)`,
                                opacity: 0.58 + 0.42 * velNorm,
                                boxShadow: `inset 0 1px 0 rgba(255,255,255,0.6), 0 2px 5px -1px ${lane.color}66, 0 1.5px 0 rgba(15,23,42,0.18)`,
                              }}
                            />
                          ) : (
                            <span className="block h-[13px] w-full max-w-[13px] rounded-[4px] bg-slate-200/60 shadow-[inset_0_1px_2px_rgba(15,23,42,0.07)] transition hover:bg-indigo-200/70" />
                          )}
                        </button>
                      );
                    }),
                  )}
                </div>
              </div>
            ))}

            {/* 60 FPS Synchronized Sky-Cyan Playhead */}
            <div
              ref={playheadRef}
              style={{ left: STUDIO_GUTTER_W }}
              className="pointer-events-none absolute top-0 bottom-0 z-10 w-[2.5px] bg-[#0EA5E9] shadow-[0_0_8px_rgba(14,165,233,0.6)]"
            />
          </div>
        </div>
      </div>
    </section>
  );
};
