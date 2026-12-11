import React, { useEffect, useMemo, useRef } from 'react';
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
  onChangeDrums: (drums: DrumPiece) => void;
  onPreviewDrum: (gmPitch: number, velocity?: number) => void;
}

const LANE_H = 20;

function laneFamilyClass(gmPitch: number): string {
  if (gmPitch === 36 || gmPitch === 38) return 'fam-core';
  if (gmPitch === 42 || gmPitch === 46) return 'fam-hats';
  if (gmPitch === 49 || gmPitch === 51) return 'fam-cymbal';
  return 'fam-toms';
}

export const DrumGridCanvas: React.FC<DrumGridCanvasProps> = React.memo(
  ({
    t,
    drums,
    pxPerBar,
    getTransportSeconds,
    barDurationSec,
    isPlaying,
    onChangeDrums,
    onPreviewDrum,
  }) => {
    const playheadRef = useRef<HTMLDivElement>(null);

    const ts = drums.header.time_sig_str || '4/4';
    const gPosPerBar = groovePositionsPerBar(ts);
    const stepsPerBar = ts === '3/4' || ts === '6/8' ? 12 : 16;
    const stepWidthPos = gPosPerBar / stepsPerBar;
    const totalBars = Math.max(1, drums.bars.length);
    const totalW = totalBars * pxPerBar;
    const stepW = pxPerBar / stepsPerBar;

    // Pre-index all drum hits into O(1) lookup Map keyed by `${barIdx}:${stepIdx}:${gmPitch}`
    const hitLookup = useMemo(() => {
      const map = new Map<string, DrumHit>();
      const halfStep = stepWidthPos / 2;
      drums.bars.forEach((bar, barIdx) => {
        for (const hit of bar.hits) {
          const stepIdx = Math.max(
            0,
            Math.min(stepsPerBar - 1, Math.round(hit.pos / stepWidthPos)),
          );
          if (Math.abs(hit.pos - stepIdx * stepWidthPos) <= Math.max(2, halfStep + 1)) {
            map.set(`${barIdx}:${stepIdx}:${hit.gm_pitch}`, hit);
          }
        }
      });
      return map;
    }, [drums.bars, stepWidthPos, stepsPerBar]);

    // GPU-Composited Playhead Synced via translate3d
    useEffect(() => {
      const updatePlayhead = () => {
        if (!playheadRef.current) return;
        const x = barDurationSec > 0 ? (getTransportSeconds() / barDurationSec) * pxPerBar : 0;
        const clamped = Math.max(0, Math.min(totalW, x));
        playheadRef.current.style.transform = `translate3d(${clamped}px, 0, 0)`;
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
      <div className="drum-deck-wrap" style={{ width: STUDIO_GUTTER_W + totalW }}>
        {/* Drum Bar Header with Warm Brass FILL Toggle Badges */}
        <div className="flex items-center border-b border-[#d8b56a]/15 pb-1.5 mb-1">
          <div
            style={{ width: STUDIO_GUTTER_W }}
            className="sticky left-0 z-20 flex shrink-0 items-center justify-end pr-2 bg-[#0a0502] font-mono-num text-[9px] font-bold tracking-wider text-[#d8b56a]"
          >
            DRUM
          </div>
          <div className="flex" style={{ width: totalW }}>
            {drums.bars.map((bar, barIdx) => (
              <div
                key={barIdx}
                style={{ width: pxPerBar }}
                className="flex items-center justify-between px-2 font-mono-num text-[9.5px] text-[#d8b56a]/75"
              >
                <span>BAR {barIdx + 1}</span>
                <button
                  type="button"
                  onClick={() => toggleFillBar(barIdx)}
                  className={
                    bar.is_fill
                      ? 'fill-badge'
                      : 'rounded border border-[#6b4822] bg-[#1a0d06] px-1.5 py-0.5 text-[9px] font-bold text-[#a8906e] hover:border-[#c9a043]'
                  }
                >
                  {bar.is_fill ? t.fillBadge : t.normalBar}
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* 9 GM Drum Step-Sequencer Lanes */}
        <div className="relative">
          {DRUM_LANES.map((lane) => {
            const famClass = laneFamilyClass(lane.gmPitch);
            return (
              <div key={lane.gmPitch} style={{ height: LANE_H }} className="flex items-center">
                <button
                  type="button"
                  onClick={() => onPreviewDrum(lane.gmPitch, 105)}
                  style={{ width: STUDIO_GUTTER_W }}
                  title={lane.label}
                  className="sticky left-0 z-10 flex shrink-0 items-center justify-end bg-[#0a0502] pr-2 font-mono-num text-[9px] font-bold tracking-wider text-[#a8906e] hover:text-[#f5d882]"
                >
                  {lane.short}
                </button>

                <div className="flex items-center gap-[3px] px-[1.5px]" style={{ width: totalW }}>
                  {drums.bars.map((_, barIdx) =>
                    Array.from({ length: stepsPerBar }, (_, stepIdx) => {
                      const hit = hitLookup.get(`${barIdx}:${stepIdx}:${lane.gmPitch}`);
                      const isBarStart = stepIdx === 0 && barIdx > 0;
                      const velNorm = hit ? Math.max(0.45, Math.min(1, hit.velocity / 127)) : 1;

                      return (
                        <button
                          key={`${barIdx}-${stepIdx}`}
                          type="button"
                          aria-label={`${lane.label} Bar ${barIdx + 1} Step ${stepIdx + 1}`}
                          onClick={() => toggleHit(barIdx, stepIdx, lane.gmPitch)}
                          style={{
                            width: Math.max(6, stepW - 3),
                            opacity: hit ? 0.58 + 0.42 * velNorm : undefined,
                          }}
                          className={`drum-pad shrink-0 ${isBarStart ? 'bar-start' : ''} ${
                            hit ? `lit ${famClass}` : ''
                          }`}
                        />
                      );
                    }),
                  )}
                </div>
              </div>
            );
          })}

          <div ref={playheadRef} className="playhead-line" style={{ left: STUDIO_GUTTER_W }} />
        </div>
      </div>
    );
  },
);

DrumGridCanvas.displayName = 'DrumGridCanvas';
