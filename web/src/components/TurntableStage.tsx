import React, { useEffect, useMemo, useRef } from 'react';
import { DISPLAY_PITCH_CLASSES, formatChordLabel } from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import { PianoBar, TimeSigStr } from '../types/music';

interface TurntableStageProps {
  t: TranslationDict;
  isPlaying: boolean;
  loop: boolean;
  metronomeEnabled: boolean;
  bpm: number;
  timeSig: TimeSigStr;
  keyRoot: number;
  keyIsMinor: boolean;
  bars: PianoBar[];
  activeBarIdx: number;
  barDurationSec: number;
  getTransportSeconds: () => number;
  onTogglePlay: () => void;
  onStop: () => void;
  onToggleLoop: () => void;
  onToggleMetronome: () => void;
}

const VU_THRESHOLDS = [0.22, 0.36, 0.5, 0.64, 0.78, 0.9];

export const TurntableStage: React.FC<TurntableStageProps> = React.memo(
  ({
    t,
    isPlaying,
    loop,
    metronomeEnabled,
    bpm,
    timeSig,
    keyRoot,
    keyIsMinor,
    bars,
    activeBarIdx,
    barDurationSec,
    getTransportSeconds,
    onTogglePlay,
    onStop,
    onToggleLoop,
    onToggleMetronome,
  }) => {
    const lcdTextRef = useRef<HTMLSpanElement>(null);
    const vinylChordRef = useRef<HTMLDivElement>(null);
    const vuBarsRef = useRef<(HTMLSpanElement | null)[]>([]);

    const keyLabel = useMemo(() => {
      const rootName = DISPLAY_PITCH_CLASSES[((keyRoot % 12) + 12) % 12] ?? 'C';
      return `${rootName} ${keyIsMinor ? 'MIN' : 'MAJ'}`;
    }, [keyRoot, keyIsMinor]);

    const barChords = useMemo(
      () =>
        bars.map((b) => {
          const ch = b.chords?.[0];
          return ch && ch.root !== null && ch.quality ? formatChordLabel(ch) : '—';
        }),
      [bars],
    );

    const idleChord = barChords[Math.min(activeBarIdx, Math.max(0, barChords.length - 1))] ?? '—';

    // Reset LCD & VU cleanly when stopped or static parameters change while paused
    useEffect(() => {
      if (!isPlaying) {
        if (lcdTextRef.current) {
          lcdTextRef.current.textContent = `001.1 | ${bpm} BPM | ${timeSig}`;
        }
        if (vinylChordRef.current) {
          vinylChordRef.current.textContent = idleChord;
        }
        for (const el of vuBarsRef.current) {
          if (el) {
            el.style.transform = 'scaleY(0.28)';
            el.className = 'vu-bar';
          }
        }
      }
    }, [isPlaying, bpm, timeSig, idleChord]);

    // Isolated ~24 Hz DOM-ref playback loop — ZERO React re-renders of <App />!
    useEffect(() => {
      if (!isPlaying) return;
      const beatsPerBar = timeSig === '3/4' || timeSig === '6/8' ? 3 : 4;
      const totalBars = Math.max(1, barChords.length);
      let rafId = 0;
      let lastUpdateTs = 0;
      let prevLcd = '';
      let prevChord = '';

      const tick = (now: number) => {
        if (now - lastUpdateTs >= 40) {
          lastUpdateTs = now;
          const sec = getTransportSeconds();
          const rawBarFloat = barDurationSec > 0 ? sec / barDurationSec : 0;
          const barIdx = Math.floor(rawBarFloat) % totalBars;
          const beatNum = Math.floor((rawBarFloat - Math.floor(rawBarFloat)) * beatsPerBar) + 1;
          const nextLcd = `${String(barIdx + 1).padStart(3, '0')}.${beatNum} | ${bpm} BPM | ${timeSig}`;
          if (lcdTextRef.current && nextLcd !== prevLcd) {
            lcdTextRef.current.textContent = nextLcd;
            prevLcd = nextLcd;
          }

          const nextChord = barChords[barIdx] ?? '—';
          if (vinylChordRef.current && nextChord !== prevChord) {
            vinylChordRef.current.textContent = nextChord;
            prevChord = nextChord;
          }

          const beatPhase = ((rawBarFloat - Math.floor(rawBarFloat)) * beatsPerBar) % 1;
          const energy = Math.max(0.22, 1 - beatPhase * 0.72);
          for (let i = 0; i < VU_THRESHOLDS.length; i += 1) {
            const el = vuBarsRef.current[i];
            if (!el) continue;
            const threshold = VU_THRESHOLDS[i];
            const lit = energy >= threshold;
            const scale = lit ? Math.max(0.32, Math.min(1, energy + 0.12 - i * 0.05)) : 0.28;
            el.style.transform = `scaleY(${scale.toFixed(2)})`;
            el.className = lit ? (i >= 4 ? 'vu-bar on-gold' : 'vu-bar on-green') : 'vu-bar';
          }
        }
        rafId = requestAnimationFrame(tick);
      };

      rafId = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(rafId);
    }, [isPlaying, bpm, timeSig, barDurationSec, barChords, getTransportSeconds]);

    return (
      <div className="vinyl-column">
        <div className="turntable-stage">
          <div className="platter-bezel">
            <div className="platter-well">
              <div className={`vinyl-disc ${isPlaying ? 'playing' : ''}`}>
                <div className="vinyl-label">
                  <div className="label-brand">{t.sideALabel}</div>
                  <div className="label-chord" ref={vinylChordRef}>
                    {idleChord}
                  </div>
                  <div className="label-meta">
                    {bpm} BPM · {keyLabel} · 33⅓ RPM
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="vinyl-sheen" aria-hidden="true" />

          {/* Articulated Brushed-Brass & Ebony Tonearm SVG */}
          <svg
            className={`tonearm-assembly ${isPlaying ? 'engaged' : ''}`}
            viewBox="0 0 148 290"
            fill="none"
            aria-hidden="true"
          >
            <defs>
              <radialGradient id="ccGimbalGrad" cx="35%" cy="30%" r="70%">
                <stop offset="0%" stopColor="#f8e39d" />
                <stop offset="55%" stopColor="#c99d3e" />
                <stop offset="100%" stopColor="#614210" />
              </radialGradient>
              <linearGradient id="ccArmTubeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#8b621c" />
                <stop offset="38%" stopColor="#f7e29a" />
                <stop offset="72%" stopColor="#c99d3e" />
                <stop offset="100%" stopColor="#6b4a12" />
              </linearGradient>
            </defs>
            <circle cx="108" cy="40" r="28" fill="#180c06" stroke="#c99d3e" strokeWidth="2" />
            <circle cx="108" cy="40" r="21" fill="url(#ccGimbalGrad)" stroke="#4c330c" strokeWidth="1.2" />
            <circle cx="108" cy="40" r="8" fill="#2a1a07" stroke="#f7e29a" strokeWidth="1.2" />
            <rect
              x="99"
              y="6"
              width="18"
              height="14"
              rx="3"
              fill="url(#ccArmTubeGrad)"
              stroke="#4c330c"
              strokeWidth="1"
            />
            <path
              d="M108 40 L99 178 C98 205 90 222 72 240"
              stroke="#1a0f05"
              strokeWidth="10.5"
              strokeLinecap="round"
            />
            <path
              d="M108 40 L99 178 C98 205 90 222 72 240"
              stroke="url(#ccArmTubeGrad)"
              strokeWidth="7"
              strokeLinecap="round"
            />
            <rect
              x="65"
              y="232"
              width="13"
              height="8"
              rx="1.5"
              transform="rotate(42 71 236)"
              fill="#f5de93"
              stroke="#53380c"
              strokeWidth="0.9"
            />
            <path d="M68 238 L46 262 L58 272 L80 248 Z" fill="#160f0b" stroke="#d8b56a" strokeWidth="1.2" />
            <path d="M51 258 L39 254" stroke="#f5de93" strokeWidth="2.2" strokeLinecap="round" />
            <circle cx="52" cy="264" r="2.2" fill="#5eead4" />
          </svg>
        </div>

        {/* Machined Brass Transport Knobs + VFD LCD Readout + 6-Bar VU */}
        <div className="transport-console">
          <div className="knob-group">
            <button
              type="button"
              data-testid="play-btn"
              onClick={onTogglePlay}
              title={`${t.play} / ${t.pause} (Space)`}
              aria-label={isPlaying ? t.pause : t.play}
              className={`brass-knob primary ${isPlaying ? 'active' : ''}`}
            >
              {isPlaying ? (
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <rect x="6" y="5" width="4.5" height="14" rx="1" />
                  <rect x="13.5" y="5" width="4.5" height="14" rx="1" />
                </svg>
              ) : (
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <polygon points="6,4 20,12 6,20" />
                </svg>
              )}
            </button>

            <button
              type="button"
              onClick={onStop}
              title={t.stopTitle}
              aria-label={t.stopTitle}
              className="brass-knob"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="5" y="5" width="14" height="14" rx="2" />
              </svg>
            </button>

            <button
              type="button"
              onClick={onToggleLoop}
              title={t.loopTitle}
              aria-label={t.loopTitle}
              className={`brass-knob ${loop ? 'active-ring' : ''}`}
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polyline points="17 1 21 5 17 9" />
                <path d="M3 11V9a4 4 0 0 1 4-4h14" />
                <polyline points="7 23 3 19 7 15" />
                <path d="M21 13v2a4 4 0 0 1-4 4H3" />
              </svg>
            </button>

            <button
              type="button"
              onClick={onToggleMetronome}
              title={t.clickLabel}
              aria-label={t.clickLabel}
              className={`brass-knob ${metronomeEnabled ? 'active-ring' : ''}`}
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 3l6 17H6L12 3z" />
                <line x1="12" y1="15" x2="17" y2="8" />
              </svg>
            </button>
          </div>

          <div className="lcd-readout">
            <span ref={lcdTextRef}>
              001.1 | {bpm} BPM | {timeSig}
            </span>
            <div className="vu-meter" aria-hidden="true">
              {VU_THRESHOLDS.map((_, i) => (
                <span
                  key={i}
                  ref={(el) => {
                    vuBarsRef.current[i] = el;
                  }}
                  className="vu-bar"
                />
              ))}
            </div>
          </div>
        </div>
      </div>
    );
  },
);

TurntableStage.displayName = 'TurntableStage';
