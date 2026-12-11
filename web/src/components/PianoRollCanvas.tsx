import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CHORD_QUALITIES,
  DISPLAY_PITCH_CLASSES,
  formatChordLabel,
  harmoniaPositionsPerBar,
} from '../data/presets';
import { TranslationDict } from '../i18n/translations';
import { AiMode, ChordEvent, PianoNote, PianoPiece } from '../types/music';

interface PianoRollCanvasProps {
  t: TranslationDict;
  piano: PianoPiece;
  pxPerBar: number;
  rowH: number;
  aiMode: AiMode;
  infillStartBar: number;
  infillEndBar: number;
  getTransportSeconds: () => number;
  barDurationSec: number;
  isPlaying: boolean;
  onChangeBars: (bars: PianoPiece['bars']) => void;
  onSeekSeconds: (sec: number) => void;
  onPreviewNote: (pitch: number, velocity?: number) => void;
  onPreviewChord: (rootPc: number, quality: string) => void;
  onSelectInfillBar: (barIdx: number) => void;
}

const MIN_PITCH = 21; // A0
const MAX_PITCH = 108; // C8
const NUM_KEYS = MAX_PITCH - MIN_PITCH + 1;
export const STUDIO_GUTTER_W = 58;
const BLACK_PCS = new Set([1, 3, 6, 8, 10]);
const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];

function isBlackKey(pitch: number): boolean {
  return BLACK_PCS.has(pitch % 12);
}

function pitchToLabel(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${NOTE_NAMES[pitch % 12]}${octave}`;
}

function pitchToRow(pitch: number): number {
  return MAX_PITCH - pitch;
}

function rowToPitch(row: number): number {
  return Math.max(MIN_PITCH, Math.min(MAX_PITCH, MAX_PITCH - row));
}

function qualityDisplayLabel(q: string): string {
  if (q === 'maj') return 'Maj';
  if (q === 'min') return 'Min';
  if (q === 'maj7') return 'Maj7';
  if (q === 'min7') return 'Min7';
  if (q === 'dim') return 'Dim';
  if (q === 'sus4') return 'Sus4';
  return q;
}

interface SelectedNoteRef {
  barIdx: number;
  noteIdx: number;
}

interface HoverCell {
  barIdx: number;
  snapPos: number;
  pitch: number;
}

type DragState =
  | {
      kind: 'move';
      barIdx: number;
      noteIdx: number;
      origNote: PianoNote;
      startX: number;
      startY: number;
      lastPreviewPitch: number;
    }
  | {
      kind: 'resize';
      barIdx: number;
      noteIdx: number;
      origNote: PianoNote;
      startX: number;
    };

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = React.memo(
  ({
    t,
    piano,
    pxPerBar,
    rowH,
    aiMode,
    infillStartBar,
    infillEndBar,
    getTransportSeconds,
    barDurationSec,
    isPlaying,
    onChangeBars,
    onSeekSeconds,
    onPreviewNote,
    onPreviewChord,
    onSelectInfillBar,
  }) => {
    const scrollContainerRef = useRef<HTMLDivElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const playheadRef = useRef<HTMLDivElement>(null);
    const chordPopoverRef = useRef<HTMLDivElement>(null);
    const hoverCellRef = useRef<HoverCell | null>(null);
    const hoverDrawRafRef = useRef<number>(0);

    const [selected, setSelected] = useState<SelectedNoteRef | null>(null);
    const [chordEditorBar, setChordEditorBar] = useState<number | null>(null);
    const [activeKeyPitch, setActiveKeyPitch] = useState<number | null>(null);
    const [cursorStyle, setCursorStyle] = useState<'crosshair' | 'grab' | 'ew-resize'>('crosshair');
    const dragRef = useRef<DragState | null>(null);
    const lastNoteSignatureRef = useRef<string>('');

    const posPerBar = harmoniaPositionsPerBar(piano.header.time_sig_str);
    const totalBars = Math.max(1, piano.bars.length);
    const totalW = totalBars * pxPerBar;
    const totalH = NUM_KEYS * rowH;

    // Auto-center vertical scroll around active notes (~C3..C6 window)
    useEffect(() => {
      const el = scrollContainerRef.current;
      if (!el) return;
      const allPitches = piano.bars.flatMap((b) => b.notes.map((n) => n.pitch));
      const sig = `${allPitches.length}:${allPitches[0] ?? 60}:${allPitches[allPitches.length - 1] ?? 60}`;
      if (sig === lastNoteSignatureRef.current && lastNoteSignatureRef.current !== '') return;
      lastNoteSignatureRef.current = sig;

      let centerPitch = 65; // F4 -> centers C3..C6 cleanly inside compact deck
      if (allPitches.length > 0) {
        const sorted = [...allPitches].sort((a, b) => a - b);
        centerPitch = sorted[Math.floor(sorted.length / 2)];
      }
      const visibleGridH = Math.max(160, el.clientHeight);
      const centerY = pitchToRow(centerPitch) * rowH;
      el.scrollTop = Math.max(0, centerY - visibleGridH / 2);
    }, [piano.bars, rowH]);

    // Outside click closes roll chord popover
    useEffect(() => {
      if (chordEditorBar === null) return;
      const onPointerDown = (e: MouseEvent) => {
        if (chordPopoverRef.current && !chordPopoverRef.current.contains(e.target as Node)) {
          const targetEl = e.target as HTMLElement | null;
          if (!targetEl?.closest('[data-roll-chord-pill="true"]')) {
            setChordEditorBar(null);
          }
        }
      };
      window.addEventListener('mousedown', onPointerDown);
      return () => window.removeEventListener('mousedown', onPointerDown);
    }, [chordEditorBar]);

    // Delete / Backspace removes selected note; Escape clears selection & popover
    useEffect(() => {
      const onKeyDown = (e: KeyboardEvent) => {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
        if (e.key === 'Escape') {
          if (chordEditorBar !== null || selected !== null) {
            setChordEditorBar(null);
            setSelected(null);
          }
          return;
        }
        if ((e.key === 'Delete' || e.key === 'Backspace') && selected) {
          e.preventDefault();
          const nextBars = piano.bars.map((b, bIdx) =>
            bIdx === selected.barIdx
              ? { ...b, notes: b.notes.filter((_, nIdx) => nIdx !== selected.noteIdx) }
              : b,
          );
          setSelected(null);
          onChangeBars(nextBars);
        }
      };
      window.addEventListener('keydown', onKeyDown);
      return () => window.removeEventListener('keydown', onKeyDown);
    }, [selected, chordEditorBar, piano.bars, onChangeBars]);

    // Batched Dark-Lacquered Canvas Renderer (Zero shadowBlur, DPR capped <= 2, ZERO playback calls!)
    const drawCanvas = useCallback(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(totalW * dpr);
      const targetH = Math.round(totalH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Instrumentation counter for performance audit verification (0 redraws during playback)
      (window as unknown as { __CC_PIANO_DRAWS__?: number }).__CC_PIANO_DRAWS__ =
        ((window as unknown as { __CC_PIANO_DRAWS__?: number }).__CC_PIANO_DRAWS__ ?? 0) + 1;

      ctx.save();
      ctx.scale(dpr, dpr);

      // 1. Base dark espresso roll fill + subtle ebony black-key rows
      ctx.fillStyle = '#120804';
      ctx.fillRect(0, 0, totalW, totalH);

      ctx.fillStyle = '#0c0502';
      for (let row = 0; row < NUM_KEYS; row += 1) {
        if (isBlackKey(rowToPitch(row))) {
          ctx.fillRect(0, row * rowH, totalW, rowH);
        }
      }

      // Batched horizontal octave C-lines vs normal pitch rows
      ctx.strokeStyle = 'rgba(216, 181, 106, 0.22)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      for (let row = 0; row < NUM_KEYS; row += 1) {
        if (rowToPitch(row) % 12 === 0) {
          const y = (row + 1) * rowH;
          ctx.moveTo(0, y);
          ctx.lineTo(totalW, y);
        }
      }
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255, 228, 178, 0.055)';
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      for (let row = 0; row < NUM_KEYS; row += 1) {
        if (rowToPitch(row) % 12 !== 0) {
          const y = (row + 1) * rowH;
          ctx.moveTo(0, y);
          ctx.lineTo(totalW, y);
        }
      }
      ctx.stroke();

      // 2. Vertical bar / beat divisions + Infill highlight
      const beatsPerBar = piano.header.time_sig_str === '3/4' || piano.header.time_sig_str === '6/8' ? 3 : 4;
      const subPerBar = beatsPerBar * 2;

      if (aiMode === 'infill') {
        ctx.fillStyle = 'rgba(245, 216, 130, 0.08)';
        for (let b = 0; b < totalBars; b += 1) {
          if (b >= infillStartBar && b <= infillEndBar) {
            ctx.fillRect(b * pxPerBar, 0, pxPerBar, totalH);
          }
        }
      }

      // Bar lines
      ctx.strokeStyle = 'rgba(216, 181, 106, 0.36)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let b = 0; b < totalBars; b += 1) {
        const bx = b * pxPerBar;
        ctx.moveTo(bx, 0);
        ctx.lineTo(bx, totalH);
      }
      ctx.stroke();

      // Beat & sub-beat lines batched
      ctx.strokeStyle = 'rgba(216, 181, 106, 0.09)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (let b = 0; b < totalBars; b += 1) {
        const bx = b * pxPerBar;
        for (let s = 1; s < subPerBar; s += 1) {
          if (s % 2 === 0) {
            const sx = bx + (s / subPerBar) * pxPerBar;
            ctx.moveTo(sx, 0);
            ctx.lineTo(sx, totalH);
          }
        }
      }
      ctx.stroke();

      // 3. Soft Hover Cell Highlight (from ref — zero React state re-renders!)
      const hoverCell = hoverCellRef.current;
      if (hoverCell && !dragRef.current) {
        const hx = hoverCell.barIdx * pxPerBar + (hoverCell.snapPos / posPerBar) * pxPerBar;
        const hw = Math.max(12, (12 / posPerBar) * pxPerBar);
        const hy = pitchToRow(hoverCell.pitch) * rowH + 1.5;
        const hh = Math.max(6, rowH - 3);
        ctx.fillStyle = 'rgba(245, 216, 130, 0.14)';
        ctx.strokeStyle = 'rgba(245, 216, 130, 0.48)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(hx, hy, hw, hh, 5);
        ctx.fill();
        ctx.stroke();
      }

      // 4. Luminous Mother-of-Pearl 3D Note Capsules (zero shadowBlur!)
      piano.bars.forEach((bar, bIdx) => {
        const bx = bIdx * pxPerBar;
        bar.notes.forEach((note, nIdx) => {
          const nx = bx + (note.pos / posPerBar) * pxPerBar + 0.5;
          const nw = Math.max(13, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar - 1);
          const ny = pitchToRow(note.pitch) * rowH + 1.5;
          const nh = Math.max(9, rowH - 3);
          const radius = Math.min(6, nh / 2);
          const isSel = selected?.barIdx === bIdx && selected?.noteIdx === nIdx;
          const velNorm = Math.min(1, Math.max(0.25, note.velocity / 127));

          // Crisp 1.5px dark drop-offset (replaces expensive Gaussian shadowBlur!)
          ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
          ctx.beginPath();
          ctx.roundRect(nx, ny + 1.5, nw, nh, radius);
          ctx.fill();

          if (isSel) {
            ctx.fillStyle = '#5eead4';
          } else {
            // Velocity-driven luminous pearl -> champagne tint
            const light = Math.round(78 + velNorm * 17);
            ctx.fillStyle = velNorm > 0.72 ? `hsl(42, 65%, ${light}%)` : `hsl(150, 26%, ${light}%)`;
          }
          ctx.beginPath();
          ctx.roundRect(nx, ny, nw, nh, radius);
          ctx.fill();

          ctx.strokeStyle = isSel ? '#99f6e4' : 'rgba(255, 248, 226, 0.92)';
          ctx.lineWidth = isSel ? 1.4 : 0.85;
          ctx.stroke();

          // Top specular rim
          ctx.fillStyle = 'rgba(255, 255, 255, 0.62)';
          ctx.beginPath();
          ctx.roundRect(nx + 2, ny + 1, Math.max(4, nw - 4), Math.max(2, nh * 0.26), 2);
          ctx.fill();

          // Pitch label inside wider capsules
          if (nw >= 24 && nh >= 9) {
            ctx.fillStyle = '#151008';
            ctx.font = `700 ${Math.min(10, Math.max(8, Math.floor(nh * 0.72)))}px "JetBrains Mono", monospace`;
            ctx.textBaseline = 'middle';
            ctx.fillText(pitchToLabel(note.pitch), nx + 4.5, ny + nh / 2 + 0.5, nw - 8);
          }
        });
      });

      ctx.restore();
    }, [
      piano.bars,
      piano.header.time_sig_str,
      totalW,
      totalH,
      totalBars,
      pxPerBar,
      rowH,
      posPerBar,
      aiMode,
      infillStartBar,
      infillEndBar,
      selected,
    ]);

    // Draw ONLY on data/zoom/selection change — NEVER on 60 FPS playback!
    useEffect(() => {
      drawCanvas();
    }, [drawCanvas]);

    // GPU-Composited Playhead Overlay (`translate3d`) — Zero Canvas Redraws!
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

    const scheduleHoverDraw = useCallback(() => {
      if (hoverDrawRafRef.current) return;
      hoverDrawRafRef.current = requestAnimationFrame(() => {
        hoverDrawRafRef.current = 0;
        drawCanvas();
      });
    }, [drawCanvas]);

    useEffect(
      () => () => {
        if (hoverDrawRafRef.current) cancelAnimationFrame(hoverDrawRafRef.current);
      },
      [],
    );

    const hitTestNote = useCallback(
      (x: number, y: number): { barIdx: number; noteIdx: number; note: PianoNote; onRightEdge: boolean } | null => {
        const pitch = rowToPitch(Math.floor(y / rowH));
        for (let bIdx = 0; bIdx < piano.bars.length; bIdx += 1) {
          const bx = bIdx * pxPerBar;
          const notes = piano.bars[bIdx].notes;
          for (let nIdx = notes.length - 1; nIdx >= 0; nIdx -= 1) {
            const note = notes[nIdx];
            if (note.pitch !== pitch) continue;
            const nx = bx + (note.pos / posPerBar) * pxPerBar;
            const nw = Math.max(13, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar);
            if (x >= nx - 2 && x <= nx + nw + 4) {
              return { barIdx: bIdx, noteIdx: nIdx, note, onRightEdge: x >= nx + nw - 7 };
            }
          }
        }
        return null;
      },
      [piano.bars, pxPerBar, rowH, posPerBar],
    );

    const canvasCoords = (e: React.MouseEvent<HTMLCanvasElement>): { x: number; y: number } => {
      const rect = e.currentTarget.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
      const { x, y } = canvasCoords(e);
      const hit = hitTestNote(x, y);

      if (e.button === 2 && hit) {
        e.preventDefault();
        const nextBars = piano.bars.map((b, bIdx) =>
          bIdx === hit.barIdx ? { ...b, notes: b.notes.filter((_, idx) => idx !== hit.noteIdx) } : b,
        );
        setSelected(null);
        onChangeBars(nextBars);
        return;
      }

      if (hit) {
        setSelected({ barIdx: hit.barIdx, noteIdx: hit.noteIdx });
        onPreviewNote(hit.note.pitch, hit.note.velocity);
        dragRef.current = hit.onRightEdge
          ? { kind: 'resize', barIdx: hit.barIdx, noteIdx: hit.noteIdx, origNote: { ...hit.note }, startX: x }
          : {
              kind: 'move',
              barIdx: hit.barIdx,
              noteIdx: hit.noteIdx,
              origNote: { ...hit.note },
              startX: x,
              startY: y,
              lastPreviewPitch: hit.note.pitch,
            };
        return;
      }

      const barIdx = Math.max(0, Math.min(totalBars - 1, Math.floor(x / pxPerBar)));
      const rawPos = ((x - barIdx * pxPerBar) / pxPerBar) * posPerBar;
      const snapPos = Math.max(0, Math.min(posPerBar - 6, Math.floor(rawPos / 6) * 6));
      const pitch = rowToPitch(Math.floor(y / rowH));
      const newNote: PianoNote = { pos: snapPos, pitch, velocity: 88, duration_ticks: 12 };
      const nextBars = piano.bars.map((b, idx) => (idx === barIdx ? { ...b, notes: [...b.notes, newNote] } : b));
      setSelected({ barIdx, noteIdx: nextBars[barIdx].notes.length - 1 });
      onPreviewNote(pitch, 88);
      onChangeBars(nextBars);
    };

    const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
      const { x, y } = canvasCoords(e);
      const drag = dragRef.current;

      if (!drag) {
        const hit = hitTestNote(x, y);
        const nextCursor = hit ? (hit.onRightEdge ? 'ew-resize' : 'grab') : 'crosshair';
        if (nextCursor !== cursorStyle) setCursorStyle(nextCursor);
        if (hit) {
          if (hoverCellRef.current) {
            hoverCellRef.current = null;
            scheduleHoverDraw();
          }
        } else {
          const barIdx = Math.max(0, Math.min(totalBars - 1, Math.floor(x / pxPerBar)));
          const rawPos = ((x - barIdx * pxPerBar) / pxPerBar) * posPerBar;
          const snapPos = Math.max(0, Math.min(posPerBar - 6, Math.floor(rawPos / 6) * 6));
          const pitch = rowToPitch(Math.floor(y / rowH));
          const cur = hoverCellRef.current;
          if (!cur || cur.barIdx !== barIdx || cur.snapPos !== snapPos || cur.pitch !== pitch) {
            hoverCellRef.current = { barIdx, snapPos, pitch };
            scheduleHoverDraw();
          }
        }
        return;
      }

      if (drag.kind === 'resize') {
        const deltaTicks = Math.round((((x - drag.startX) / pxPerBar) * posPerBar) / 3) * 3;
        const newDur = Math.max(6, Math.min(posPerBar * 2, drag.origNote.duration_ticks + deltaTicks));
        const nextBars = piano.bars.map((b, bIdx) =>
          bIdx === drag.barIdx
            ? {
                ...b,
                notes: b.notes.map((n, nIdx) => (nIdx === drag.noteIdx ? { ...n, duration_ticks: newDur } : n)),
              }
            : b,
        );
        onChangeBars(nextBars);
        return;
      }

      const deltaPos = Math.round((((x - drag.startX) / pxPerBar) * posPerBar) / 3) * 3;
      const deltaRows = Math.round((y - drag.startY) / rowH);
      const newPitch = Math.max(MIN_PITCH, Math.min(MAX_PITCH, drag.origNote.pitch - deltaRows));
      const absPos = drag.barIdx * posPerBar + drag.origNote.pos + deltaPos;
      const clampedAbs = Math.max(0, Math.min(totalBars * posPerBar - 3, absPos));
      const targetBar = Math.floor(clampedAbs / posPerBar);
      const targetPos = clampedAbs % posPerBar;

      if (newPitch !== drag.lastPreviewPitch) {
        drag.lastPreviewPitch = newPitch;
        onPreviewNote(newPitch, drag.origNote.velocity);
      }

      if (targetBar === drag.barIdx) {
        const nextBars = piano.bars.map((b, bIdx) =>
          bIdx === drag.barIdx
            ? {
                ...b,
                notes: b.notes.map((n, nIdx) =>
                  nIdx === drag.noteIdx ? { ...n, pos: targetPos, pitch: newPitch } : n,
                ),
              }
            : b,
        );
        onChangeBars(nextBars);
      } else {
        const movedNote: PianoNote = { ...drag.origNote, pos: targetPos, pitch: newPitch };
        const nextBars = piano.bars.map((b, bIdx) => {
          if (bIdx === drag.barIdx) return { ...b, notes: b.notes.filter((_, idx) => idx !== drag.noteIdx) };
          if (bIdx === targetBar) return { ...b, notes: [...b.notes, movedNote] };
          return b;
        });
        const newNoteIdx = nextBars[targetBar].notes.length - 1;
        dragRef.current = {
          ...drag,
          barIdx: targetBar,
          noteIdx: newNoteIdx,
          origNote: movedNote,
          startX: x,
          startY: y,
        };
        setSelected({ barIdx: targetBar, noteIdx: newNoteIdx });
        onChangeBars(nextBars);
      }
    };

    const handleMouseUp = () => {
      dragRef.current = null;
    };

    const updateBarChord = (barIdx: number, chord: ChordEvent, closeAfter = false) => {
      const nextBars = piano.bars.map((b, idx) =>
        idx === barIdx ? { ...b, chords: chord.root === null ? [] : [chord] } : b,
      );
      onChangeBars(nextBars);
      if (chord.root !== null && chord.quality) {
        onPreviewChord(chord.root, chord.quality);
      }
      if (closeAfter) {
        setChordEditorBar(null);
      }
    };

    const activeChordObj = useMemo(() => {
      if (chordEditorBar === null) return null;
      return piano.bars[chordEditorBar]?.chords?.[0] ?? { pos: 0, root: null, quality: null };
    }, [chordEditorBar, piano.bars]);

    return (
      <div className="relative border-b border-[#d8b56a]/22">
        {/* Chord-Synced Bar Header & Scrub Ruler */}
        <div
          className="roll-chord-strip cursor-pointer select-none"
          style={{ width: STUDIO_GUTTER_W + totalW }}
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = Math.max(0, e.clientX - rect.left - STUDIO_GUTTER_W);
            onSeekSeconds((relX / pxPerBar) * barDurationSec);
          }}
        >
          <div
            style={{ width: STUDIO_GUTTER_W }}
            className="sticky left-0 z-20 flex shrink-0 items-center justify-center border-r border-[#d8b56a]/25 bg-[#100804] font-mono-num text-[9px] font-bold tracking-wider text-[#d8b56a]"
          >
            BARS
          </div>
          {piano.bars.map((bar, idx) => {
            const ch = bar.chords?.[0];
            const hasChord = Boolean(ch && ch.root !== null && ch.quality);
            const isInfill = aiMode === 'infill' && idx >= infillStartBar && idx <= infillEndBar;
            return (
              <div
                key={idx}
                style={{ width: pxPerBar }}
                className={`roll-chord-cell ${isInfill ? 'bg-[#f5d882]/15' : ''}`}
              >
                <span>BAR {idx + 1}</span>
                <div className="flex items-center gap-1">
                  {aiMode === 'infill' && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectInfillBar(idx);
                      }}
                      className={`rounded px-1.5 py-0.5 text-[9px] font-extrabold ${
                        isInfill
                          ? 'bg-[#f5d882] text-[#211505]'
                          : 'border border-[#d8b56a]/30 text-[#c5b08d]'
                      }`}
                    >
                      {isInfill ? 'INFILL' : t.pickInfill}
                    </button>
                  )}
                  <button
                    type="button"
                    data-roll-chord-pill="true"
                    onClick={(e) => {
                      e.stopPropagation();
                      setChordEditorBar((cur) => (cur === idx ? null : idx));
                      if (ch && ch.root !== null && ch.quality) {
                        onPreviewChord(ch.root, ch.quality);
                      }
                    }}
                    className="roll-chord-pill"
                  >
                    {hasChord ? formatChordLabel(ch) : t.noChord}
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {/* Scrollable Dark Piano Roll Viewport (3D Ivory/Ebony Rail + Optimized Canvas + GPU Playhead) */}
        <div
          ref={scrollContainerRef}
          style={{ width: STUDIO_GUTTER_W + totalW }}
          className="relative max-h-[246px] overflow-y-auto overflow-x-hidden bg-[#120804]"
        >
          <div className="relative flex" style={{ width: STUDIO_GUTTER_W + totalW, height: totalH }}>
            <div style={{ width: STUDIO_GUTTER_W, height: totalH }} className="piano-keys-rail sticky left-0 z-10">
              {Array.from({ length: NUM_KEYS }, (_, row) => {
                const pitch = rowToPitch(row);
                const black = isBlackKey(pitch);
                const isC = pitch % 12 === 0;
                const active = activeKeyPitch === pitch;
                return (
                  <div
                    key={pitch}
                    style={{ height: rowH }}
                    onMouseDown={() => {
                      setActiveKeyPitch(pitch);
                      onPreviewNote(pitch, 96);
                    }}
                    onMouseUp={() => setActiveKeyPitch(null)}
                    onMouseLeave={() => active && setActiveKeyPitch(null)}
                    className={`piano-key ${active ? 'key-active' : black ? 'ebony' : 'ivory'}`}
                  >
                    <span>{isC ? pitchToLabel(pitch) : ''}</span>
                    {!isC && !black && rowH >= 15 && (
                      <span className="text-[7.5px] opacity-55">{NOTE_NAMES[pitch % 12]}</span>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="relative" style={{ width: totalW, height: totalH }}>
              <canvas
                ref={canvasRef}
                style={{ width: totalW, height: totalH, cursor: cursorStyle, display: 'block' }}
                onContextMenu={(e) => e.preventDefault()}
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                onMouseLeave={() => {
                  handleMouseUp();
                  if (hoverCellRef.current) {
                    hoverCellRef.current = null;
                    scheduleHoverDraw();
                  }
                }}
              />
              <div ref={playheadRef} className="playhead-line" style={{ left: 0 }} />
            </div>
          </div>
        </div>

        {/* Inline Brass Chord Picker if clicked directly from Piano Roll bar pill */}
        {chordEditorBar !== null && activeChordObj && (
          <div
            ref={chordPopoverRef}
            data-testid="chord-picker-popover"
            className="brass-popover"
            style={{ left: STUDIO_GUTTER_W + 12, top: 38, right: 'auto', width: 300 }}
          >
            <div className="popover-title">
              <span>
                {t.editChordTitle} {chordEditorBar + 1}
              </span>
              <button
                type="button"
                onClick={() => setChordEditorBar(null)}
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
                  onClick={() =>
                    updateBarChord(chordEditorBar, {
                      pos: 0,
                      root: rootIdx,
                      quality: activeChordObj.quality ?? 'maj',
                    })
                  }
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
                  onClick={() =>
                    updateBarChord(chordEditorBar, {
                      pos: 0,
                      root: activeChordObj.root ?? 0,
                      quality: q,
                    })
                  }
                  className={`picker-btn ${activeChordObj.quality === q ? 'active' : ''}`}
                >
                  {qualityDisplayLabel(q)}
                </button>
              ))}
              <button
                type="button"
                onClick={() => updateBarChord(chordEditorBar, { pos: 0, root: null, quality: null }, true)}
                className="picker-btn text-[#7f1d1d]"
              >
                {t.setNoChord}
              </button>
            </div>
          </div>
        )}
      </div>
    );
  },
);

PianoRollCanvas.displayName = 'PianoRollCanvas';
