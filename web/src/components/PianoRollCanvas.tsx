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
  aiMode: AiMode;
  infillStartBar: number;
  infillEndBar: number;
  getTransportSeconds: () => number;
  barDurationSec: number;
  isPlaying: boolean;
  onChangeBars: (bars: PianoPiece['bars']) => void;
  onSeekSeconds: (sec: number) => void;
  onPreviewNote: (pitch: number, velocity?: number) => void;
  onSelectInfillBar: (barIdx: number) => void;
  scrollLeft: number;
  onScrollLeftChange: (left: number) => void;
}

const MIN_PITCH = 21; // A0
const MAX_PITCH = 108; // C8
const NUM_KEYS = MAX_PITCH - MIN_PITCH + 1;
const ROW_H = 14;
const PIANO_GUTTER_W = 58;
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

interface SelectedNoteRef {
  barIdx: number;
  noteIdx: number;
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

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = ({
  t,
  piano,
  pxPerBar,
  aiMode,
  infillStartBar,
  infillEndBar,
  getTransportSeconds,
  barDurationSec,
  isPlaying,
  onChangeBars,
  onSeekSeconds,
  onPreviewNote,
  onSelectInfillBar,
  scrollLeft,
  onScrollLeftChange,
}) => {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [selected, setSelected] = useState<SelectedNoteRef | null>(null);
  const [chordEditorBar, setChordEditorBar] = useState<number | null>(null);
  const [activeKeyPitch, setActiveKeyPitch] = useState<number | null>(null);
  const [cursorStyle, setCursorStyle] = useState<'crosshair' | 'grab' | 'ew-resize'>('crosshair');
  const dragRef = useRef<DragState | null>(null);

  const posPerBar = harmoniaPositionsPerBar(piano.header.time_sig_str);
  const totalBars = Math.max(1, piano.bars.length);
  const totalW = totalBars * pxPerBar;
  const totalH = NUM_KEYS * ROW_H;

  // Center initial vertical scroll around C3..C5
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (el) {
      el.scrollTop = Math.max(0, pitchToRow(80) * ROW_H);
    }
  }, []);

  // Sync external horizontal scroll (from DrumGridCanvas)
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (el && Math.abs(el.scrollLeft - scrollLeft) > 2) {
      el.scrollLeft = scrollLeft;
    }
  }, [scrollLeft]);

  // Keyboard Delete / Backspace removes selected note; Escape clears selection & closes chord editor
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

  // 60 FPS Canvas Renderer (Grid + Notes + Infill highlight + Playhead)
  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(totalW * dpr);
    const targetH = Math.round(totalH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // 1. Pitch rows background
    for (let row = 0; row < NUM_KEYS; row += 1) {
      const pitch = rowToPitch(row);
      const y = row * ROW_H;
      const black = isBlackKey(pitch);
      ctx.fillStyle = black ? '#0b0f18' : '#101624';
      ctx.fillRect(0, y, totalW, ROW_H);

      ctx.strokeStyle = pitch % 12 === 0 ? '#283652' : '#182133';
      ctx.lineWidth = pitch % 12 === 0 ? 1 : 0.6;
      ctx.beginPath();
      ctx.moveTo(0, y + ROW_H);
      ctx.lineTo(totalW, y + ROW_H);
      ctx.stroke();
    }

    // 2. Vertical bar / beat / eighth lines
    const beatsPerBar = piano.header.time_sig_str === '3/4' || piano.header.time_sig_str === '6/8' ? 3 : 4;
    const subPerBar = beatsPerBar * 2;
    for (let b = 0; b < totalBars; b += 1) {
      const bx = b * pxPerBar;
      if (aiMode === 'infill' && b >= infillStartBar && b <= infillEndBar) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.10)';
        ctx.fillRect(bx, 0, pxPerBar, totalH);
      }

      for (let s = 0; s < subPerBar; s += 1) {
        const sx = bx + (s / subPerBar) * pxPerBar;
        const isBar = s === 0;
        const isBeat = s % 2 === 0;
        ctx.strokeStyle = isBar ? '#3b4d70' : isBeat ? '#243049' : '#161e2f';
        ctx.lineWidth = isBar ? 1.4 : isBeat ? 0.9 : 0.5;
        ctx.beginPath();
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, totalH);
        ctx.stroke();
      }
    }

    // 3. Draw Piano Notes
    piano.bars.forEach((bar, bIdx) => {
      const bx = bIdx * pxPerBar;
      bar.notes.forEach((note, nIdx) => {
        const nx = bx + (note.pos / posPerBar) * pxPerBar;
        const nw = Math.max(8, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar);
        const ny = pitchToRow(note.pitch) * ROW_H + 1.5;
        const nh = ROW_H - 3;
        const isSel = selected?.barIdx === bIdx && selected?.noteIdx === nIdx;
        const velAlpha = 0.45 + 0.55 * Math.min(1, Math.max(0.1, note.velocity / 127));

        ctx.fillStyle = isSel ? '#fbbf24' : `rgba(56, 189, 248, ${velAlpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.roundRect(nx, ny, nw, nh, 3);
        ctx.fill();

        ctx.strokeStyle = isSel ? '#fef08a' : '#7dd3fc';
        ctx.lineWidth = isSel ? 1.4 : 0.8;
        ctx.stroke();

        // Subtle resize grip on right edge
        ctx.fillStyle = isSel ? '#ffffff' : 'rgba(224, 242, 254, 0.45)';
        ctx.fillRect(nx + nw - 3.5, ny + 2, 2, nh - 4);
      });
    });

    // 4. Playhead line
    const playheadSec = getTransportSeconds();
    const playheadX = barDurationSec > 0 ? (playheadSec / barDurationSec) * pxPerBar : 0;
    if (playheadX >= 0 && playheadX <= totalW) {
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(playheadX, 0);
      ctx.lineTo(playheadX, totalH);
      ctx.stroke();
    }

    ctx.restore();
  }, [
    piano.bars,
    piano.header.time_sig_str,
    totalW,
    totalH,
    totalBars,
    pxPerBar,
    posPerBar,
    aiMode,
    infillStartBar,
    infillEndBar,
    selected,
    getTransportSeconds,
    barDurationSec,
  ]);

  // Redraw immediately on state change + 60 FPS loop while playing
  useEffect(() => {
    drawCanvas();
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => {
      drawCanvas();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [drawCanvas, isPlaying]);

  const hitTestNote = useCallback(
    (x: number, y: number): { barIdx: number; noteIdx: number; note: PianoNote; onRightEdge: boolean } | null => {
      const pitch = rowToPitch(Math.floor(y / ROW_H));
      for (let bIdx = 0; bIdx < piano.bars.length; bIdx += 1) {
        const bx = bIdx * pxPerBar;
        const notes = piano.bars[bIdx].notes;
        for (let nIdx = notes.length - 1; nIdx >= 0; nIdx -= 1) {
          const note = notes[nIdx];
          if (note.pitch !== pitch) continue;
          const nx = bx + (note.pos / posPerBar) * pxPerBar;
          const nw = Math.max(8, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar);
          if (x >= nx - 2 && x <= nx + nw + 4) {
            return { barIdx: bIdx, noteIdx: nIdx, note, onRightEdge: x >= nx + nw - 7 };
          }
        }
      }
      return null;
    },
    [piano.bars, pxPerBar, posPerBar],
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

    // Add new quantized note on empty grid
    const barIdx = Math.max(0, Math.min(totalBars - 1, Math.floor(x / pxPerBar)));
    const rawPos = ((x - barIdx * pxPerBar) / pxPerBar) * posPerBar;
    const snapPos = Math.max(0, Math.min(posPerBar - 6, Math.floor(rawPos / 6) * 6));
    const pitch = rowToPitch(Math.floor(y / ROW_H));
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
      setCursorStyle(hit ? (hit.onRightEdge ? 'ew-resize' : 'grab') : 'crosshair');
      return;
    }

    if (drag.kind === 'resize') {
      const deltaTicks = Math.round(((x - drag.startX) / pxPerBar) * posPerBar / 3) * 3;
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

    // Move pitch + onset
    const deltaPos = Math.round(((x - drag.startX) / pxPerBar) * posPerBar / 3) * 3;
    const deltaRows = Math.round((y - drag.startY) / ROW_H);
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

  const updateBarChord = (barIdx: number, chord: ChordEvent) => {
    const nextBars = piano.bars.map((b, idx) =>
      idx === barIdx ? { ...b, chords: chord.root === null ? [] : [chord] } : b,
    );
    onChangeBars(nextBars);
    setChordEditorBar(null);
  };

  const activeChordObj = useMemo(() => {
    if (chordEditorBar === null) return null;
    return piano.bars[chordEditorBar]?.chords?.[0] ?? { pos: 0, root: null, quality: null };
  }, [chordEditorBar, piano.bars]);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden bg-[#0a0d14]">
      <div
        ref={scrollContainerRef}
        onScroll={(e) => onScrollLeftChange(e.currentTarget.scrollLeft)}
        className="relative flex-1 overflow-auto"
      >
        <div style={{ width: PIANO_GUTTER_W + totalW }} className="relative">
          {/* Sticky Top Timeline + Chord Track */}
          <div className="sticky top-0 z-20 flex border-b border-slate-800 bg-[#131926]">
            <div
              style={{ width: PIANO_GUTTER_W }}
              className="sticky left-0 z-30 flex shrink-0 flex-col justify-between border-r border-slate-800 bg-[#131926] px-1.5 py-1 text-[10px] font-semibold text-slate-400"
            >
              <span>CHORD</span>
              <span>BAR</span>
            </div>

            <div className="flex flex-col" style={{ width: totalW }}>
              {/* Chord Track */}
              <div className="flex border-b border-slate-800/80">
                {piano.bars.map((bar, idx) => {
                  const ch = bar.chords?.[0];
                  const isInfill = aiMode === 'infill' && idx >= infillStartBar && idx <= infillEndBar;
                  return (
                    <div
                      key={idx}
                      style={{ width: pxPerBar }}
                      className={`flex items-center justify-between border-r border-slate-800 px-2 py-1 text-[11px] ${
                        isInfill ? 'bg-amber-500/15' : ''
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setChordEditorBar(chordEditorBar === idx ? null : idx)}
                        className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 font-semibold text-amber-200 hover:border-amber-400"
                      >
                        {formatChordLabel(ch)}
                      </button>

                      {aiMode === 'infill' && (
                        <button
                          type="button"
                          onClick={() => onSelectInfillBar(idx)}
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            isInfill ? 'bg-amber-500 text-slate-950' : 'bg-slate-800 text-slate-400 hover:text-white'
                          }`}
                        >
                          {isInfill ? 'INFILL' : t.pickInfill}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Clickable Bar Scrub Ruler */}
              <div
                className="flex cursor-pointer select-none bg-[#0f1420]"
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const x = e.clientX - rect.left;
                  const targetBarFrac = x / pxPerBar;
                  onSeekSeconds(targetBarFrac * barDurationSec);
                }}
              >
                {piano.bars.map((_, idx) => (
                  <div
                    key={idx}
                    style={{ width: pxPerBar }}
                    className="font-mono-num flex items-center justify-between border-r border-slate-800 px-2 py-0.5 text-[10px] text-slate-400 hover:bg-slate-800/40"
                  >
                    <span className="font-semibold text-slate-300">Bar {idx + 1}</span>
                    <span className="text-slate-600">· · ·</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Piano Keys + Canvas Note Grid */}
          <div className="flex">
            {/* Sticky Left Piano Keyboard */}
            <div
              style={{ width: PIANO_GUTTER_W, height: totalH }}
              className="sticky left-0 z-10 shrink-0 select-none border-r border-slate-800 bg-[#111622]"
            >
              {Array.from({ length: NUM_KEYS }, (_, row) => {
                const pitch = rowToPitch(row);
                const black = isBlackKey(pitch);
                const isC = pitch % 12 === 0;
                const active = activeKeyPitch === pitch;
                return (
                  <div
                    key={pitch}
                    style={{ height: ROW_H }}
                    onMouseDown={() => {
                      setActiveKeyPitch(pitch);
                      onPreviewNote(pitch, 96);
                    }}
                    onMouseUp={() => setActiveKeyPitch(null)}
                    onMouseLeave={() => active && setActiveKeyPitch(null)}
                    className={`flex cursor-pointer items-center justify-between border-b border-slate-800/70 px-1.5 text-[9px] transition ${
                      active
                        ? 'bg-sky-500 text-slate-950 font-bold'
                        : black
                          ? 'bg-[#090c13] text-slate-500 hover:bg-slate-800'
                          : isC
                            ? 'bg-slate-200 text-slate-900 font-semibold hover:bg-white'
                            : 'bg-slate-300/90 text-slate-800 hover:bg-white'
                    }`}
                  >
                    <span>{isC ? pitchToLabel(pitch) : ''}</span>
                    {!isC && !black && <span className="text-[8px] opacity-50">{NOTE_NAMES[pitch % 12]}</span>}
                  </div>
                );
              })}
            </div>

            {/* 60 FPS Canvas 2D */}
            <canvas
              ref={canvasRef}
              style={{ width: totalW, height: totalH, cursor: cursorStyle }}
              onContextMenu={(e) => e.preventDefault()}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseUp}
            />
          </div>
        </div>
      </div>

      {/* Floating Chord Picker Popover */}
      {chordEditorBar !== null && activeChordObj && (
        <div className="absolute left-16 top-12 z-40 w-72 rounded-lg border border-slate-700 bg-[#161d2d] p-3 text-xs shadow-2xl">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-semibold text-amber-300">
              {t.editChordTitle} {chordEditorBar + 1}
            </span>
            <button
              type="button"
              onClick={() => setChordEditorBar(null)}
              className="rounded px-1.5 py-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              ✕
            </button>
          </div>
          <div className="mb-2 grid grid-cols-6 gap-1">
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
                className={`rounded border py-1 text-[11px] font-medium ${
                  activeChordObj.root === rootIdx
                    ? 'border-amber-400 bg-amber-500/20 text-amber-200'
                    : 'border-slate-700 bg-[#111622] text-slate-300 hover:border-slate-500'
                }`}
              >
                {pc}
              </button>
            ))}
          </div>
          <div className="mb-2 flex flex-wrap gap-1">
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
                className={`rounded border px-2 py-0.5 text-[11px] ${
                  activeChordObj.quality === q
                    ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                    : 'border-slate-700 bg-[#111622] text-slate-300 hover:border-slate-500'
                }`}
              >
                {q}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => updateBarChord(chordEditorBar, { pos: 0, root: null, quality: null })}
            className="w-full rounded border border-slate-700 bg-[#111622] py-1 text-[11px] text-slate-400 hover:border-rose-500/60 hover:text-rose-300"
          >
            {t.setNoChord}
          </button>
        </div>
      )}
    </div>
  );
};
