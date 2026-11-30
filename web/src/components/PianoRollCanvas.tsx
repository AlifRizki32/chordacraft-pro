import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Minus, Plus, Redo2, Undo2, ZoomIn, ZoomOut } from 'lucide-react';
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
  canUndo: boolean;
  canRedo: boolean;
  getTransportSeconds: () => number;
  barDurationSec: number;
  isPlaying: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onZoomX: (delta: number) => void;
  onZoomY: (delta: number) => void;
  onChangeBars: (bars: PianoPiece['bars']) => void;
  onSeekSeconds: (sec: number) => void;
  onPreviewNote: (pitch: number, velocity?: number) => void;
  onPreviewChord: (rootPc: number, quality: string) => void;
  onSelectInfillBar: (barIdx: number) => void;
  scrollLeft: number;
  onScrollLeftChange: (left: number) => void;
}

const MIN_PITCH = 21; // A0
const MAX_PITCH = 108; // C8
const NUM_KEYS = MAX_PITCH - MIN_PITCH + 1;
export const STUDIO_GUTTER_W = 64;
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

interface HoverCellRef {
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

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = ({
  t,
  piano,
  pxPerBar,
  rowH,
  aiMode,
  infillStartBar,
  infillEndBar,
  canUndo,
  canRedo,
  getTransportSeconds,
  barDurationSec,
  isPlaying,
  onUndo,
  onRedo,
  onZoomX,
  onZoomY,
  onChangeBars,
  onSeekSeconds,
  onPreviewNote,
  onPreviewChord,
  onSelectInfillBar,
  scrollLeft,
  onScrollLeftChange,
}) => {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chordPopoverRef = useRef<HTMLDivElement>(null);

  const [selected, setSelected] = useState<SelectedNoteRef | null>(null);
  const [chordEditorBar, setChordEditorBar] = useState<number | null>(null);
  const [activeKeyPitch, setActiveKeyPitch] = useState<number | null>(null);
  const [hoverCell, setHoverCell] = useState<HoverCellRef | null>(null);
  const [cursorStyle, setCursorStyle] = useState<'crosshair' | 'grab' | 'ew-resize'>('crosshair');
  const dragRef = useRef<DragState | null>(null);
  const lastNoteSignatureRef = useRef<string>('');

  const posPerBar = harmoniaPositionsPerBar(piano.header.time_sig_str);
  const totalBars = Math.max(1, piano.bars.length);
  const totalW = totalBars * pxPerBar;
  const totalH = NUM_KEYS * rowH;

  // Auto-center vertical scroll around active notes (defaults cleanly to C3..C6 center around C4/E4)
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const allPitches = piano.bars.flatMap((b) => b.notes.map((n) => n.pitch));
    const sig = `${allPitches.length}:${allPitches[0] ?? 60}:${allPitches[allPitches.length - 1] ?? 60}`;
    if (sig === lastNoteSignatureRef.current && lastNoteSignatureRef.current !== '') return;
    lastNoteSignatureRef.current = sig;

    let centerPitch = 63; // Eb4 -> shows ~C3..G5 cleanly
    if (allPitches.length > 0) {
      const sorted = [...allPitches].sort((a, b) => a - b);
      centerPitch = sorted[Math.floor(sorted.length / 2)];
    }
    const headerReserve = 78;
    const visibleGridH = Math.max(180, el.clientHeight - headerReserve);
    const centerY = pitchToRow(centerPitch) * rowH;
    el.scrollTop = Math.max(0, centerY - visibleGridH / 2);
  }, [piano.bars, rowH]);

  // Sync external horizontal scroll (from DrumGridCanvas)
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (el && Math.abs(el.scrollLeft - scrollLeft) > 2) {
      el.scrollLeft = scrollLeft;
    }
  }, [scrollLeft]);

  // Outside click closes chord popover
  useEffect(() => {
    if (chordEditorBar === null) return;
    const onPointerDown = (e: MouseEvent) => {
      if (chordPopoverRef.current && !chordPopoverRef.current.contains(e.target as Node)) {
        const targetEl = e.target as HTMLElement | null;
        if (!targetEl?.closest('[data-chord-tile="true"]')) {
          setChordEditorBar(null);
        }
      }
    };
    window.addEventListener('mousedown', onPointerDown);
    return () => window.removeEventListener('mousedown', onPointerDown);
  }, [chordEditorBar]);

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

  // 60 FPS Bright Crisp 3D Canvas Renderer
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

    // 1. Ivory-white & cool pearl pitch rows
    for (let row = 0; row < NUM_KEYS; row += 1) {
      const pitch = rowToPitch(row);
      const y = row * rowH;
      const black = isBlackKey(pitch);
      ctx.fillStyle = black ? '#F1F5F9' : '#FAFBFD';
      ctx.fillRect(0, y, totalW, rowH);

      ctx.strokeStyle = pitch % 12 === 0 ? '#CBD5E1' : '#E8EEF6';
      ctx.lineWidth = pitch % 12 === 0 ? 1.0 : 0.65;
      ctx.beginPath();
      ctx.moveTo(0, y + rowH);
      ctx.lineTo(totalW, y + rowH);
      ctx.stroke();
    }

    // 2. Vertical bar / beat / sub-beat divisions + Infill highlight
    const beatsPerBar = piano.header.time_sig_str === '3/4' || piano.header.time_sig_str === '6/8' ? 3 : 4;
    const subPerBar = beatsPerBar * 2;
    for (let b = 0; b < totalBars; b += 1) {
      const bx = b * pxPerBar;
      if (aiMode === 'infill' && b >= infillStartBar && b <= infillEndBar) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.09)';
        ctx.fillRect(bx, 0, pxPerBar, totalH);
      }

      for (let s = 0; s < subPerBar; s += 1) {
        const sx = bx + (s / subPerBar) * pxPerBar;
        const isBar = s === 0;
        const isBeat = s % 2 === 0;
        ctx.strokeStyle = isBar ? '#CBD5E1' : isBeat ? '#E2E8F0' : '#EEF2F7';
        ctx.lineWidth = isBar ? 1.5 : isBeat ? 0.9 : 0.6;
        ctx.beginPath();
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, totalH);
        ctx.stroke();
      }
    }

    // 3. Soft Hover Cell Highlight
    if (hoverCell && !dragRef.current) {
      const hx = hoverCell.barIdx * pxPerBar + (hoverCell.snapPos / posPerBar) * pxPerBar;
      const hw = Math.max(12, (12 / posPerBar) * pxPerBar);
      const hy = pitchToRow(hoverCell.pitch) * rowH + 1.5;
      const hh = Math.max(6, rowH - 3);
      ctx.fillStyle = 'rgba(91, 92, 230, 0.12)';
      ctx.strokeStyle = 'rgba(91, 92, 230, 0.38)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(hx, hy, hw, hh, 5);
      ctx.fill();
      ctx.stroke();
    }

    // 4. 3D Capsule Note Blocks (Velocity-scaled Indigo -> Violet + Specular Highlight + Note Name)
    piano.bars.forEach((bar, bIdx) => {
      const bx = bIdx * pxPerBar;
      bar.notes.forEach((note, nIdx) => {
        const nx = bx + (note.pos / posPerBar) * pxPerBar + 0.5;
        const nw = Math.max(12, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar - 1);
        const ny = pitchToRow(note.pitch) * rowH + 1.5;
        const nh = Math.max(8, rowH - 3);
        const radius = Math.min(6, nh / 2);
        const isSel = selected?.barIdx === bIdx && selected?.noteIdx === nIdx;
        const velNorm = Math.min(1, Math.max(0.15, note.velocity / 127));

        ctx.save();
        // Soft floating drop shadow beneath capsule
        ctx.shadowColor = isSel ? 'rgba(14, 165, 233, 0.38)' : 'rgba(79, 70, 229, 0.24)';
        ctx.shadowBlur = 6;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 2;

        const grad = ctx.createLinearGradient(nx, ny, nx + nw, ny + nh);
        if (isSel) {
          grad.addColorStop(0, '#0EA5E9');
          grad.addColorStop(1, '#38BDF8');
        } else {
          // Velocity dynamically modulates richness & depth so Humanizer dynamics shine visually
          const sat = Math.round(62 + velNorm * 28);
          const lightStart = Math.round(68 - velNorm * 15);
          const lightEnd = Math.round(74 - velNorm * 14);
          grad.addColorStop(0, `hsl(241, ${sat}%, ${lightStart}%)`);
          grad.addColorStop(1, `hsl(261, ${sat}%, ${lightEnd}%)`);
        }

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.roundRect(nx, ny, nw, nh, radius);
        ctx.fill();
        ctx.restore();

        // Subtle crisp outline
        ctx.strokeStyle = isSel ? '#0284C7' : 'rgba(67, 56, 202, 0.48)';
        ctx.lineWidth = isSel ? 1.5 : 0.9;
        ctx.beginPath();
        ctx.roundRect(nx, ny, nw, nh, radius);
        ctx.stroke();

        // Top glossy specular rim highlight
        ctx.fillStyle = 'rgba(255, 255, 255, 0.36)';
        ctx.beginPath();
        ctx.roundRect(nx + 2, ny + 1.2, Math.max(4, nw - 4), Math.max(2, nh * 0.28), 3);
        ctx.fill();

        // Right-edge resize grip pill
        ctx.fillStyle = 'rgba(255, 255, 255, 0.6)';
        ctx.beginPath();
        ctx.roundRect(nx + nw - 4.5, ny + 3, 2, Math.max(3, nh - 6), 1);
        ctx.fill();

        // Crisp pitch label inside wider notes
        if (nw >= 24 && nh >= 9) {
          ctx.fillStyle = '#FFFFFF';
          ctx.font = `700 ${Math.min(10, Math.max(8, Math.floor(nh * 0.72)))}px "JetBrains Mono", monospace`;
          ctx.textBaseline = 'middle';
          ctx.fillText(pitchToLabel(note.pitch), nx + 4.5, ny + nh / 2 + 0.5, nw - 10);
        }
      });
    });

    // 5. Sky-Cyan 3D Playhead with soft glow
    const playheadSec = getTransportSeconds();
    const playheadX = barDurationSec > 0 ? (playheadSec / barDurationSec) * pxPerBar : 0;
    if (playheadX >= 0 && playheadX <= totalW) {
      ctx.save();
      ctx.shadowColor = 'rgba(14, 165, 233, 0.55)';
      ctx.shadowBlur = 8;
      ctx.strokeStyle = '#0EA5E9';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(playheadX, 0);
      ctx.lineTo(playheadX, totalH);
      ctx.stroke();
      ctx.restore();
    }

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
    hoverCell,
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
      const pitch = rowToPitch(Math.floor(y / rowH));
      for (let bIdx = 0; bIdx < piano.bars.length; bIdx += 1) {
        const bx = bIdx * pxPerBar;
        const notes = piano.bars[bIdx].notes;
        for (let nIdx = notes.length - 1; nIdx >= 0; nIdx -= 1) {
          const note = notes[nIdx];
          if (note.pitch !== pitch) continue;
          const nx = bx + (note.pos / posPerBar) * pxPerBar;
          const nw = Math.max(12, (Math.max(1, note.duration_ticks) / posPerBar) * pxPerBar);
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

    // Add new quantized note on empty grid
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
      setCursorStyle(hit ? (hit.onRightEdge ? 'ew-resize' : 'grab') : 'crosshair');
      if (hit) {
        if (hoverCell) setHoverCell(null);
      } else {
        const barIdx = Math.max(0, Math.min(totalBars - 1, Math.floor(x / pxPerBar)));
        const rawPos = ((x - barIdx * pxPerBar) / pxPerBar) * posPerBar;
        const snapPos = Math.max(0, Math.min(posPerBar - 6, Math.floor(rawPos / 6) * 6));
        const pitch = rowToPitch(Math.floor(y / rowH));
        if (!hoverCell || hoverCell.barIdx !== barIdx || hoverCell.snapPos !== snapPos || hoverCell.pitch !== pitch) {
          setHoverCell({ barIdx, snapPos, pitch });
        }
      }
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
    <section className="card-3d relative flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Piano Roll Card Header: Title + Undo/Redo + Vertical & Horizontal Zoom */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/80 bg-white/75 px-4 py-2 text-xs">
        <div className="flex items-center gap-2.5">
          <span className="flex items-center gap-1.5 font-extrabold tracking-tight text-slate-800">
            <span className="h-2.5 w-2.5 rounded-full bg-gradient-to-br from-[#5B5CE6] to-[#8B5CF6] shadow-xs" />
            <span>{t.pianoRollTitle}</span>
          </span>
          <span className="hidden text-[11px] font-medium text-slate-400 xl:inline">
            {t.canvasHint}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            title={t.undoTitle}
            className="btn-3d-soft flex h-7 w-7 items-center justify-center rounded-xl text-slate-600 disabled:opacity-35"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onRedo}
            disabled={!canRedo}
            title={t.redoTitle}
            className="btn-3d-soft flex h-7 w-7 items-center justify-center rounded-xl text-slate-600 disabled:opacity-35"
          >
            <Redo2 className="h-3.5 w-3.5" />
          </button>

          <div className="mx-1 h-4 w-px bg-slate-200" />

          {/* Horizontal Zoom */}
          <div className="clay-inset flex items-center gap-0.5 rounded-xl px-1 py-0.5">
            <button
              type="button"
              onClick={() => onZoomX(-40)}
              title={t.zoomOut}
              className="rounded-lg p-1 text-slate-500 hover:bg-white hover:text-indigo-600"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onZoomX(40)}
              title={t.zoomIn}
              className="rounded-lg p-1 text-slate-500 hover:bg-white hover:text-indigo-600"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Vertical Zoom */}
          <div className="clay-inset hidden items-center gap-0.5 rounded-xl px-1 py-0.5 sm:flex">
            <button
              type="button"
              onClick={() => onZoomY(-2)}
              title="Perkecil Tuts / Zoom Out Keys"
              className="rounded-lg p-1 text-slate-500 hover:bg-white hover:text-indigo-600"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onZoomY(2)}
              title="Perbesar Tuts / Zoom In Keys"
              className="rounded-lg p-1 text-slate-500 hover:bg-white hover:text-indigo-600"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Scrollable Timeline + 3D Chord Tiles + Piano Keyboard + 60 FPS Canvas */}
      <div
        ref={scrollContainerRef}
        onScroll={(e) => onScrollLeftChange(e.currentTarget.scrollLeft)}
        className="relative min-h-0 flex-1 overflow-auto bg-[#FAFBFD]"
      >
        <div style={{ width: STUDIO_GUTTER_W + totalW }} className="relative">
          {/* Sticky Top Chord Tiles + Bar Scrub Ruler */}
          <div className="sticky top-0 z-20 flex border-b border-slate-200/90 bg-white/95 backdrop-blur-md">
            <div
              style={{ width: STUDIO_GUTTER_W }}
              className="sticky left-0 z-30 flex shrink-0 flex-col items-center justify-center gap-1 border-r border-slate-200/90 bg-white/95 px-1.5 py-1.5 text-[9px] font-extrabold tracking-wider text-slate-400"
            >
              <span>CHORD</span>
              <span className="text-slate-300">BAR</span>
            </div>

            <div className="flex flex-col" style={{ width: totalW }}>
              {/* Wide 3D Interactive Chord Tiles Track */}
              <div className="flex border-b border-slate-200/75 bg-slate-50/60 py-1.5">
                {piano.bars.map((bar, idx) => {
                  const ch = bar.chords?.[0];
                  const hasChord = Boolean(ch && ch.root !== null && ch.quality);
                  const isInfill = aiMode === 'infill' && idx >= infillStartBar && idx <= infillEndBar;
                  const isEditing = chordEditorBar === idx;
                  return (
                    <div
                      key={idx}
                      style={{ width: pxPerBar }}
                      className={`flex items-center justify-between gap-1.5 border-r border-slate-200/80 px-2 ${
                        isInfill ? 'bg-amber-50/80' : ''
                      }`}
                    >
                      <button
                        type="button"
                        data-chord-tile="true"
                        data-testid={`chord-tile-${idx}`}
                        onClick={() => {
                          const nextBar = isEditing ? null : idx;
                          setChordEditorBar(nextBar);
                          if (nextBar !== null && ch && ch.root !== null && ch.quality) {
                            onPreviewChord(ch.root, ch.quality);
                          }
                        }}
                        className={`font-mono-num flex h-8 flex-1 items-center justify-center rounded-xl px-2.5 text-xs font-extrabold tracking-tight transition ${
                          isEditing
                            ? 'btn-3d-piano'
                            : hasChord
                              ? 'tile-3d-indigo hover:brightness-98'
                              : 'btn-3d-soft text-slate-400'
                        }`}
                      >
                        {hasChord ? formatChordLabel(ch) : t.noChord}
                      </button>

                      {aiMode === 'infill' && (
                        <button
                          type="button"
                          onClick={() => onSelectInfillBar(idx)}
                          className={`rounded-xl px-2 py-1 text-[10px] font-extrabold transition ${
                            isInfill ? 'tile-3d-amber' : 'btn-3d-soft text-slate-500'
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
                className="flex cursor-pointer select-none bg-white"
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
                    className="font-mono-num flex items-center justify-between border-r border-slate-200/80 px-2.5 py-1 text-[10px] font-bold text-slate-500 transition hover:bg-sky-50/80 hover:text-sky-600"
                  >
                    <span>Bar {idx + 1}</span>
                    <span className="text-slate-300">· · ·</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* 3D Piano Keys + Bright 60 FPS Canvas */}
          <div className="flex">
            {/* Sticky Left 3D Piano Keyboard */}
            <div
              style={{ width: STUDIO_GUTTER_W, height: totalH }}
              className="sticky left-0 z-10 shrink-0 select-none border-r border-slate-200/90 bg-slate-100"
            >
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
                    className={`relative flex cursor-pointer items-center justify-between border-b px-1.5 text-[9px] transition ${
                      active
                        ? 'border-sky-500 bg-sky-400 font-extrabold text-white shadow-inner'
                        : black
                          ? 'border-slate-300/70 bg-gradient-to-r from-[#2D3648] via-[#3A455B] to-[#1E293B] text-slate-300 shadow-[inset_0_1px_0_rgba(255,255,255,0.2)] hover:brightness-115'
                          : isC
                            ? 'border-slate-200 bg-gradient-to-r from-[#FFFFFF] to-[#F4F7FC] font-extrabold text-indigo-700 hover:bg-indigo-50/70'
                            : 'border-slate-200/80 bg-gradient-to-r from-[#FFFFFF] to-[#F8FAFC] text-slate-400 hover:bg-indigo-50/50'
                    }`}
                  >
                    <span className="font-mono-num">{isC ? pitchToLabel(pitch) : ''}</span>
                    {!isC && !black && rowH >= 15 && (
                      <span className="text-[8px] font-semibold opacity-55">{NOTE_NAMES[pitch % 12]}</span>
                    )}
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
              onMouseLeave={() => {
                handleMouseUp();
                setHoverCell(null);
              }}
            />
          </div>
        </div>
      </div>

      {/* Floating 3D Chord Picker Popover with Instant Tone.js Chord Audition */}
      {chordEditorBar !== null && activeChordObj && (
        <div
          ref={chordPopoverRef}
          data-testid="chord-picker-popover"
          className="card-3d-popover absolute left-16 top-24 z-40 w-80 p-4 text-xs"
        >
          <div className="mb-3 flex items-center justify-between">
            <span className="font-extrabold text-slate-800">
              {t.editChordTitle} {chordEditorBar + 1}
            </span>
            <button
              type="button"
              onClick={() => setChordEditorBar(null)}
              className="btn-3d-soft rounded-lg px-2 py-0.5 text-[11px] font-bold text-slate-500 hover:text-slate-800"
            >
              ✕
            </button>
          </div>

          <div className="mb-3 grid grid-cols-6 gap-1.5">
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
                className={`font-mono-num rounded-xl py-1.5 text-xs font-extrabold transition ${
                  activeChordObj.root === rootIdx ? 'btn-3d-piano' : 'btn-3d-soft text-slate-700'
                }`}
              >
                {pc}
              </button>
            ))}
          </div>

          <div className="mb-3 flex flex-wrap gap-1.5">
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
                className={`font-mono-num rounded-xl px-2.5 py-1 text-[11px] font-bold transition ${
                  activeChordObj.quality === q ? 'tile-3d-indigo' : 'btn-3d-soft text-slate-600'
                }`}
              >
                {qualityDisplayLabel(q)}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => updateBarChord(chordEditorBar, { pos: 0, root: null, quality: null }, true)}
            className="btn-3d-soft w-full rounded-xl py-1.5 text-[11px] font-bold text-slate-500 hover:border-rose-300 hover:text-rose-600"
          >
            {t.setNoChord}
          </button>
        </div>
      )}
    </section>
  );
};
