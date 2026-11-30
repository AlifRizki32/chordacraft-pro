import { ChordEvent, DrumPiece, PianoBar, StudioProject } from '../types/music';

export const PITCH_CLASSES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
export const DISPLAY_PITCH_CLASSES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'] as const;
export const CHORD_QUALITIES = ['maj', 'min', '7', 'maj7', 'min7', 'dim', 'sus4'] as const;

export const GROOVE_STYLES = [
  'rock',
  'funk',
  'jazz',
  'latin',
  'hiphop',
  'soul',
  'pop',
  'blues',
  'country',
  'reggae',
  'afrobeat',
  'punk',
  'afrocuban',
  'neworleans',
  'middleeastern',
  'other',
] as const;

export const QUICK_GROOVE_STYLES = [
  { label: 'Pop', idx: 6 },
  { label: 'Rock', idx: 0 },
  { label: 'Jazz', idx: 2 },
  { label: 'Funk', idx: 1 },
  { label: 'Lo-Fi', idx: 4 },
] as const;

export interface DrumLaneSpec {
  gmPitch: number;
  label: string;
  short: string;
  color: string;
  colorEnd: string;
}

export const DRUM_LANES: DrumLaneSpec[] = [
  { gmPitch: 49, label: 'Crash', short: 'CRSH', color: '#F59E0B', colorEnd: '#FBBF24' },
  { gmPitch: 51, label: 'Ride', short: 'RIDE', color: '#F97316', colorEnd: '#FB923C' },
  { gmPitch: 46, label: 'Open HH', short: 'OHH', color: '#0EA5E9', colorEnd: '#38BDF8' },
  { gmPitch: 42, label: 'Closed HH', short: 'CHH', color: '#38BDF8', colorEnd: '#60A5FA' },
  { gmPitch: 50, label: 'High Tom', short: 'TOM1', color: '#8B5CF6', colorEnd: '#A78BFA' },
  { gmPitch: 47, label: 'Mid Tom', short: 'TOM2', color: '#7C3AED', colorEnd: '#8B5CF6' },
  { gmPitch: 43, label: 'Low Tom', short: 'TOM3', color: '#6366F1', colorEnd: '#818CF8' },
  { gmPitch: 38, label: 'Snare', short: 'SNARE', color: '#F46B6B', colorEnd: '#FB923C' },
  { gmPitch: 36, label: 'Kick', short: 'KICK', color: '#E11D48', colorEnd: '#F46B6B' },
];

export function harmoniaPositionsPerBar(timeSig: string): number {
  if (timeSig === '3/4' || timeSig === '6/8') return 36;
  return 48;
}

export function groovePositionsPerBar(timeSig: string): number {
  if (timeSig === '3/4' || timeSig === '6/8') return 72;
  return 96;
}

export function formatChordLabel(chord?: ChordEvent | null): string {
  if (!chord || chord.root === null || !chord.quality) return 'No Chord';
  const root = PITCH_CLASSES[((chord.root % 12) + 12) % 12] ?? 'C';
  if (chord.quality === 'maj') return root;
  if (chord.quality === 'min') return `${root}m`;
  return `${root}${chord.quality}`;
}

export function chordEventToTokenString(chord?: ChordEvent | null): string {
  if (!chord || chord.root === null || !chord.quality) return 'Chord_N';
  const root = PITCH_CLASSES[((chord.root % 12) + 12) % 12] ?? 'C';
  return `Chord_${root}:${chord.quality}`;
}

export function parseChordTokenString(token: string): ChordEvent {
  if (!token || token === 'Chord_N' || !token.startsWith('Chord_')) {
    return { pos: 0, root: null, quality: null };
  }
  const rest = token.slice(6);
  const [rootStr, qual] = rest.split(':');
  const rootIdx = PITCH_CLASSES.indexOf(rootStr as (typeof PITCH_CLASSES)[number]);
  if (rootIdx < 0 || !qual) return { pos: 0, root: null, quality: null };
  return { pos: 0, root: rootIdx, quality: qual };
}

function barChordNotes(
  rootpc: number,
  quality: (typeof CHORD_QUALITIES)[number],
  arpStyle: 'block' | 'broken' = 'broken',
): PianoBar {
  const intervals =
    quality === 'min'
      ? [0, 3, 7]
      : quality === '7'
        ? [0, 4, 7, 10]
        : quality === 'maj7'
          ? [0, 4, 7, 11]
          : quality === 'min7'
            ? [0, 3, 7, 10]
            : quality === 'dim'
              ? [0, 3, 6]
              : quality === 'sus4'
                ? [0, 5, 7]
                : [0, 4, 7];
  const bass = 48 + rootpc;
  const treble = intervals.map((iv) => 60 + rootpc + iv);
  if (arpStyle === 'block') {
    return {
      chords: [{ pos: 0, root: rootpc, quality }],
      notes: [
        { pos: 0, pitch: bass, velocity: 88, duration_ticks: 48 },
        ...treble.map((p) => ({ pos: 0, pitch: p, velocity: 78, duration_ticks: 48 })),
      ],
    };
  }
  return {
    chords: [{ pos: 0, root: rootpc, quality }],
    notes: [
      { pos: 0, pitch: bass, velocity: 90, duration_ticks: 24 },
      { pos: 0, pitch: treble[0], velocity: 76, duration_ticks: 12 },
      { pos: 12, pitch: treble[1], velocity: 72, duration_ticks: 12 },
      { pos: 24, pitch: bass - 12 >= 36 ? bass - 12 : bass, velocity: 82, duration_ticks: 24 },
      { pos: 24, pitch: treble[2], velocity: 80, duration_ticks: 12 },
      { pos: 36, pitch: treble[treble.length - 1], velocity: 74, duration_ticks: 12 },
    ],
  };
}

function emptyDrumPiece(tempoBpm: number, styleIdx: number, barsCount: number, timeSig = '4/4'): DrumPiece {
  return {
    header: {
      style_idx: styleIdx,
      tempo_bpm: tempoBpm,
      time_sig_str: timeSig,
      is_fill_mode: true,
      bars_count: barsCount,
    },
    bars: Array.from({ length: barsCount }, (_, idx) => ({
      is_fill: idx === barsCount - 1,
      hits: [
        { pos: 0, gm_pitch: 36, velocity: 100 },
        { pos: 0, gm_pitch: 42, velocity: 76 },
        { pos: 12, gm_pitch: 42, velocity: 68 },
        { pos: 24, gm_pitch: 38, velocity: 92 },
        { pos: 24, gm_pitch: 42, velocity: 76 },
        { pos: 36, gm_pitch: 42, velocity: 68 },
        { pos: 48, gm_pitch: 36, velocity: 100 },
        { pos: 48, gm_pitch: 42, velocity: 76 },
        { pos: 60, gm_pitch: 42, velocity: 68 },
        { pos: 72, gm_pitch: 38, velocity: 92 },
        { pos: 72, gm_pitch: 42, velocity: 76 },
        { pos: 84, gm_pitch: idx === barsCount - 1 ? 47 : 42, velocity: 84 },
      ],
    })),
  };
}

export interface PresetStarter {
  id: string;
  name: string;
  subtitle: string;
  build: () => StudioProject;
}

export const STARTER_PRESETS: PresetStarter[] = [
  {
    id: 'pop-ballad',
    name: 'Pop Ballad (C - G - Am - F)',
    subtitle: '92 BPM · 4/4 · C Major · 4 Bars',
    build: () => ({
      id: 'default-project',
      title: 'Pop Ballad (C - G - Am - F)',
      updatedAtUtc: new Date().toISOString(),
      piano: {
        header: {
          task: 'Continue',
          key_root: 0,
          key_is_minor: false,
          density: 2,
          time_sig_str: '4/4',
          tempo_bpm: 92,
        },
        bars: [
          barChordNotes(0, 'maj', 'broken'),
          barChordNotes(7, 'maj', 'broken'),
          barChordNotes(9, 'min', 'broken'),
          barChordNotes(5, 'maj', 'broken'),
        ],
        fim_prefix_bars: [],
        fim_suffix_bars: [],
      },
      drums: emptyDrumPiece(92, 6, 4, '4/4'), // pop
      mixer: {
        pianoVolumeDb: -2,
        pianoMuted: false,
        pianoSolo: false,
        drumsVolumeDb: -5,
        drumsMuted: false,
        drumsSolo: false,
        metronomeEnabled: false,
      },
    }),
  },
  {
    id: 'lofi-minor',
    name: 'Lo-Fi Chill (Dm7 – Bb – F – C)',
    subtitle: '81 BPM · 4/4 · D Minor · 4 Bars',
    build: () => ({
      id: 'default-project',
      title: 'Lo-Fi Chill',
      updatedAtUtc: new Date().toISOString(),
      piano: {
        header: {
          task: 'Continue',
          key_root: 2,
          key_is_minor: true,
          density: 2,
          time_sig_str: '4/4',
          tempo_bpm: 81,
        },
        bars: [
          barChordNotes(2, 'min7', 'broken'),
          barChordNotes(10, 'maj7', 'broken'),
          barChordNotes(5, 'maj7', 'broken'),
          barChordNotes(0, 'maj', 'broken'),
        ],
        fim_prefix_bars: [],
        fim_suffix_bars: [],
      },
      drums: emptyDrumPiece(81, 4, 4, '4/4'), // hiphop
      mixer: {
        pianoVolumeDb: -2,
        pianoMuted: false,
        pianoSolo: false,
        drumsVolumeDb: -4,
        drumsMuted: false,
        drumsSolo: false,
        metronomeEnabled: false,
      },
    }),
  },
  {
    id: 'jazz-turnaround',
    name: 'Jazz Turnaround (Dm7 - G7 - Cmaj7 - A7)',
    subtitle: '115 BPM · 4/4 · C Major · 4 Bars',
    build: () => ({
      id: 'default-project',
      title: 'Jazz Turnaround (Dm7 - G7 - Cmaj7 - A7)',
      updatedAtUtc: new Date().toISOString(),
      piano: {
        header: {
          task: 'Continue',
          key_root: 0,
          key_is_minor: false,
          density: 3,
          time_sig_str: '4/4',
          tempo_bpm: 115,
        },
        bars: [
          barChordNotes(2, 'min7', 'block'),
          barChordNotes(7, '7', 'block'),
          barChordNotes(0, 'maj7', 'block'),
          barChordNotes(9, '7', 'block'),
        ],
        fim_prefix_bars: [],
        fim_suffix_bars: [],
      },
      drums: emptyDrumPiece(115, 2, 4, '4/4'), // jazz
      mixer: {
        pianoVolumeDb: -2,
        pianoMuted: false,
        pianoSolo: false,
        drumsVolumeDb: -5,
        drumsMuted: false,
        drumsSolo: false,
        metronomeEnabled: false,
      },
    }),
  },
];
