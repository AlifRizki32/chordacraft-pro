import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Compass, Minus, Plus, Redo2, Undo2, X, ZoomIn, ZoomOut } from 'lucide-react';
import type { PianoVoicePreference, StudioAudioEngine } from './audio/audioEngine';
import { AiControlPanel } from './components/AiControlPanel';
import { DrumGridCanvas } from './components/DrumGridCanvas';
import { MixerStrip } from './components/MixerStrip';
import { PianoRollCanvas } from './components/PianoRollCanvas';
import { TransportBar } from './components/TransportBar';
import { TurntableStage } from './components/TurntableStage';
import { STARTER_PRESETS, parseChordTokenString } from './data/presets';
import { Lang, TRANSLATIONS, getInitialLang, persistLang } from './i18n/translations';
import {
  exportProjectJsonFile,
  loadProjectFromIndexedDb,
  saveProjectToIndexedDb,
  triggerBlobDownload,
} from './storage/projectDb';
import {
  AiMode,
  ChordEvent,
  DownloadProgress,
  DrumPiece,
  GenerationTelemetry,
  MixerState,
  PianoBar,
  PrecisionBundle,
  StudioProject,
  TimeSigStr,
} from './types/music';
import { AiWorkerClient } from './workers/aiClient';

const CreditsModal = lazy(() => import('./components/CreditsModal'));

export interface BenchRunOptions {
  mode: AiMode;
  precision?: PrecisionBundle;
  targetBars?: number;
  density?: number;
  temperature?: number;
  chordGuidanceLambda?: number;
  grooveStyleIdx?: number;
  grooveFillBar?: number;
  seed?: number;
}

declare global {
  interface Window {
    __CHORDACRAFT_BENCH__?: {
      waitReady: () => Promise<{
        crossOriginIsolated: boolean;
        wasmThreads: number;
        webGpuAvailable: boolean;
        cachedModels: string[];
        cachedBytesTotal: number;
      }>;
      runGenerate: (opts: BenchRunOptions) => Promise<GenerationTelemetry>;
      clearCache: () => Promise<void>;
      getCacheState: () => { cachedModels: string[]; cachedBytesTotal: number };
    };
  }
}

function calcBarDurationSec(timeSigStr: string, bpm: number): number {
  const safeBpm = Math.max(40, Math.min(220, bpm || 120));
  const beatsPerBar = timeSigStr === '3/4' || timeSigStr === '6/8' ? 3 : 4;
  return beatsPerBar * (60 / safeBpm);
}

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>(() => getInitialLang());
  const t = TRANSLATIONS[lang];

  const [creditsOpen, setCreditsOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.location.pathname.replace(/\/+$/, '') === '/credits' : false,
  );
  const [showQuickGuide, setShowQuickGuide] = useState<boolean>(true);
  const [pxPerBar, setPxPerBar] = useState<number>(210);
  const [rowH, setRowH] = useState<number>(13);

  const [project, setProject] = useState<StudioProject>(() => STARTER_PRESETS[0].build());
  const [undoStack, setUndoStack] = useState<StudioProject[]>([]);
  const [redoStack, setRedoStack] = useState<StudioProject[]>([]);
  const [activeBarIdx, setActiveBarIdx] = useState<number>(0);

  // Transport & Audio state (Zero-cost before first audio click; Tone.js lazy-loaded!)
  const [isPlaying, setIsPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [isExportingWav, setIsExportingWav] = useState(false);
  const [pianoVoicePref, setPianoVoicePref] = useState<PianoVoicePreference>('grand');

  // AI Worker state
  const [aiMode, setAiMode] = useState<AiMode>('chords_to_piano');
  const [precision, setPrecision] = useState<PrecisionBundle>('int8');
  const [targetBars, setTargetBars] = useState<number>(4);
  const [density, setDensity] = useState<number>(2);
  const [temperature, setTemperature] = useState<number>(0.75);
  const [chordGuidanceLambda, setChordGuidanceLambda] = useState<number>(1.8);
  const [infillStartBar, setInfillStartBar] = useState<number>(1);
  const [infillEndBar, setInfillEndBar] = useState<number>(2);
  const [grooveStyleIdx, setGrooveStyleIdx] = useState<number>(6);
  const [grooveFillBar, setGrooveFillBar] = useState<number>(3);
  const [isGenerating, setIsGenerating] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [telemetry, setTelemetry] = useState<GenerationTelemetry | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cachedModels, setCachedModels] = useState<string[]>([]);
  const [cachedBytesTotal, setCachedBytesTotal] = useState<number>(0);
  const [webGpuAvailable, setWebGpuAvailable] = useState<boolean>(false);

  const audioRef = useRef<StudioAudioEngine | null>(null);
  const audioLoadPromiseRef = useRef<Promise<StudioAudioEngine> | null>(null);
  const aiClientRef = useRef<AiWorkerClient | null>(null);
  const loadedDbRef = useRef(false);
  const projectRef = useRef(project);
  projectRef.current = project;
  const loopRef = useRef(loop);
  loopRef.current = loop;
  const pianoVoicePrefRef = useRef(pianoVoicePref);
  pianoVoicePrefRef.current = pianoVoicePref;
  const cacheStateRef = useRef({ cachedModels, cachedBytesTotal });
  cacheStateRef.current = { cachedModels, cachedBytesTotal };

  const ensureAudioEngine = useCallback(async (): Promise<StudioAudioEngine> => {
    if (audioRef.current) return audioRef.current;
    if (!audioLoadPromiseRef.current) {
      audioLoadPromiseRef.current = import('./audio/audioEngine').then((mod) => {
        const eng = new mod.StudioAudioEngine();
        eng.setPianoVoicePreference(pianoVoicePrefRef.current);
        eng.syncProject(
          projectRef.current.piano,
          projectRef.current.drums,
          projectRef.current.mixer,
          loopRef.current,
        );
        audioRef.current = eng;
        return eng;
      });
    }
    return audioLoadPromiseRef.current;
  }, []);

  const getTransportSeconds = useCallback(() => {
    return audioRef.current?.getTransportSeconds() ?? 0;
  }, []);

  const openCreditsRoute = useCallback(() => {
    setCreditsOpen(true);
    if (typeof window !== 'undefined' && window.location.pathname !== '/credits') {
      window.history.pushState({}, '', '/credits');
    }
  }, []);

  const closeCreditsRoute = useCallback(() => {
    setCreditsOpen(false);
    if (typeof window !== 'undefined' && window.location.pathname === '/credits') {
      window.history.pushState({}, '', '/');
    }
  }, []);

  useEffect(() => {
    const onPopState = () => {
      setCreditsOpen(window.location.pathname.replace(/\/+$/, '') === '/credits');
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const handleToggleLang = useCallback(() => {
    setLang((prev) => {
      const next: Lang = prev === 'id' ? 'en' : 'id';
      persistLang(next);
      return next;
    });
  }, []);

  const alignDrumsToBars = useCallback(
    (drums: DrumPiece, count: number, bpm: number, ts: TimeSigStr): DrumPiece => {
      const bars = Array.from({ length: count }, (_, idx) => {
        const existing = drums.bars[idx];
        return existing ?? { is_fill: idx === count - 1, hits: [] };
      });
      return {
        header: { ...drums.header, tempo_bpm: bpm, time_sig_str: ts, bars_count: count },
        bars,
      };
    },
    [],
  );

  // Initialize AI Worker & IndexedDB once (Tone.js stays unloaded until first audio interaction!)
  useEffect(() => {
    const client = new AiWorkerClient();
    client.onDownloadProgress = (p) => {
      setDownloadProgress(p);
      if (p.phase === 'ready') {
        setCachedModels((prev) => (prev.includes(p.modelKey) ? prev : [...prev, p.modelKey]));
      }
    };
    client.onCacheChanged = (keys, bytes) => {
      setCachedModels(keys);
      setCachedBytesTotal(bytes);
    };
    aiClientRef.current = client;

    client
      .init()
      .then((info) => {
        setWebGpuAvailable(info.webGpuAvailable);
        setCachedModels(info.cachedModels);
        setCachedBytesTotal(info.cachedBytesTotal);
      })
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      });

    void loadProjectFromIndexedDb().then((saved) => {
      loadedDbRef.current = true;
      if (saved && saved.piano && saved.drums) {
        setProject(saved);
      }
    });

    window.__CHORDACRAFT_BENCH__ = {
      waitReady: async () => {
        const info = await client.init();
        return {
          crossOriginIsolated: info.crossOriginIsolated,
          wasmThreads: info.wasmThreads,
          webGpuAvailable: info.webGpuAvailable,
          cachedModels: info.cachedModels,
          cachedBytesTotal: info.cachedBytesTotal,
        };
      },
      runGenerate: async (opts: BenchRunOptions) => {
        const cur = projectRef.current;
        const reqBars = opts.targetBars ?? 4;
        const reqMode = opts.mode;
        const reqPrec = opts.precision ?? 'int8';
        let workingPiano = cur.piano;
        if (reqMode === 'chords_to_piano' && workingPiano.bars.length !== reqBars) {
          const padded: PianoBar[] = Array.from({ length: reqBars }, (_, i) => {
            const src = workingPiano.bars[i % Math.max(1, workingPiano.bars.length)];
            return src ? { chords: src.chords, notes: [] } : { chords: [], notes: [] };
          });
          workingPiano = { ...workingPiano, bars: padded };
        }
        setIsGenerating(true);
        try {
          const res = await client.generate(
            {
              mode: reqMode,
              precision: reqPrec,
              piano: workingPiano,
              drums: cur.drums,
              targetBars: reqBars,
              density: opts.density ?? 2,
              temperature: opts.temperature ?? 0.75,
              topP: 0.9,
              repetitionPenalty: 1.12,
              chordGuidanceLambda: opts.chordGuidanceLambda ?? 1.8,
              infillStartBar: 1,
              infillEndBar: Math.min(2, Math.max(1, reqBars - 2)),
              grooveStyleIdx: opts.grooveStyleIdx ?? 6,
              grooveFillBar: opts.grooveFillBar ?? reqBars - 1,
              seed: opts.seed ?? 42,
            },
            (stream) => {
              setTelemetry(stream.telemetry);
            },
          );
          setTelemetry(res.telemetry);
          setProject((prev) => {
            if (res.piano) {
              return {
                ...prev,
                piano: res.piano,
                drums: alignDrumsToBars(
                  prev.drums,
                  res.piano.bars.length,
                  res.piano.header.tempo_bpm,
                  res.piano.header.time_sig_str as TimeSigStr,
                ),
              };
            }
            if (res.drums) {
              return { ...prev, drums: res.drums };
            }
            return prev;
          });
          return res.telemetry;
        } finally {
          setIsGenerating(false);
        }
      },
      clearCache: async () => {
        await client.clearCache();
      },
      getCacheState: () => cacheStateRef.current,
    };

    return () => {
      delete window.__CHORDACRAFT_BENCH__;
      audioRef.current?.dispose();
    };
  }, [alignDrumsToBars]);

  // Debounced IndexedDB autosave
  useEffect(() => {
    if (!loadedDbRef.current) return;
    const timer = setTimeout(() => {
      void saveProjectToIndexedDb(project);
    }, 600);
    return () => clearTimeout(timer);
  }, [project]);

  const barDurationSec = useMemo(
    () => calcBarDurationSec(project.piano.header.time_sig_str, project.piano.header.tempo_bpm),
    [project.piano.header.time_sig_str, project.piano.header.tempo_bpm],
  );

  // Sync Tone.Transport schedule ONLY when musical notes/bars/tempo/loop change (never on mixer drag!)
  useEffect(() => {
    audioRef.current?.syncProject(project.piano, project.drums, projectRef.current.mixer, loop);
  }, [project.piano, project.drums, loop]);

  // Separate lightweight effect for mixer gains/mute/solo/metronome
  useEffect(() => {
    audioRef.current?.applyMixer(project.mixer);
  }, [project.mixer]);

  const commitProject = useCallback((updater: (prev: StudioProject) => StudioProject, pushUndo = true) => {
    setProject((prev) => {
      if (pushUndo) {
        setUndoStack((st) => [...st.slice(-24), prev]);
        setRedoStack([]);
      }
      return updater(prev);
    });
  }, []);

  const handleUndo = useCallback(() => {
    setUndoStack((st) => {
      if (st.length === 0) return st;
      const last = st[st.length - 1];
      setProject((cur) => {
        setRedoStack((rs) => [...rs.slice(-24), cur]);
        return last;
      });
      return st.slice(0, -1);
    });
  }, []);

  const handleRedo = useCallback(() => {
    setRedoStack((rs) => {
      if (rs.length === 0) return rs;
      const next = rs[rs.length - 1];
      setProject((cur) => {
        setUndoStack((st) => [...st.slice(-24), cur]);
        return next;
      });
      return rs.slice(0, -1);
    });
  }, []);

  const handleTogglePlay = useCallback(async () => {
    const audio = await ensureAudioEngine();
    if (isPlaying) {
      audio.pause();
      setIsPlaying(false);
    } else {
      await audio.play();
      setIsPlaying(true);
    }
  }, [ensureAudioEngine, isPlaying]);

  const handleStop = useCallback(() => {
    audioRef.current?.stop();
    setIsPlaying(false);
  }, []);

  const handleToggleLoop = useCallback(() => {
    setLoop((l) => !l);
  }, []);

  const handleToggleMetronome = useCallback(() => {
    setProject((prev) => ({
      ...prev,
      mixer: { ...prev.mixer, metronomeEnabled: !prev.mixer.metronomeEnabled },
    }));
  }, []);

  // Global DAW Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && creditsOpen) {
        e.preventDefault();
        closeCreditsRoute();
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.code === 'Space') {
        e.preventDefault();
        void handleTogglePlay();
      } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [creditsOpen, closeCreditsRoute, handleTogglePlay, handleUndo, handleRedo]);

  const handleChangeBars = useCallback(
    (bars: PianoBar[]) => {
      commitProject((prev) => ({
        ...prev,
        piano: { ...prev.piano, bars },
        drums: alignDrumsToBars(
          prev.drums,
          Math.max(bars.length, prev.drums.bars.length),
          prev.piano.header.tempo_bpm,
          prev.piano.header.time_sig_str as TimeSigStr,
        ),
      }));
    },
    [commitProject, alignDrumsToBars],
  );

  const handleChangeBarChord = useCallback(
    (barIdx: number, chord: ChordEvent) => {
      commitProject((prev) => ({
        ...prev,
        piano: {
          ...prev.piano,
          bars: prev.piano.bars.map((b, idx) =>
            idx === barIdx ? { ...b, chords: chord.root === null ? [] : [chord] } : b,
          ),
        },
      }));
    },
    [commitProject],
  );

  const handlePreviewNote = useCallback(
    (pitch: number, velocity?: number) => {
      void ensureAudioEngine().then((a) => a.previewPianoNote(pitch, velocity));
    },
    [ensureAudioEngine],
  );

  const handlePreviewChord = useCallback(
    (rootPc: number, quality: string) => {
      void ensureAudioEngine().then((a) => a.previewChord(rootPc, quality));
    },
    [ensureAudioEngine],
  );

  const handlePreviewDrum = useCallback(
    (gmPitch: number, velocity?: number) => {
      void ensureAudioEngine().then((a) => a.previewDrumHit(gmPitch, velocity));
    },
    [ensureAudioEngine],
  );

  const handleSeekSeconds = useCallback(
    (sec: number) => {
      void ensureAudioEngine().then((a) => a.seekSeconds(sec));
    },
    [ensureAudioEngine],
  );

  const handleChangeBpm = useCallback(
    (bpm: number) => {
      commitProject((prev) => ({
        ...prev,
        piano: { ...prev.piano, header: { ...prev.piano.header, tempo_bpm: bpm } },
        drums: { ...prev.drums, header: { ...prev.drums.header, tempo_bpm: bpm } },
      }));
    },
    [commitProject],
  );

  const handleChangeTimeSig = useCallback(
    (ts: TimeSigStr) => {
      commitProject((prev) => ({
        ...prev,
        piano: { ...prev.piano, header: { ...prev.piano.header, time_sig_str: ts } },
        drums: { ...prev.drums, header: { ...prev.drums.header, time_sig_str: ts } },
      }));
    },
    [commitProject],
  );

  const handleChangeKey = useCallback(
    (root: number, isMinor: boolean) => {
      commitProject((prev) => ({
        ...prev,
        piano: {
          ...prev.piano,
          header: { ...prev.piano.header, key_root: root, key_is_minor: isMinor },
        },
      }));
    },
    [commitProject],
  );

  const handleSelectPreset = useCallback(
    (presetId: string) => {
      const found = STARTER_PRESETS.find((p) => p.id === presetId);
      if (found) {
        handleStop();
        setActiveBarIdx(0);
        commitProject(() => found.build());
      }
    },
    [handleStop, commitProject],
  );

  const handleGenerate = useCallback(async () => {
    const client = aiClientRef.current;
    if (!client) return;
    setErrorMsg(null);
    setIsGenerating(true);

    const cur = projectRef.current;
    let workingPiano = cur.piano;
    if (aiMode === 'chords_to_piano' && workingPiano.bars.length !== targetBars) {
      const padded: PianoBar[] = Array.from({ length: targetBars }, (_, i) => {
        const src = workingPiano.bars[i % Math.max(1, workingPiano.bars.length)];
        return src ? { chords: src.chords, notes: [] } : { chords: [], notes: [] };
      });
      workingPiano = { ...workingPiano, bars: padded };
    }

    const grooveTargetBars = Math.max(targetBars, cur.piano.bars.length);
    const snapshotBefore = cur;
    let pushedUndo = false;

    try {
      const res = await client.generate(
        {
          mode: aiMode,
          precision,
          piano: workingPiano,
          drums: cur.drums,
          targetBars: aiMode === 'add_groove' ? grooveTargetBars : targetBars,
          density,
          temperature,
          topP: 0.9,
          repetitionPenalty: 1.12,
          chordGuidanceLambda,
          infillStartBar,
          infillEndBar,
          grooveStyleIdx,
          grooveFillBar:
            aiMode === 'add_groove' && grooveFillBar >= 0 ? grooveTargetBars - 1 : -1,
        },
        (stream) => {
          setTelemetry(stream.telemetry);
          setProject((prev) => {
            if (!pushedUndo) {
              setUndoStack((st) => [...st.slice(-24), snapshotBefore]);
              setRedoStack([]);
              pushedUndo = true;
            }
            if (stream.piano) {
              const bLen = Math.max(stream.piano.bars.length, prev.drums.bars.length);
              return {
                ...prev,
                piano: stream.piano,
                drums: alignDrumsToBars(
                  prev.drums,
                  bLen,
                  stream.piano.header.tempo_bpm,
                  stream.piano.header.time_sig_str as TimeSigStr,
                ),
              };
            }
            if (stream.drums) {
              return { ...prev, drums: stream.drums };
            }
            return prev;
          });
        },
      );

      setTelemetry(res.telemetry);
      setProject((prev) => {
        if (!pushedUndo) {
          setUndoStack((st) => [...st.slice(-24), snapshotBefore]);
          setRedoStack([]);
          pushedUndo = true;
        }
        if (res.piano) {
          const bLen = res.piano.bars.length;
          return {
            ...prev,
            piano: res.piano,
            drums: alignDrumsToBars(
              prev.drums,
              bLen,
              res.piano.header.tempo_bpm,
              res.piano.header.time_sig_str as TimeSigStr,
            ),
          };
        }
        if (res.drums) {
          return { ...prev, drums: res.drums };
        }
        return prev;
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGenerating(false);
    }
  }, [
    aiMode,
    precision,
    targetBars,
    density,
    temperature,
    chordGuidanceLambda,
    infillStartBar,
    infillEndBar,
    grooveStyleIdx,
    grooveFillBar,
    alignDrumsToBars,
  ]);

  const handleAutoDetectChords = useCallback(async () => {
    const client = aiClientRef.current;
    if (!client) return;
    try {
      const cur = projectRef.current;
      const payload = cur.piano.bars.map((b) => ({
        pitches: b.notes.map((n) => n.pitch),
        weights: b.notes.map((n) => Math.max(1, n.duration_ticks)),
      }));
      const tokens = await client.detectBarChords(payload);
      commitProject((prev) => ({
        ...prev,
        piano: {
          ...prev.piano,
          bars: prev.piano.bars.map((b, idx) => {
            const parsed = parseChordTokenString(tokens[idx] ?? 'Chord_N');
            return { ...b, chords: parsed.root === null ? [] : [parsed] };
          }),
        },
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, [commitProject]);

  const handleExportMidi = useCallback(async () => {
    const client = aiClientRef.current;
    if (!client) return;
    try {
      const cur = projectRef.current;
      const bytes = await client.exportHumanizedMidi(cur.piano, cur.drums, Date.now() % 100_000);
      const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
        type: 'audio/midi',
      });
      const slug = cur.title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'chordacraft';
      triggerBlobDownload(blob, `${slug}.mid`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleExportWav = useCallback(async () => {
    setIsExportingWav(true);
    setErrorMsg(null);
    try {
      const cur = projectRef.current;
      const { renderProjectToWavBlob } = await import('./audio/audioEngine');
      const wavBlob = await renderProjectToWavBlob(cur.piano, cur.drums, cur.mixer);
      const slug = cur.title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'chordacraft';
      triggerBlobDownload(wavBlob, `${slug}.wav`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsExportingWav(false);
    }
  }, []);

  const handleImportMidi = useCallback(
    async (file: File) => {
      const client = aiClientRef.current;
      if (!client) return;
      try {
        const buf = await file.arrayBuffer();
        const imported = await client.importMidi(buf);
        commitProject((prev) => ({
          ...prev,
          title: file.name.replace(/\.(mid|midi)$/i, ''),
          piano: imported,
          drums: alignDrumsToBars(
            prev.drums,
            Math.max(1, imported.bars.length),
            imported.header.tempo_bpm,
            imported.header.time_sig_str as TimeSigStr,
          ),
        }));
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [commitProject, alignDrumsToBars],
  );

  const handleImportJson = useCallback(
    async (file: File) => {
      try {
        const parsed = JSON.parse(await file.text()) as StudioProject;
        if (!parsed.piano || !parsed.drums) throw new Error('Invalid ChordaCraft .json project');
        commitProject(() => parsed);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [commitProject],
  );

  const handleChangePianoVoice = useCallback((pref: PianoVoicePreference) => {
    setPianoVoicePref(pref);
    audioRef.current?.setPianoVoicePreference(pref);
  }, []);

  const handleChangeMixer = useCallback((m: MixerState) => {
    setProject((prev) => ({ ...prev, mixer: m }));
  }, []);

  const handleChangeDrums = useCallback(
    (d: DrumPiece) => {
      commitProject((prev) => ({ ...prev, drums: d }));
    },
    [commitProject],
  );

  const handleClearPiano = useCallback(() => {
    commitProject((prev) => ({
      ...prev,
      piano: { ...prev.piano, bars: prev.piano.bars.map((b) => ({ ...b, notes: [] })) },
    }));
  }, [commitProject]);

  const handleClearDrums = useCallback(() => {
    commitProject((prev) => ({
      ...prev,
      drums: { ...prev.drums, bars: prev.drums.bars.map((b) => ({ ...b, hits: [] })) },
    }));
  }, [commitProject]);

  const handleSelectInfillBar = useCallback(
    (barIdx: number) => {
      if (barIdx < infillStartBar) setInfillStartBar(barIdx);
      else if (barIdx > infillEndBar) setInfillEndBar(barIdx);
      else {
        setInfillStartBar(barIdx);
        setInfillEndBar(barIdx);
      }
    },
    [infillStartBar, infillEndBar],
  );

  const handlePreload = useCallback(() => {
    setErrorMsg(null);
    void aiClientRef.current
      ?.preload(precision)
      .then((summary) => {
        setCachedModels(summary.keys);
        setCachedBytesTotal(summary.bytesTotal);
      })
      .catch((e) => setErrorMsg(String(e)));
  }, [precision]);

  const handleClearCache = useCallback(() => {
    void aiClientRef.current?.clearCache();
  }, []);

  const handleCancelGenerate = useCallback(() => {
    aiClientRef.current?.cancel();
  }, []);

  const handleExportJson = useCallback(() => {
    exportProjectJsonFile(projectRef.current);
  }, []);

  const handleChangeTargetBars = useCallback((n: number) => {
    setTargetBars(n);
    setGrooveFillBar((cur) => (cur < 0 ? -1 : n - 1));
  }, []);

  const handleChangeInfillRange = useCallback((s: number, e: number) => {
    setInfillStartBar(s);
    setInfillEndBar(e);
  }, []);

  return (
    <>
      {/* Lightweight CSS ambient layers (zero feTurbulence / 3D GPU overhead) */}
      <div className="bg-curves" aria-hidden="true" />
      <div className="bg-grid" aria-hidden="true" />

      <main className="studio-shell">
        <TransportBar
          lang={lang}
          t={t}
          isExportingWav={isExportingWav}
          isGenerating={isGenerating}
          precision={precision}
          cachedModels={cachedModels}
          cachedBytesTotal={cachedBytesTotal}
          webGpuAvailable={webGpuAvailable}
          downloadProgress={downloadProgress}
          telemetry={telemetry}
          onToggleLang={handleToggleLang}
          onOpenCredits={openCreditsRoute}
          onImportMidi={(f) => void handleImportMidi(f)}
          onExportMidi={() => void handleExportMidi()}
          onExportWav={() => void handleExportWav()}
          onExportJson={handleExportJson}
          onImportJson={(f) => void handleImportJson(f)}
          onChangePrecision={setPrecision}
          onPreload={handlePreload}
          onClearCache={handleClearCache}
        />

        {/* MAIN 2-COLUMN HERO STAGE */}
        <section className="hero-grid">
          <TurntableStage
            t={t}
            isPlaying={isPlaying}
            loop={loop}
            metronomeEnabled={project.mixer.metronomeEnabled}
            bpm={project.piano.header.tempo_bpm}
            timeSig={project.piano.header.time_sig_str as TimeSigStr}
            keyRoot={project.piano.header.key_root}
            keyIsMinor={project.piano.header.key_is_minor}
            bars={project.piano.bars}
            activeBarIdx={activeBarIdx}
            barDurationSec={barDurationSec}
            getTransportSeconds={getTransportSeconds}
            onTogglePlay={() => void handleTogglePlay()}
            onStop={handleStop}
            onToggleLoop={handleToggleLoop}
            onToggleMetronome={handleToggleMetronome}
          />

          <AiControlPanel
            t={t}
            mode={aiMode}
            bpm={project.piano.header.tempo_bpm}
            timeSig={project.piano.header.time_sig_str as TimeSigStr}
            keyRoot={project.piano.header.key_root}
            keyIsMinor={project.piano.header.key_is_minor}
            bars={project.piano.bars}
            activeBarIdx={activeBarIdx}
            targetBars={targetBars}
            density={density}
            temperature={temperature}
            chordGuidanceLambda={chordGuidanceLambda}
            infillStartBar={infillStartBar}
            infillEndBar={infillEndBar}
            grooveStyleIdx={grooveStyleIdx}
            grooveFillBar={grooveFillBar}
            isGenerating={isGenerating}
            downloadProgress={downloadProgress}
            telemetry={telemetry}
            errorMsg={errorMsg}
            onChangeMode={setAiMode}
            onSelectPreset={handleSelectPreset}
            onSelectActiveBar={setActiveBarIdx}
            onChangeBarChord={handleChangeBarChord}
            onPreviewChord={handlePreviewChord}
            onChangeBpm={handleChangeBpm}
            onChangeTimeSig={handleChangeTimeSig}
            onChangeKey={handleChangeKey}
            onChangeTargetBars={handleChangeTargetBars}
            onChangeDensity={setDensity}
            onChangeTemperature={setTemperature}
            onChangeChordGuidance={setChordGuidanceLambda}
            onChangeInfillRange={handleChangeInfillRange}
            onChangeGrooveStyle={setGrooveStyleIdx}
            onChangeGrooveFillBar={setGrooveFillBar}
            onGenerate={() => void handleGenerate()}
            onCancel={handleCancelGenerate}
            onAutoDetectChords={() => void handleAutoDetectChords()}
          />
        </section>

        {/* BOTTOM FULL-WIDTH LACQUERED STUDIO DECK */}
        <section className="studio-deck">
          <div className="deck-header">
            <div className="flex flex-wrap items-center gap-3">
              <span className="deck-header-title">{t.deckTitle}</span>
              {showQuickGuide && (
                <div className="inline-flex items-center gap-1.5 rounded-full border border-[#d8b56a]/30 bg-[#1a0d06] px-2.5 py-0.5 text-[11px] text-[#e9d2a2]">
                  <Compass className="h-3 w-3 shrink-0 text-[#f5d882]" />
                  <span>{t.quickStartText}</span>
                  <button
                    type="button"
                    onClick={() => setShowQuickGuide(false)}
                    title={t.dismissHint}
                    aria-label={t.dismissHint}
                    className="ml-0.5 text-[#a8906e] hover:text-[#fff7e4]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden text-[11px] text-[#a69171] xl:inline">{t.canvasHint}</span>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={handleUndo}
                  disabled={undoStack.length === 0}
                  title={t.undoTitle}
                  aria-label={t.undoTitle}
                  className="ms-btn disabled:opacity-35"
                  style={{ width: 26, height: 26 }}
                >
                  <Undo2 className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={handleRedo}
                  disabled={redoStack.length === 0}
                  title={t.redoTitle}
                  aria-label={t.redoTitle}
                  className="ms-btn disabled:opacity-35"
                  style={{ width: 26, height: 26 }}
                >
                  <Redo2 className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setPxPerBar((v) => Math.max(140, Math.min(360, v - 40)))}
                  title={t.zoomOut}
                  aria-label={t.zoomOut}
                  className="ms-btn"
                  style={{ width: 26, height: 26 }}
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setPxPerBar((v) => Math.max(140, Math.min(360, v + 40)))}
                  title={t.zoomIn}
                  aria-label={t.zoomIn}
                  className="ms-btn"
                  style={{ width: 26, height: 26 }}
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setRowH((v) => Math.max(10, Math.min(24, v - 2)))}
                  title="Perkecil Tuts / Zoom Out Keys"
                  aria-label="Zoom Out Keys"
                  className="ms-btn hidden sm:inline-flex"
                  style={{ width: 26, height: 26 }}
                >
                  <Minus className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setRowH((v) => Math.max(10, Math.min(24, v + 2)))}
                  title="Perbesar Tuts / Zoom In Keys"
                  aria-label="Zoom In Keys"
                  className="ms-btn hidden sm:inline-flex"
                  style={{ width: 26, height: 26 }}
                >
                  <Plus className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          <div className="deck-layout">
            <div className="roll-and-drums">
              <PianoRollCanvas
                t={t}
                piano={project.piano}
                pxPerBar={pxPerBar}
                rowH={rowH}
                aiMode={aiMode}
                infillStartBar={infillStartBar}
                infillEndBar={infillEndBar}
                getTransportSeconds={getTransportSeconds}
                barDurationSec={barDurationSec}
                isPlaying={isPlaying}
                onChangeBars={handleChangeBars}
                onSeekSeconds={handleSeekSeconds}
                onPreviewNote={handlePreviewNote}
                onPreviewChord={handlePreviewChord}
                onSelectInfillBar={handleSelectInfillBar}
              />

              <DrumGridCanvas
                t={t}
                drums={project.drums}
                pxPerBar={pxPerBar}
                getTransportSeconds={getTransportSeconds}
                barDurationSec={barDurationSec}
                isPlaying={isPlaying}
                onChangeDrums={handleChangeDrums}
                onPreviewDrum={handlePreviewDrum}
              />
            </div>

            <MixerStrip
              t={t}
              mixer={project.mixer}
              pianoVoicePref={pianoVoicePref}
              onChangeMixer={handleChangeMixer}
              onChangePianoVoice={handleChangePianoVoice}
              onClearPiano={handleClearPiano}
              onClearDrums={handleClearDrums}
            />
          </div>
        </section>
      </main>

      {creditsOpen && (
        <Suspense fallback={null}>
          <CreditsModal open={creditsOpen} t={t} onClose={closeCreditsRoute} />
        </Suspense>
      )}
    </>
  );
};

export default App;
