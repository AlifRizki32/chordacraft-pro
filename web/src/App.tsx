import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Compass, X } from 'lucide-react';
import {
  PianoVoicePreference,
  StudioAudioEngine,
  barDurationSeconds,
  renderProjectToWavBlob,
} from './audio/audioEngine';
import { AiControlPanel } from './components/AiControlPanel';
import { CreditsModal } from './components/CreditsModal';
import { DrumGridCanvas } from './components/DrumGridCanvas';
import { PianoRollCanvas } from './components/PianoRollCanvas';
import { TransportBar } from './components/TransportBar';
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

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>(() => getInitialLang());
  const t = TRANSLATIONS[lang];

  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1024 : true,
  );
  const [creditsOpen, setCreditsOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.location.pathname.replace(/\/+$/, '') === '/credits' : false,
  );
  const [showQuickGuide, setShowQuickGuide] = useState<boolean>(true);
  const [pxPerBar, setPxPerBar] = useState<number>(210);
  const [rowH, setRowH] = useState<number>(13);

  const [project, setProject] = useState<StudioProject>(() => STARTER_PRESETS[0].build());
  const [undoStack, setUndoStack] = useState<StudioProject[]>([]);
  const [redoStack, setRedoStack] = useState<StudioProject[]>([]);

  // Transport & Playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [barBeatLabel, setBarBeatLabel] = useState('001.1');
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
  const [grooveStyleIdx, setGrooveStyleIdx] = useState<number>(6); // Pop
  const [grooveFillBar, setGrooveFillBar] = useState<number>(3);
  const [isGenerating, setIsGenerating] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [telemetry, setTelemetry] = useState<GenerationTelemetry | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cachedModels, setCachedModels] = useState<string[]>([]);
  const [cachedBytesTotal, setCachedBytesTotal] = useState<number>(0);
  const [webGpuAvailable, setWebGpuAvailable] = useState<boolean>(false);

  // Synced horizontal scroll across Chord Track, Piano Roll, and Drum Grid
  const [scrollLeft, setScrollLeft] = useState(0);

  const audioRef = useRef<StudioAudioEngine | null>(null);
  const aiClientRef = useRef<AiWorkerClient | null>(null);
  const loadedDbRef = useRef(false);
  const projectRef = useRef(project);
  projectRef.current = project;
  const cacheStateRef = useRef({ cachedModels, cachedBytesTotal });
  cacheStateRef.current = { cachedModels, cachedBytesTotal };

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

  // Initialize AudioEngine & AI Worker once
  useEffect(() => {
    const audio = new StudioAudioEngine();
    audioRef.current = audio;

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

    // Expose deterministic browser benchmark hook for automated Playwright tests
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
      audio.dispose();
    };
  }, [alignDrumsToBars]);

  // Debounced IndexedDB autosave
  useEffect(() => {
    if (!loadedDbRef.current) return;
    const timer = setTimeout(() => {
      void saveProjectToIndexedDb(project);
    }, 500);
    return () => clearTimeout(timer);
  }, [project]);

  const barDurationSec = useMemo(
    () => barDurationSeconds(project.piano.header.time_sig_str, project.piano.header.tempo_bpm),
    [project.piano.header.time_sig_str, project.piano.header.tempo_bpm],
  );

  useEffect(() => {
    audioRef.current?.syncProject(project.piano, project.drums, project.mixer, loop);
  }, [project.piano, project.drums, project.mixer, loop]);

  // Update Bar.Beat monospace LCD while playing
  useEffect(() => {
    if (!isPlaying) return;
    const beatsPerBar =
      project.piano.header.time_sig_str === '3/4' || project.piano.header.time_sig_str === '6/8' ? 3 : 4;
    let raf = 0;
    const tick = () => {
      const sec = audioRef.current?.getTransportSeconds() ?? 0;
      const barFloat = barDurationSec > 0 ? sec / barDurationSec : 0;
      const barNum = Math.floor(barFloat) + 1;
      const beatNum = Math.floor((barFloat - Math.floor(barFloat)) * beatsPerBar) + 1;
      setBarBeatLabel(`${String(barNum).padStart(3, '0')}.${beatNum}`);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, barDurationSec, project.piano.header.time_sig_str]);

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
    const audio = audioRef.current;
    if (!audio) return;
    if (isPlaying) {
      audio.pause();
      setIsPlaying(false);
    } else {
      await audio.play();
      setIsPlaying(true);
    }
  }, [isPlaying]);

  const handleStop = useCallback(() => {
    audioRef.current?.stop();
    setIsPlaying(false);
    setBarBeatLabel('001.1');
  }, []);

  // Global DAW Keyboard Shortcuts: Space = Play/Pause, Ctrl+Z = Undo, Ctrl+Y / Ctrl+Shift+Z = Redo, Esc = Close modal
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

  const handleChangeBars = (bars: PianoBar[]) => {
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
  };

  const handleGenerate = async () => {
    const client = aiClientRef.current;
    if (!client) return;
    setErrorMsg(null);
    setIsGenerating(true);

    let workingPiano = project.piano;
    if (aiMode === 'chords_to_piano' && workingPiano.bars.length !== targetBars) {
      const padded: PianoBar[] = Array.from({ length: targetBars }, (_, i) => {
        const src = workingPiano.bars[i % Math.max(1, workingPiano.bars.length)];
        return src ? { chords: src.chords, notes: [] } : { chords: [], notes: [] };
      });
      workingPiano = { ...workingPiano, bars: padded };
    }

    const grooveTargetBars = Math.max(targetBars, project.piano.bars.length);
    const snapshotBefore = project;
    let pushedUndo = false;

    try {
      const res = await client.generate(
        {
          mode: aiMode,
          precision,
          piano: workingPiano,
          drums: project.drums,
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
  };

  const handleAutoDetectChords = async () => {
    const client = aiClientRef.current;
    if (!client) return;
    try {
      const payload = project.piano.bars.map((b) => ({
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
  };

  const handleExportMidi = async () => {
    const client = aiClientRef.current;
    if (!client) return;
    try {
      const bytes = await client.exportHumanizedMidi(project.piano, project.drums, Date.now() % 100_000);
      const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
        type: 'audio/midi',
      });
      const slug = project.title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'chordacraft';
      triggerBlobDownload(blob, `${slug}.mid`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportWav = async () => {
    setIsExportingWav(true);
    setErrorMsg(null);
    try {
      const wavBlob = await renderProjectToWavBlob(project.piano, project.drums, project.mixer);
      const slug = project.title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'chordacraft';
      triggerBlobDownload(wavBlob, `${slug}.wav`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsExportingWav(false);
    }
  };

  const handleImportMidi = async (file: File) => {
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
  };

  const handleImportJson = async (file: File) => {
    try {
      const parsed = JSON.parse(await file.text()) as StudioProject;
      if (!parsed.piano || !parsed.drums) throw new Error('Invalid ChordaCraft .json project');
      commitProject(() => parsed);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleChangePianoVoice = (pref: PianoVoicePreference) => {
    setPianoVoicePref(pref);
    audioRef.current?.setPianoVoicePreference(pref);
  };

  return (
    <div className="relative flex h-screen flex-col overflow-hidden bg-[#F4F6FB] text-[#1E293B]">
      {/* 3 Soft Blurred Ambient Mesh Light Orbs (Indigo, Coral-Peach, Sky Blue) */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden" aria-hidden="true">
        <div
          className="absolute -left-28 -top-24 h-[440px] w-[440px] rounded-full blur-[110px]"
          style={{ background: '#6366F1', opacity: 0.16 }}
        />
        <div
          className="absolute -bottom-28 right-8 h-[420px] w-[420px] rounded-full blur-[115px]"
          style={{ background: '#FB7185', opacity: 0.14 }}
        />
        <div
          className="absolute right-[24%] top-[-110px] h-[360px] w-[360px] rounded-full blur-[105px]"
          style={{ background: '#38BDF8', opacity: 0.15 }}
        />
      </div>

      {/* Floating Single-Row Top Dock */}
      <TransportBar
        lang={lang}
        t={t}
        sidebarOpen={sidebarOpen}
        isPlaying={isPlaying}
        loop={loop}
        bpm={project.piano.header.tempo_bpm}
        timeSig={project.piano.header.time_sig_str as TimeSigStr}
        keyRoot={project.piano.header.key_root}
        keyIsMinor={project.piano.header.key_is_minor}
        metronomeEnabled={project.mixer.metronomeEnabled}
        barBeatLabel={barBeatLabel}
        isExportingWav={isExportingWav}
        isGenerating={isGenerating}
        precision={precision}
        cachedModels={cachedModels}
        cachedBytesTotal={cachedBytesTotal}
        webGpuAvailable={webGpuAvailable}
        downloadProgress={downloadProgress}
        telemetry={telemetry}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        onToggleLang={handleToggleLang}
        onOpenCredits={openCreditsRoute}
        onTogglePlay={() => void handleTogglePlay()}
        onStop={handleStop}
        onToggleLoop={() => setLoop((l) => !l)}
        onChangeBpm={(bpm) =>
          commitProject((prev) => ({
            ...prev,
            piano: { ...prev.piano, header: { ...prev.piano.header, tempo_bpm: bpm } },
            drums: { ...prev.drums, header: { ...prev.drums.header, tempo_bpm: bpm } },
          }))
        }
        onChangeTimeSig={(ts) =>
          commitProject((prev) => ({
            ...prev,
            piano: { ...prev.piano, header: { ...prev.piano.header, time_sig_str: ts } },
            drums: { ...prev.drums, header: { ...prev.drums.header, time_sig_str: ts } },
          }))
        }
        onChangeKey={(root, isMinor) =>
          commitProject((prev) => ({
            ...prev,
            piano: {
              ...prev.piano,
              header: { ...prev.piano.header, key_root: root, key_is_minor: isMinor },
            },
          }))
        }
        onToggleMetronome={() =>
          setProject((prev) => ({
            ...prev,
            mixer: { ...prev.mixer, metronomeEnabled: !prev.mixer.metronomeEnabled },
          }))
        }
        onSelectPreset={(presetId) => {
          const found = STARTER_PRESETS.find((p) => p.id === presetId);
          if (found) {
            handleStop();
            commitProject(() => found.build());
          }
        }}
        onImportMidi={(f) => void handleImportMidi(f)}
        onExportMidi={() => void handleExportMidi()}
        onExportWav={() => void handleExportWav()}
        onExportJson={() => exportProjectJsonFile(project)}
        onImportJson={(f) => void handleImportJson(f)}
        onChangePrecision={setPrecision}
        onPreload={() => {
          setErrorMsg(null);
          void aiClientRef.current
            ?.preload(precision)
            .then((summary) => {
              setCachedModels(summary.keys);
              setCachedBytesTotal(summary.bytesTotal);
            })
            .catch((e) => setErrorMsg(String(e)));
        }}
        onClearCache={() => void aiClientRef.current?.clearCache()}
      />

      {/* Floating 3D Main Workspace: Left Guided Creation Sidebar + Right Piano Roll & Drum Deck */}
      <div className="relative z-10 flex min-h-0 flex-1 flex-col gap-3 p-2.5 sm:p-3.5 lg:flex-row">
        {sidebarOpen && (
          <AiControlPanel
            t={t}
            mode={aiMode}
            targetBars={targetBars}
            density={density}
            temperature={temperature}
            chordGuidanceLambda={chordGuidanceLambda}
            infillStartBar={infillStartBar}
            infillEndBar={infillEndBar}
            totalBars={project.piano.bars.length}
            grooveStyleIdx={grooveStyleIdx}
            grooveFillBar={grooveFillBar}
            isGenerating={isGenerating}
            downloadProgress={downloadProgress}
            telemetry={telemetry}
            errorMsg={errorMsg}
            mixer={project.mixer}
            pianoVoicePref={pianoVoicePref}
            onChangeMode={setAiMode}
            onChangeTargetBars={(n) => {
              setTargetBars(n);
              setGrooveFillBar((cur) => (cur < 0 ? -1 : n - 1));
            }}
            onChangeDensity={setDensity}
            onChangeTemperature={setTemperature}
            onChangeChordGuidance={setChordGuidanceLambda}
            onChangeInfillRange={(s, e) => {
              setInfillStartBar(s);
              setInfillEndBar(e);
            }}
            onChangeGrooveStyle={setGrooveStyleIdx}
            onChangeGrooveFillBar={setGrooveFillBar}
            onGenerate={() => void handleGenerate()}
            onCancel={() => aiClientRef.current?.cancel()}
            onAutoDetectChords={() => void handleAutoDetectChords()}
            onChangeMixer={(m: MixerState) => setProject((prev) => ({ ...prev, mixer: m }))}
            onChangePianoVoice={handleChangePianoVoice}
            onClearPiano={() =>
              commitProject((prev) => ({
                ...prev,
                piano: {
                  ...prev.piano,
                  bars: prev.piano.bars.map((b) => ({ ...b, notes: [] })),
                },
              }))
            }
            onClearDrums={() =>
              commitProject((prev) => ({
                ...prev,
                drums: {
                  ...prev.drums,
                  bars: prev.drums.bars.map((b) => ({ ...b, hits: [] })),
                },
              }))
            }
          />
        )}

        <main className="flex min-h-0 min-w-0 flex-1 flex-col gap-2.5">
          {/* Dismissible 1-Line Quick-Start Guide Strip */}
          {showQuickGuide && (
            <div className="card-3d flex shrink-0 items-center justify-between gap-2 rounded-2xl px-3.5 py-1.5 text-xs">
              <div className="flex min-w-0 items-center gap-2 text-slate-600">
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-lg bg-indigo-100 text-indigo-600">
                  <Compass className="h-3.5 w-3.5" />
                </span>
                <span className="truncate font-semibold">{t.quickStartText}</span>
              </div>
              <button
                type="button"
                onClick={() => setShowQuickGuide(false)}
                title={t.dismissHint}
                aria-label={t.dismissHint}
                className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {/* Upper Floating Card: Bright 3D Piano Roll + Chord Track */}
          <PianoRollCanvas
            t={t}
            piano={project.piano}
            pxPerBar={pxPerBar}
            rowH={rowH}
            aiMode={aiMode}
            infillStartBar={infillStartBar}
            infillEndBar={infillEndBar}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            getTransportSeconds={() => audioRef.current?.getTransportSeconds() ?? 0}
            barDurationSec={barDurationSec}
            isPlaying={isPlaying}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onZoomX={(delta) => setPxPerBar((v) => Math.max(140, Math.min(360, v + delta)))}
            onZoomY={(delta) => setRowH((v) => Math.max(10, Math.min(24, v + delta)))}
            onChangeBars={handleChangeBars}
            onSeekSeconds={(sec) => audioRef.current?.seekSeconds(sec)}
            onPreviewNote={(p, v) => void audioRef.current?.previewPianoNote(p, v)}
            onPreviewChord={(r, q) => void audioRef.current?.previewChord(r, q)}
            onSelectInfillBar={(barIdx) => {
              if (barIdx < infillStartBar) setInfillStartBar(barIdx);
              else if (barIdx > infillEndBar) setInfillEndBar(barIdx);
              else {
                setInfillStartBar(barIdx);
                setInfillEndBar(barIdx);
              }
            }}
            scrollLeft={scrollLeft}
            onScrollLeftChange={setScrollLeft}
          />

          {/* Lower Floating Card: 3D Step-Sequencer Groove Drum Deck */}
          <DrumGridCanvas
            t={t}
            drums={project.drums}
            pxPerBar={pxPerBar}
            getTransportSeconds={() => audioRef.current?.getTransportSeconds() ?? 0}
            barDurationSec={barDurationSec}
            isPlaying={isPlaying}
            scrollLeft={scrollLeft}
            onScrollLeftChange={setScrollLeft}
            onChangeDrums={(d) => commitProject((prev) => ({ ...prev, drums: d }))}
            onPreviewDrum={(gm, v) => void audioRef.current?.previewDrumHit(gm, v)}
          />
        </main>
      </div>

      <CreditsModal open={creditsOpen} t={t} onClose={closeCreditsRoute} />
    </div>
  );
};

export default App;
