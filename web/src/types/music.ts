export type TimeSigStr = '4/4' | '3/4' | '6/8';
export type AiMode = 'chords_to_piano' | 'continue' | 'infill' | 'add_groove';
export type PrecisionBundle = 'int8' | 'fp16';

export interface HarmoniaHeader {
  task: 'Continue' | 'Fim';
  key_root: number;
  key_is_minor: boolean;
  density: number;
  time_sig_str: string;
  tempo_bpm: number;
}

export interface PianoNote {
  pos: number;
  pitch: number;
  velocity: number;
  duration_ticks: number;
}

export interface ChordEvent {
  pos: number;
  root: number | null;
  quality: string | null;
}

export interface PianoBar {
  chords: ChordEvent[];
  notes: PianoNote[];
}

export interface PianoPiece {
  header: HarmoniaHeader;
  bars: PianoBar[];
  fim_prefix_bars: PianoBar[];
  fim_suffix_bars: PianoBar[];
}

export interface GrooveHeader {
  style_idx: number;
  tempo_bpm: number;
  time_sig_str: string;
  is_fill_mode: boolean;
  bars_count: number;
}

export interface DrumHit {
  pos: number;
  gm_pitch: number;
  velocity: number;
}

export interface DrumBar {
  is_fill: boolean;
  hits: DrumHit[];
}

export interface DrumPiece {
  header: GrooveHeader;
  bars: DrumBar[];
}

export interface MixerState {
  pianoVolumeDb: number;
  pianoMuted: boolean;
  pianoSolo: boolean;
  drumsVolumeDb: number;
  drumsMuted: boolean;
  drumsSolo: boolean;
  metronomeEnabled: boolean;
}

export interface StudioProject {
  id: string;
  title: string;
  updatedAtUtc: string;
  piano: PianoPiece;
  drums: DrumPiece;
  mixer: MixerState;
}

export interface ModelKvMeta {
  opset_version: number;
  vocab_size: number;
  hidden_size: number;
  num_layers: number;
  num_heads: number;
  num_kv_heads: number;
  head_dim: number;
  max_context: number;
  past_kv_dtype: string;
  input_names: string[];
  output_names: string[];
}

export interface ModelArtifactMeta {
  filename: string;
  precision: string;
  recommended_for: string;
  single_file: boolean;
  size_bytes: number;
  size_mb: number;
  sha256: string;
  url: string;
  kv_cache: ModelKvMeta;
}

export interface ModelsManifest {
  schema_version: string;
  release_version: string;
  git_commit: string;
  repo_id: string;
  base_resolve_url: string;
  default_bundle: {
    desktop_high_ram: string[];
    desktop_standard: string[];
    mobile: string[];
  };
  vocab: {
    filename: string;
    size_bytes: number;
    sha256: string;
    url: string;
  };
  models: Record<string, ModelArtifactMeta>;
}

export interface DownloadProgress {
  modelKey: string;
  filename: string;
  loadedBytes: number;
  totalBytes: number;
  percent: number;
  phase: 'checking_cache' | 'downloading' | 'verifying_sha256' | 'compiling_session' | 'ready';
}

export interface GenerateRequest {
  requestId: string;
  mode: AiMode;
  precision: PrecisionBundle;
  piano: PianoPiece;
  drums: DrumPiece;
  targetBars: number; // 4 or 8
  density: number; // 1..4
  temperature: number; // 0.50..1.10
  topP: number;
  repetitionPenalty: number;
  chordGuidanceLambda: number;
  infillStartBar: number; // 0-based inclusive
  infillEndBar: number; // 0-based inclusive
  grooveStyleIdx: number;
  grooveFillBar: number; // -1 for none, else 0-based
  seed?: number;
}

export interface GenerationTelemetry {
  ttftMs: number;
  tokensGenerated: number;
  tokPerSec: number;
  barsDone: number;
  elapsedMs: number;
  backend: string;
}

export type WorkerOutboundMessage =
  | {
      type: 'ready';
      crossOriginIsolated: boolean;
      wasmThreads: number;
      webGpuAvailable: boolean;
      cachedModels: string[];
      styles: string[];
    }
  | { type: 'download-progress'; progress: DownloadProgress }
  | {
      type: 'stream-update';
      requestId: string;
      mode: AiMode;
      piano?: PianoPiece;
      drums?: DrumPiece;
      telemetry: GenerationTelemetry;
    }
  | {
      type: 'complete';
      requestId: string;
      mode: AiMode;
      piano?: PianoPiece;
      drums?: DrumPiece;
      telemetry: GenerationTelemetry;
      aborted: boolean;
    }
  | { type: 'cache-cleared'; cachedModels: string[] }
  | { type: 'error'; requestId?: string; message: string };
