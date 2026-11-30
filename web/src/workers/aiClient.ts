import {
  DownloadProgress,
  DrumPiece,
  GenerateRequest,
  GenerationTelemetry,
  PianoPiece,
  PrecisionBundle,
  WorkerOutboundMessage,
} from '../types/music';

export interface WorkerReadyInfo {
  crossOriginIsolated: boolean;
  wasmThreads: number;
  webGpuAvailable: boolean;
  cachedModels: string[];
  cachedBytesTotal: number;
  styles: string[];
}

export class AiWorkerClient {
  private worker: Worker;
  private rpcCounter = 0;
  private pendingRpc = new Map<string, { resolve: (val: unknown) => void; reject: (err: Error) => void }>();
  private readyPromise: Promise<WorkerReadyInfo>;
  private activeGen: {
    requestId: string;
    onStream: (update: { piano?: PianoPiece; drums?: DrumPiece; telemetry: GenerationTelemetry }) => void;
    resolve: (res: { piano?: PianoPiece; drums?: DrumPiece; telemetry: GenerationTelemetry; aborted: boolean }) => void;
    reject: (err: Error) => void;
  } | null = null;

  public onDownloadProgress?: (progress: DownloadProgress) => void;
  public onCacheChanged?: (cachedModels: string[], cachedBytesTotal: number) => void;

  constructor() {
    this.worker = new Worker(new URL('./aiWorker.ts', import.meta.url), { type: 'module' });
    this.readyPromise = new Promise<WorkerReadyInfo>((resolveReady, rejectReady) => {
      const handleMessage = (ev: MessageEvent) => {
        const msg = ev.data as WorkerOutboundMessage | { type: 'rpc-ok' | 'rpc-err'; rpcId: string; result?: unknown; message?: string };
        if (msg.type === 'ready') {
          resolveReady(msg);
          return;
        }
        if (msg.type === 'download-progress') {
          this.onDownloadProgress?.(msg.progress);
          return;
        }
        if (msg.type === 'cache-cleared') {
          this.onCacheChanged?.(msg.cachedModels, msg.cachedBytesTotal);
          return;
        }
        if (msg.type === 'rpc-ok') {
          const p = this.pendingRpc.get(msg.rpcId);
          if (p) {
            this.pendingRpc.delete(msg.rpcId);
            p.resolve(msg.result);
          }
          return;
        }
        if (msg.type === 'rpc-err') {
          const p = this.pendingRpc.get(msg.rpcId);
          if (p) {
            this.pendingRpc.delete(msg.rpcId);
            p.reject(new Error(msg.message || 'Worker RPC failed'));
          }
          return;
        }
        if (msg.type === 'stream-update') {
          if (this.activeGen && this.activeGen.requestId === msg.requestId) {
            this.activeGen.onStream({ piano: msg.piano, drums: msg.drums, telemetry: msg.telemetry });
          }
          return;
        }
        if (msg.type === 'complete') {
          this.onCacheChanged?.(msg.cachedModels, msg.cachedBytesTotal);
          if (this.activeGen && this.activeGen.requestId === msg.requestId) {
            const g = this.activeGen;
            this.activeGen = null;
            g.resolve({ piano: msg.piano, drums: msg.drums, telemetry: msg.telemetry, aborted: msg.aborted });
          }
          return;
        }
        if (msg.type === 'error') {
          const err = new Error(msg.message);
          if (this.activeGen && (!msg.requestId || msg.requestId === this.activeGen.requestId)) {
            const g = this.activeGen;
            this.activeGen = null;
            g.reject(err);
          } else {
            rejectReady(err);
          }
        }
      };
      this.worker.addEventListener('message', handleMessage);
      this.worker.addEventListener('error', (err) => {
        const e = new Error(err.message || 'AI worker crashed');
        if (this.activeGen) {
          this.activeGen.reject(e);
          this.activeGen = null;
        }
        rejectReady(e);
      });
    });

    this.worker.postMessage({ type: 'init' });
  }

  init(): Promise<WorkerReadyInfo> {
    return this.readyPromise;
  }

  private callRpc<T>(type: string, payload: Record<string, unknown>, transfer?: Transferable[]): Promise<T> {
    const rpcId = `rpc-${++this.rpcCounter}`;
    return new Promise<T>((resolve, reject) => {
      this.pendingRpc.set(rpcId, {
        resolve: (v) => resolve(v as T),
        reject,
      });
      if (transfer && transfer.length > 0) {
        this.worker.postMessage({ type, rpcId, ...payload }, transfer);
      } else {
        this.worker.postMessage({ type, rpcId, ...payload });
      }
    });
  }

  async preload(precision: PrecisionBundle): Promise<{ keys: string[]; bytesTotal: number }> {
    await this.readyPromise;
    return this.callRpc<{ keys: string[]; bytesTotal: number }>('preload', { precision });
  }

  async clearCache(): Promise<void> {
    await this.readyPromise;
    this.worker.postMessage({ type: 'clear-cache' });
  }

  cancel(): void {
    this.worker.postMessage({ type: 'cancel' });
  }

  async generate(
    request: Omit<GenerateRequest, 'requestId'>,
    onStream: (update: { piano?: PianoPiece; drums?: DrumPiece; telemetry: GenerationTelemetry }) => void,
  ): Promise<{ piano?: PianoPiece; drums?: DrumPiece; telemetry: GenerationTelemetry; aborted: boolean }> {
    await this.readyPromise;
    if (this.activeGen) {
      this.cancel();
    }
    const requestId = `gen-${Date.now()}-${++this.rpcCounter}`;
    const fullReq: GenerateRequest = { ...request, requestId };
    return new Promise((resolve, reject) => {
      this.activeGen = { requestId, onStream, resolve, reject };
      this.worker.postMessage({ type: 'generate', request: fullReq });
    });
  }

  async detectBarChords(bars: Array<{ pitches: number[]; weights: number[] }>): Promise<string[]> {
    await this.readyPromise;
    return this.callRpc<string[]>('detect-chords', { bars });
  }

  async exportHumanizedMidi(piano: PianoPiece | null, drums: DrumPiece | null, seed = 42): Promise<Uint8Array> {
    await this.readyPromise;
    const buf = await this.callRpc<ArrayBuffer>('export-midi', { piano, drums, seed });
    return new Uint8Array(buf);
  }

  async importMidi(buffer: ArrayBuffer): Promise<PianoPiece> {
    await this.readyPromise;
    const copy = buffer.slice(0);
    return this.callRpc<PianoPiece>('import-midi', { buffer: copy }, [copy]);
  }
}
