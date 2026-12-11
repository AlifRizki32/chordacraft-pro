/* tslint:disable */
/* eslint-disable */

export class WasmGrammarSampler {
    free(): void;
    [Symbol.dispose](): void;
    add_forced_chord(bar_idx: number, pos: number, chord_token_id: number): void;
    bars_started(): number;
    feed_prefix(tokens: Uint16Array | number[]): number;
    is_finished(): boolean;
    constructor(target_bars: number, is_fim: boolean, time_sig_str: string, max_polyphony: number, chord_guidance_lambda: number, temperature: number, top_p: number, repetition_penalty: number, seed: bigint);
    step(logits: Float32Array): number;
}

export class WasmGrooveSampler {
    free(): void;
    [Symbol.dispose](): void;
    bars_started(): number;
    feed_prefix(tokens: Uint16Array | number[]): number;
    is_finished(): boolean;
    constructor(target_bars: number, fill_bar: number, time_sig_str: string, temperature: number, top_p: number, seed: bigint);
    step(logits: Float32Array): number;
}

export function compute_4bar_ngram_hashes(tokens: Uint16Array | number[]): BigUint64Array;

export function decode_groove_json(tokens: Uint16Array | number[]): string;

export function decode_harmonia_json(tokens: Uint16Array | number[]): string;

export function detect_chord_from_pitches(pitches: Uint8Array | number[], weights: Float32Array | number[]): string | undefined;

export function encode_groove_json(piece_json: string): Uint16Array;

export function encode_harmonia_json(piece_json: string): Uint16Array;

export function export_humanized_multitrack_midi_bytes(piano_json: string | null | undefined, drums_json: string | null | undefined, seed: bigint, max_jitter_ms: number): Uint8Array;

export function export_humanized_piano_midi_bytes(piece_json: string, seed: bigint, max_jitter_ms: number): Uint8Array;

export function export_multitrack_midi_bytes(piano_json?: string | null, drums_json?: string | null): Uint8Array;

export function export_piano_midi_bytes(piece_json: string): Uint8Array;

export function groove_id_to_token(id: number): string | undefined;

export function groove_token_to_id(token: string): number | undefined;

export function groove_vocab_size(): number;

export function harmonia_id_to_token(id: number): string | undefined;

export function harmonia_token_to_id(token: string): number | undefined;

export function harmonia_tokens_to_humanized_midi_bytes(tokens: Uint16Array | number[], seed: bigint, max_jitter_ms: number): Uint8Array;

export function harmonia_vocab_size(): number;

export function import_piano_midi_json(midi_bytes: Uint8Array | number[]): string;

export function transpose_tokens(tokens: Uint16Array | number[], semitones: number, octave_fold: boolean): Uint16Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmgrammarsampler_free: (a: number, b: number) => void;
    readonly __wbg_wasmgroovesampler_free: (a: number, b: number) => void;
    readonly compute_4bar_ngram_hashes: (a: number, b: number) => [number, number];
    readonly decode_groove_json: (a: number, b: number) => [number, number, number, number];
    readonly decode_harmonia_json: (a: number, b: number) => [number, number, number, number];
    readonly detect_chord_from_pitches: (a: number, b: number, c: number, d: number) => [number, number];
    readonly encode_groove_json: (a: number, b: number) => [number, number, number, number];
    readonly encode_harmonia_json: (a: number, b: number) => [number, number, number, number];
    readonly export_humanized_multitrack_midi_bytes: (a: number, b: number, c: number, d: number, e: bigint, f: number) => [number, number, number, number];
    readonly export_humanized_piano_midi_bytes: (a: number, b: number, c: bigint, d: number) => [number, number, number, number];
    readonly export_multitrack_midi_bytes: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly export_piano_midi_bytes: (a: number, b: number) => [number, number, number, number];
    readonly groove_id_to_token: (a: number) => [number, number];
    readonly groove_token_to_id: (a: number, b: number) => number;
    readonly groove_vocab_size: () => number;
    readonly harmonia_id_to_token: (a: number) => [number, number];
    readonly harmonia_token_to_id: (a: number, b: number) => number;
    readonly harmonia_tokens_to_humanized_midi_bytes: (a: number, b: number, c: bigint, d: number) => [number, number, number, number];
    readonly harmonia_vocab_size: () => number;
    readonly import_piano_midi_json: (a: number, b: number) => [number, number, number, number];
    readonly transpose_tokens: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly wasmgrammarsampler_add_forced_chord: (a: number, b: number, c: number, d: number) => void;
    readonly wasmgrammarsampler_bars_started: (a: number) => number;
    readonly wasmgrammarsampler_feed_prefix: (a: number, b: number, c: number) => number;
    readonly wasmgrammarsampler_is_finished: (a: number) => number;
    readonly wasmgrammarsampler_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: bigint) => number;
    readonly wasmgrammarsampler_step: (a: number, b: number, c: number, d: any) => [number, number, number];
    readonly wasmgroovesampler_bars_started: (a: number) => number;
    readonly wasmgroovesampler_feed_prefix: (a: number, b: number, c: number) => number;
    readonly wasmgroovesampler_is_finished: (a: number) => number;
    readonly wasmgroovesampler_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: bigint) => number;
    readonly wasmgroovesampler_step: (a: number, b: number, c: number, d: any) => [number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
