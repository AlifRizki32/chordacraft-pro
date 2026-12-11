use crate::chord::detect_chord_token;
use crate::codec::{
    decode_groove, decode_harmonia, encode_groove, encode_harmonia, transpose_harmonia_tokens,
    DrumPiece, OutOfRangePolicy, PianoPiece,
};
use crate::grammar::{DecodePhase, GrammarConfig, GrammarEngine};
use crate::groove_grammar::{GrooveGrammarConfig, GrooveGrammarEngine, GroovePhase};
use crate::midi::{
    midi_bytes_to_piano_piece, piano_piece_to_humanized_midi_bytes, piano_piece_to_midi_bytes,
    project_to_humanized_multitrack_midi, project_to_multitrack_midi,
};
use crate::ngram::extract_4bar_ngram_hashes;
use crate::sampler::{Sampler, SamplerConfig};
use crate::vocab::{vocab, GrooveToken, HarmoniaToken, TimeSig};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn harmonia_vocab_size() -> usize {
    vocab().harmonia.len()
}

#[wasm_bindgen]
pub fn groove_vocab_size() -> usize {
    vocab().groove.len()
}

#[wasm_bindgen]
pub fn harmonia_token_to_id(token: &str) -> Option<u16> {
    vocab().harmonia.token_id(token)
}

#[wasm_bindgen]
pub fn harmonia_id_to_token(id: u16) -> Option<String> {
    vocab().harmonia.token_str(id).map(|s| s.to_string())
}

#[wasm_bindgen]
pub fn groove_token_to_id(token: &str) -> Option<u16> {
    vocab().groove.token_id(token)
}

#[wasm_bindgen]
pub fn groove_id_to_token(id: u16) -> Option<String> {
    vocab().groove.token_str(id).map(|s| s.to_string())
}

#[wasm_bindgen]
pub fn encode_harmonia_json(piece_json: &str) -> Result<Vec<u16>, JsValue> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(encode_harmonia(&piece))
}

#[wasm_bindgen]
pub fn decode_harmonia_json(tokens: &[u16]) -> Result<String, JsValue> {
    let piece = decode_harmonia(tokens).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn encode_groove_json(piece_json: &str) -> Result<Vec<u16>, JsValue> {
    let piece: DrumPiece =
        serde_json::from_str(piece_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(encode_groove(&piece))
}

#[wasm_bindgen]
pub fn decode_groove_json(tokens: &[u16]) -> Result<String, JsValue> {
    let piece = decode_groove(tokens).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn transpose_tokens(tokens: &[u16], semitones: i8, octave_fold: bool) -> Result<Vec<u16>, JsValue> {
    let policy = if octave_fold {
        OutOfRangePolicy::OctaveFold
    } else {
        OutOfRangePolicy::Reject
    };
    transpose_harmonia_tokens(tokens, semitones, policy)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn detect_chord_from_pitches(pitches: &[u8], weights: &[f32]) -> Option<String> {
    detect_chord_token(pitches, weights)
}

#[wasm_bindgen]
pub fn export_piano_midi_bytes(piece_json: &str) -> Result<Vec<u8>, JsValue> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(piano_piece_to_midi_bytes(&piece))
}

#[wasm_bindgen]
pub fn export_humanized_piano_midi_bytes(
    piece_json: &str,
    seed: u64,
    max_jitter_ms: f32,
) -> Result<Vec<u8>, JsValue> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(piano_piece_to_humanized_midi_bytes(&piece, seed, max_jitter_ms))
}

#[wasm_bindgen]
pub fn harmonia_tokens_to_humanized_midi_bytes(
    tokens: &[u16],
    seed: u64,
    max_jitter_ms: f32,
) -> Result<Vec<u8>, JsValue> {
    let piece = decode_harmonia(tokens).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(piano_piece_to_humanized_midi_bytes(&piece, seed, max_jitter_ms))
}

#[wasm_bindgen]
pub fn export_multitrack_midi_bytes(
    piano_json: Option<String>,
    drums_json: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    let piano = piano_json
        .map(|s| serde_json::from_str::<PianoPiece>(&s))
        .transpose()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let drums = drums_json
        .map(|s| serde_json::from_str::<DrumPiece>(&s))
        .transpose()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(project_to_multitrack_midi(piano.as_ref(), drums.as_ref()))
}

#[wasm_bindgen]
pub fn export_humanized_multitrack_midi_bytes(
    piano_json: Option<String>,
    drums_json: Option<String>,
    seed: u64,
    max_jitter_ms: f32,
) -> Result<Vec<u8>, JsValue> {
    let piano = piano_json
        .map(|s| serde_json::from_str::<PianoPiece>(&s))
        .transpose()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let drums = drums_json
        .map(|s| serde_json::from_str::<DrumPiece>(&s))
        .transpose()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(project_to_humanized_multitrack_midi(
        piano.as_ref(),
        drums.as_ref(),
        seed,
        max_jitter_ms,
    ))
}

#[wasm_bindgen]
pub fn import_piano_midi_json(midi_bytes: &[u8]) -> Result<String, JsValue> {
    let piece =
        midi_bytes_to_piano_piece(midi_bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn compute_4bar_ngram_hashes(tokens: &[u16]) -> Vec<u64> {
    extract_4bar_ngram_hashes(tokens)
}

#[wasm_bindgen]
pub struct WasmGrammarSampler {
    engine: GrammarEngine,
    sampler: Sampler,
    recent: Vec<u16>,
}

#[wasm_bindgen]
impl WasmGrammarSampler {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target_bars: usize,
        is_fim: bool,
        time_sig_str: &str,
        max_polyphony: u8,
        chord_guidance_lambda: f32,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
    ) -> Self {
        let cfg = GrammarConfig {
            target_bars,
            is_fim,
            time_sig: TimeSig::from_str(time_sig_str).unwrap_or(TimeSig::FourFour),
            chord_plan: HashMap::new(),
            max_polyphony,
            hand_range: None,
            scale_lock: None,
            chord_guidance_lambda,
        };
        let scfg = SamplerConfig {
            temperature,
            top_p,
            repetition_penalty,
            seed,
        };
        Self {
            engine: GrammarEngine::new(cfg),
            sampler: Sampler::new(scfg),
            recent: Vec::new(),
        }
    }

    pub fn add_forced_chord(&mut self, bar_idx: usize, pos: u8, chord_token_id: u16) {
        self.engine.config.chord_plan.insert((bar_idx, pos), chord_token_id);
    }

    pub fn feed_prefix(&mut self, tokens: &[u16]) -> usize {
        let bars = self.engine.sync_from_prefix(tokens);
        let hv = &vocab().harmonia;
        for &tok in tokens {
            if matches!(hv.parse(tok), Some(HarmoniaToken::Pitch(_))) {
                self.recent.push(tok);
                if self.recent.len() > 24 {
                    self.recent.remove(0);
                }
            }
        }
        bars
    }

    pub fn step(&mut self, logits: &mut [f32]) -> Result<u16, JsValue> {
        self.engine.apply_mask(logits);
        let tok = self
            .sampler
            .sample(logits, &self.recent)
            .ok_or_else(|| JsValue::from_str("no legal token left to sample"))?;
        self.engine
            .advance(tok)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        if matches!(vocab().harmonia.parse(tok), Some(HarmoniaToken::Pitch(_))) {
            self.recent.push(tok);
            if self.recent.len() > 24 {
                self.recent.remove(0);
            }
        }
        Ok(tok)
    }

    pub fn is_finished(&self) -> bool {
        self.engine.phase == DecodePhase::Finished
    }

    pub fn bars_started(&self) -> usize {
        self.engine.bars_started
    }
}

#[wasm_bindgen]
pub struct WasmGrooveSampler {
    engine: GrooveGrammarEngine,
    sampler: Sampler,
    recent: Vec<u16>,
}

#[wasm_bindgen]
impl WasmGrooveSampler {
    #[wasm_bindgen(constructor)]
    pub fn new(
        target_bars: usize,
        fill_bar: i32,
        time_sig_str: &str,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Self {
        let cfg = GrooveGrammarConfig {
            target_bars,
            fill_bar: if fill_bar >= 0 { Some(fill_bar as usize) } else { None },
            time_sig: TimeSig::from_str(time_sig_str).unwrap_or(TimeSig::FourFour),
            max_hits_per_pos: 5,
        };
        let scfg = SamplerConfig {
            temperature,
            top_p,
            repetition_penalty: 1.0,
            seed,
        };
        Self {
            engine: GrooveGrammarEngine::new(cfg),
            sampler: Sampler::new(scfg),
            recent: Vec::new(),
        }
    }

    pub fn feed_prefix(&mut self, tokens: &[u16]) -> usize {
        let bars = self.engine.sync_from_prefix(tokens);
        let gv = &vocab().groove;
        for &tok in tokens {
            if matches!(gv.parse(tok), Some(GrooveToken::Drum(_))) {
                self.recent.push(tok);
                if self.recent.len() > 16 {
                    self.recent.remove(0);
                }
            }
        }
        bars
    }

    pub fn step(&mut self, logits: &mut [f32]) -> Result<u16, JsValue> {
        self.engine.apply_mask(logits);
        let tok = self
            .sampler
            .sample(logits, &self.recent)
            .ok_or_else(|| JsValue::from_str("no legal groove token left to sample"))?;
        self.engine
            .advance(tok)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        if matches!(vocab().groove.parse(tok), Some(GrooveToken::Drum(_))) {
            self.recent.push(tok);
            if self.recent.len() > 16 {
                self.recent.remove(0);
            }
        }
        Ok(tok)
    }

    pub fn is_finished(&self) -> bool {
        self.engine.phase == GroovePhase::Finished
    }

    pub fn bars_started(&self) -> usize {
        self.engine.bars_started
    }
}
