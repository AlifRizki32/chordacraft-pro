use crate::codec::{
    decode_groove, decode_harmonia, encode_groove, encode_harmonia, transpose_harmonia_tokens,
    DrumPiece, OutOfRangePolicy, PianoPiece,
};
use crate::grammar::{GrammarConfig, GrammarEngine};
use crate::midi::{
    midi_bytes_to_piano_piece, piano_piece_to_humanized_midi_bytes, piano_piece_to_midi_bytes,
    project_to_multitrack_midi,
};
use crate::sampler::{Sampler, SamplerConfig};
use crate::vocab::{vocab, HarmoniaToken, TimeSig};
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
pub fn export_piano_midi_bytes(piece_json: &str) -> Result<Vec<u8>, JsValue> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(piano_piece_to_midi_bytes(&piece))
}

#[wasm_bindgen]
pub fn export_multitrack_midi_bytes(
    piano_json: Option<String>,
    drums_json: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    let piano = match piano_json {
        Some(s) => Some(
            serde_json::from_str::<PianoPiece>(&s)
                .map_err(|e| JsValue::from_str(&e.to_string()))?,
        ),
        None => None,
    };
    let drums = match drums_json {
        Some(s) => Some(
            serde_json::from_str::<DrumPiece>(&s)
                .map_err(|e| JsValue::from_str(&e.to_string()))?,
        ),
        None => None,
    };
    Ok(project_to_multitrack_midi(piano.as_ref(), drums.as_ref()))
}

#[wasm_bindgen]
pub fn import_piano_midi_json(midi_bytes: &[u8]) -> Result<String, JsValue> {
    let piece =
        midi_bytes_to_piano_piece(midi_bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| JsValue::from_str(&e.to_string()))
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
pub struct WasmGrammarSampler {
    engine: GrammarEngine,
    sampler: Sampler,
    recent: Vec<u16>,
}

#[wasm_bindgen]
impl WasmGrammarSampler {
    #[wasm_bindgen(constructor)]
    pub fn new(
        target_bars: usize,
        is_fim: bool,
        time_sig_str: &str,
        max_polyphony: u8,
        temperature: f32,
        top_p: f32,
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
            chord_guidance_lambda: 0.0,
        };
        let scfg = SamplerConfig {
            temperature,
            top_p,
            repetition_penalty: 1.12,
            seed,
        };
        Self {
            engine: GrammarEngine::new(cfg),
            sampler: Sampler::new(scfg),
            recent: Vec::new(),
        }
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
}
