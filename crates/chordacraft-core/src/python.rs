use crate::codec::{
    decode_groove, decode_harmonia, encode_groove, encode_harmonia, max_safe_transposition_range,
    transpose_harmonia_tokens, DrumPiece, OutOfRangePolicy, PianoPiece,
};
use crate::grammar::{DecodePhase, GrammarConfig, GrammarEngine};
use crate::groove_grammar::{GrooveGrammarConfig, GrooveGrammarEngine, GroovePhase};
use crate::midi::{
    midi_bytes_to_piano_piece, piano_piece_to_humanized_midi_bytes, piano_piece_to_midi_bytes,
    project_to_multitrack_midi,
};
use crate::ngram::extract_4bar_ngram_hashes;
use crate::sampler::{Sampler, SamplerConfig};
use crate::vocab::{vocab, GrooveToken, HarmoniaToken, TimeSig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

#[pyfunction]
fn harmonia_vocab_size() -> usize {
    vocab().harmonia.len()
}

#[pyfunction]
fn groove_vocab_size() -> usize {
    vocab().groove.len()
}

#[pyfunction]
fn harmonia_vocab_tokens() -> Vec<String> {
    vocab().harmonia.id_to_str.clone()
}

#[pyfunction]
fn groove_vocab_tokens() -> Vec<String> {
    vocab().groove.id_to_str.clone()
}

#[pyfunction]
fn harmonia_token_to_id(token: &str) -> Option<u16> {
    vocab().harmonia.token_id(token)
}

#[pyfunction]
fn harmonia_id_to_token(id: u16) -> Option<String> {
    vocab().harmonia.token_str(id).map(|s| s.to_string())
}

#[pyfunction]
fn map_roland_drum_pitch(pitch: u8) -> Option<u8> {
    vocab().groove.map_roland_pitch(pitch)
}

#[pyfunction]
fn quantize_tempo(bpm: f32) -> u16 {
    vocab().harmonia.quantize_tempo(bpm)
}

#[pyfunction]
fn transpose_harmonia(
    tokens: Vec<u16>,
    semitones: i8,
    octave_fold: bool,
) -> PyResult<Vec<u16>> {
    let policy = if octave_fold {
        OutOfRangePolicy::OctaveFold
    } else {
        OutOfRangePolicy::Reject
    };
    transpose_harmonia_tokens(&tokens, semitones, policy)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn safe_transposition_bounds(tokens: Vec<u16>) -> (i8, i8) {
    max_safe_transposition_range(&tokens)
}

#[pyfunction]
fn encode_harmonia_json(piece_json: &str) -> PyResult<Vec<u16>> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(encode_harmonia(&piece))
}

#[pyfunction]
fn decode_harmonia_json(tokens: Vec<u16>) -> PyResult<String> {
    let piece = decode_harmonia(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn encode_groove_json(piece_json: &str) -> PyResult<Vec<u16>> {
    let piece: DrumPiece =
        serde_json::from_str(piece_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(encode_groove(&piece))
}

#[pyfunction]
fn decode_groove_json(tokens: Vec<u16>) -> PyResult<String> {
    let piece = decode_groove(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn midi_bytes_to_harmonia_json(midi_bytes: &[u8]) -> PyResult<String> {
    let piece =
        midi_bytes_to_piano_piece(midi_bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&piece).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn harmonia_json_to_midi_bytes(piece_json: &str) -> PyResult<Vec<u8>> {
    let piece: PianoPiece =
        serde_json::from_str(piece_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(piano_piece_to_midi_bytes(&piece))
}

#[pyfunction]
fn harmonia_tokens_to_midi_bytes(tokens: Vec<u16>) -> PyResult<Vec<u8>> {
    let piece = decode_harmonia(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(piano_piece_to_midi_bytes(&piece))
}

#[pyfunction]
#[pyo3(signature = (tokens, seed=42, max_jitter_ms=8.0))]
fn harmonia_tokens_to_humanized_midi_bytes(
    tokens: Vec<u16>,
    seed: u64,
    max_jitter_ms: f32,
) -> PyResult<Vec<u8>> {
    let piece = decode_harmonia(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(piano_piece_to_humanized_midi_bytes(&piece, seed, max_jitter_ms))
}

#[pyfunction]
fn groove_tokens_to_midi_bytes(tokens: Vec<u16>) -> PyResult<Vec<u8>> {
    let piece = decode_groove(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(project_to_multitrack_midi(None, Some(&piece)))
}

#[pyfunction]
fn compute_4bar_ngram_hashes(tokens: Vec<u16>) -> Vec<u64> {
    extract_4bar_ngram_hashes(&tokens)
}

#[pyclass]
pub struct PyGrammarSampler {
    engine: GrammarEngine,
    sampler: Sampler,
    recent_pitches: Vec<u16>,
}

#[pymethods]
impl PyGrammarSampler {
    #[new]
    #[pyo3(signature = (
        target_bars=8,
        is_fim=false,
        time_sig_str="4/4",
        chord_plan=None,
        max_polyphony=8,
        hand_range=None,
        scale_lock=None,
        chord_guidance_lambda=0.0,
        temperature=0.75,
        top_p=0.90,
        repetition_penalty=1.12,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        target_bars: usize,
        is_fim: bool,
        time_sig_str: &str,
        chord_plan: Option<Vec<(usize, u8, u16)>>,
        max_polyphony: u8,
        hand_range: Option<(u8, u8)>,
        scale_lock: Option<(u8, bool, f32)>,
        chord_guidance_lambda: f32,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
    ) -> Self {
        let mut plan_map = HashMap::new();
        if let Some(entries) = chord_plan {
            for (b, pos, cid) in entries {
                plan_map.insert((b, pos), cid);
            }
        }
        let cfg = GrammarConfig {
            target_bars,
            is_fim,
            time_sig: TimeSig::from_str(time_sig_str).unwrap_or(TimeSig::FourFour),
            chord_plan: plan_map,
            max_polyphony,
            hand_range,
            scale_lock,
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
            recent_pitches: Vec::new(),
        }
    }

    fn feed_prefix(&mut self, tokens: Vec<u16>) -> usize {
        let bars = self.engine.sync_from_prefix(&tokens);
        let hv = &vocab().harmonia;
        for &tok in &tokens {
            if matches!(hv.parse(tok), Some(HarmoniaToken::Pitch(_))) {
                self.recent_pitches.push(tok);
                if self.recent_pitches.len() > 24 {
                    self.recent_pitches.remove(0);
                }
            }
        }
        bars
    }

    fn step(&mut self, mut logits: Vec<f32>) -> PyResult<u16> {
        self.engine.apply_mask(&mut logits);
        let tok = self
            .sampler
            .sample(&mut logits, &self.recent_pitches)
            .ok_or_else(|| PyValueError::new_err("no legal token left to sample"))?;
        self.engine
            .advance(tok)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let hv = &vocab().harmonia;
        if matches!(hv.parse(tok), Some(HarmoniaToken::Pitch(_))) {
            self.recent_pitches.push(tok);
            if self.recent_pitches.len() > 24 {
                self.recent_pitches.remove(0);
            }
        }
        Ok(tok)
    }

    fn is_finished(&self) -> bool {
        self.engine.phase == DecodePhase::Finished
    }

    fn bars_started(&self) -> usize {
        self.engine.bars_started
    }
}

#[pyclass]
pub struct PyGrooveSampler {
    engine: GrooveGrammarEngine,
    sampler: Sampler,
    recent_drums: Vec<u16>,
}

#[pymethods]
impl PyGrooveSampler {
    #[new]
    #[pyo3(signature = (
        target_bars=8,
        fill_bar=7,
        time_sig_str="4/4",
        max_hits_per_pos=5,
        temperature=0.80,
        top_p=0.92,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        target_bars: usize,
        fill_bar: i32,
        time_sig_str: &str,
        max_hits_per_pos: u8,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Self {
        let cfg = GrooveGrammarConfig {
            target_bars,
            fill_bar: if fill_bar >= 0 { Some(fill_bar as usize) } else { None },
            time_sig: TimeSig::from_str(time_sig_str).unwrap_or(TimeSig::FourFour),
            max_hits_per_pos,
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
            recent_drums: Vec::new(),
        }
    }

    fn feed_prefix(&mut self, tokens: Vec<u16>) -> usize {
        let bars = self.engine.sync_from_prefix(&tokens);
        let gv = &vocab().groove;
        for &tok in &tokens {
            if matches!(gv.parse(tok), Some(GrooveToken::Drum(_))) {
                self.recent_drums.push(tok);
                if self.recent_drums.len() > 16 {
                    self.recent_drums.remove(0);
                }
            }
        }
        bars
    }

    fn step(&mut self, mut logits: Vec<f32>) -> PyResult<u16> {
        self.engine.apply_mask(&mut logits);
        let tok = self
            .sampler
            .sample(&mut logits, &self.recent_drums)
            .ok_or_else(|| PyValueError::new_err("no legal groove token left to sample"))?;
        self.engine
            .advance(tok)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let gv = &vocab().groove;
        if matches!(gv.parse(tok), Some(GrooveToken::Drum(_))) {
            self.recent_drums.push(tok);
            if self.recent_drums.len() > 16 {
                self.recent_drums.remove(0);
            }
        }
        Ok(tok)
    }

    fn is_finished(&self) -> bool {
        self.engine.phase == GroovePhase::Finished
    }

    fn bars_started(&self) -> usize {
        self.engine.bars_started
    }
}

#[pymodule]
fn chordacraft_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(harmonia_vocab_size, m)?)?;
    m.add_function(wrap_pyfunction!(groove_vocab_size, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_vocab_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(groove_vocab_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_token_to_id, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_id_to_token, m)?)?;
    m.add_function(wrap_pyfunction!(map_roland_drum_pitch, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_tempo, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_harmonia, m)?)?;
    m.add_function(wrap_pyfunction!(safe_transposition_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(encode_harmonia_json, m)?)?;
    m.add_function(wrap_pyfunction!(decode_harmonia_json, m)?)?;
    m.add_function(wrap_pyfunction!(encode_groove_json, m)?)?;
    m.add_function(wrap_pyfunction!(decode_groove_json, m)?)?;
    m.add_function(wrap_pyfunction!(midi_bytes_to_harmonia_json, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_json_to_midi_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_tokens_to_midi_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(harmonia_tokens_to_humanized_midi_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(groove_tokens_to_midi_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(compute_4bar_ngram_hashes, m)?)?;
    m.add_class::<PyGrammarSampler>()?;
    m.add_class::<PyGrooveSampler>()?;
    Ok(())
}
