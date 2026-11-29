use crate::codec::{
    decode_groove, decode_harmonia, encode_groove, encode_harmonia, max_safe_transposition_range,
    transpose_harmonia_tokens, DrumPiece, OutOfRangePolicy, PianoPiece,
};
use crate::midi::{
    midi_bytes_to_piano_piece, piano_piece_to_midi_bytes, project_to_multitrack_midi,
};
use crate::ngram::extract_4bar_ngram_hashes;
use crate::vocab::vocab;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
fn groove_tokens_to_midi_bytes(tokens: Vec<u16>) -> PyResult<Vec<u8>> {
    let piece = decode_groove(&tokens).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(project_to_multitrack_midi(None, Some(&piece)))
}

#[pyfunction]
fn compute_4bar_ngram_hashes(tokens: Vec<u16>) -> Vec<u64> {
    extract_4bar_ngram_hashes(&tokens)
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
    m.add_function(wrap_pyfunction!(groove_tokens_to_midi_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(compute_4bar_ngram_hashes, m)?)?;
    Ok(())
}
