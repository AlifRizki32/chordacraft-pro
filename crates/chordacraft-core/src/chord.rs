//! Lightweight template-matching chord detector (12 roots × 7 locked qualities).
//!
//! Used by the Web Studio to auto-label bars on the Chord Track and to derive a
//! chord plan from user-drawn notes. Scores weighted pitch-class histograms against
//! chord templates with a bass-root bonus and an out-of-chord penalty.

use crate::vocab::{vocab, ChordQuality};

const QUALITIES: [ChordQuality; 7] = [
    ChordQuality::Maj,
    ChordQuality::Min,
    ChordQuality::Dom7,
    ChordQuality::Maj7,
    ChordQuality::Min7,
    ChordQuality::Dim,
    ChordQuality::Sus4,
];

fn template(q: ChordQuality) -> &'static [u8] {
    match q {
        ChordQuality::Maj => &[0, 4, 7],
        ChordQuality::Min => &[0, 3, 7],
        ChordQuality::Dom7 => &[0, 4, 7, 10],
        ChordQuality::Maj7 => &[0, 4, 7, 11],
        ChordQuality::Min7 => &[0, 3, 7, 10],
        ChordQuality::Dim => &[0, 3, 6],
        ChordQuality::Sus4 => &[0, 5, 7],
    }
}

/// Slight prior favouring simple triads so sparse inputs don't over-fit 7th chords.
fn quality_prior(q: ChordQuality) -> f32 {
    match q {
        ChordQuality::Maj | ChordQuality::Min => 0.06,
        ChordQuality::Dom7 | ChordQuality::Min7 | ChordQuality::Maj7 => 0.0,
        ChordQuality::Dim | ChordQuality::Sus4 => -0.04,
    }
}

/// Returns `(root_pc, quality)` for weighted MIDI pitches, or `None` if empty.
/// `weights` may be shorter than `pitches` (missing weights default to 1.0).
pub fn detect_chord(pitches: &[u8], weights: &[f32]) -> Option<(u8, ChordQuality)> {
    if pitches.is_empty() {
        return None;
    }
    let mut hist = [0.0f32; 12];
    let mut lowest = u8::MAX;
    for (i, &p) in pitches.iter().enumerate() {
        let w = weights.get(i).copied().unwrap_or(1.0).max(0.0);
        hist[(p % 12) as usize] += w;
        lowest = lowest.min(p);
    }
    let total: f32 = hist.iter().sum();
    if total <= 0.0 {
        return None;
    }
    for h in &mut hist {
        *h /= total;
    }
    let bass_pc = lowest % 12;

    let mut best: Option<(f32, u8, ChordQuality)> = None;
    for root in 0u8..12 {
        for &q in &QUALITIES {
            let tones = template(q);
            let mut inside = 0.0f32;
            let mut covered = 0usize;
            for &iv in tones {
                let v = hist[((root + iv) % 12) as usize];
                inside += v;
                if v > 0.0 {
                    covered += 1;
                }
            }
            let outside = 1.0 - inside;
            let coverage = covered as f32 / tones.len() as f32;
            let mut score = inside - 0.6 * outside + 0.25 * coverage + quality_prior(q);
            if bass_pc == root {
                score += 0.12;
            }
            if best.map_or(true, |(s, _, _)| score > s) {
                best = Some((score, root, q));
            }
        }
    }
    best.map(|(_, r, q)| (r, q))
}

/// Same as [`detect_chord`] but returns the locked Harmonia token string (e.g. `Chord_A:min`).
pub fn detect_chord_token(pitches: &[u8], weights: &[f32]) -> Option<String> {
    let (root, q) = detect_chord(pitches, weights)?;
    let hv = &vocab().harmonia;
    hv.token_str(hv.chord_id(root, q)).map(|s| s.to_string())
}
