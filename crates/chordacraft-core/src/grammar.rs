use crate::vocab::{vocab, ChordQuality, HarmoniaToken, TimeSig};
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarError(pub String);

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "grammar error: {}", self.0)
    }
}

impl std::error::Error for GrammarError {}

/// Scale intervals (semitones from root) for major and natural minor.
const MAJOR_SCALE: [bool; 12] = [true, false, true, false, true, true, false, true, false, true, false, true];
const MINOR_SCALE: [bool; 12] = [true, false, true, true, false, true, false, true, true, false, true, false];

#[derive(Debug, Clone)]
pub struct GrammarConfig {
    pub target_bars: usize,
    pub is_fim: bool,
    pub time_sig: TimeSig,
    /// Map from `(bar_idx_0based, pos)` to forced `Chord_*` token ID.
    pub chord_plan: HashMap<(usize, u8), u16>,
    pub max_polyphony: u8,
    pub hand_range: Option<(u8, u8)>,
    /// `(key_root, is_minor, penalty_lambda)` subtracted from out-of-scale pitches.
    pub scale_lock: Option<(u8, bool, f32)>,
    /// Soft penalty subtracted from non-chord-tone pitches while `active_chord` is set.
    pub chord_guidance_lambda: f32,
}

impl Default for GrammarConfig {
    fn default() -> Self {
        Self {
            target_bars: 4,
            is_fim: false,
            time_sig: TimeSig::FourFour,
            chord_plan: HashMap::new(),
            max_polyphony: 8,
            hand_range: None,
            scale_lock: None,
            chord_guidance_lambda: 0.0,
        }
    }
}

fn log_add_exp(a: f32, b: f32) -> f32 {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => {
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
        (true, false) => a,
        (false, true) => b,
        (false, false) => f32::NEG_INFINITY,
    }
}

fn chord_tone_intervals(q: ChordQuality) -> &'static [u8] {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodePhase {
    ExpectBarOrStop,
    AfterBar,
    AfterPos(u8),
    AfterHalfChord(u8),
    AfterPitch { pos: u8, onset_polyphony: u8 },
    AfterVel { pos: u8, onset_polyphony: u8 },
    AfterDur { pos: u8, onset_polyphony: u8 },
    Finished,
}

#[derive(Debug, Clone)]
pub struct GrammarEngine {
    pub config: GrammarConfig,
    pub phase: DecodePhase,
    pub bars_started: usize,
    pub chord_at_bar_start_emitted: bool,
    pub half_chord_emitted: bool,
    pub active_chord: Option<(u8, ChordQuality)>,
}

impl GrammarEngine {
    pub fn new(config: GrammarConfig) -> Self {
        Self {
            config,
            phase: DecodePhase::ExpectBarOrStop,
            bars_started: 0,
            chord_at_bar_start_emitted: false,
            half_chord_emitted: false,
            active_chord: None,
        }
    }

    fn stop_token_id(&self) -> u16 {
        let hv = &vocab().harmonia;
        if self.config.is_fim {
            hv.eom_id
        } else {
            hv.eos_id
        }
    }

    fn current_bar_idx(&self) -> usize {
        self.bars_started.saturating_sub(1)
    }

    fn half_bar_pos(&self) -> Option<u8> {
        match self.config.time_sig {
            TimeSig::FourFour => Some(24),
            TimeSig::ThreeFour | TimeSig::SixEight => None,
        }
    }

    fn allow_pitch_tokens(&self, logits: &mut [f32], original: &[f32]) {
        let hv = &vocab().harmonia;
        let (min_p, max_p) = self
            .config
            .hand_range
            .map(|(lo, hi)| (lo.max(hv.pitch_min), hi.min(hv.pitch_max)))
            .unwrap_or((hv.pitch_min, hv.pitch_max));

        for p in min_p..=max_p {
            if let Some(pid) = hv.pitch_id(p) {
                let mut val = original[pid as usize];
                if let Some((key_root, is_minor, lambda)) = self.config.scale_lock {
                    let rel = ((p as i16 - key_root as i16).rem_euclid(12)) as usize;
                    let in_scale = if is_minor {
                        MINOR_SCALE[rel]
                    } else {
                        MAJOR_SCALE[rel]
                    };
                    if !in_scale {
                        val -= lambda.abs();
                    }
                }
                if self.config.chord_guidance_lambda > 0.0 {
                    if let Some((c_root, c_qual)) = self.active_chord {
                        let c_rel = ((p as i16 - c_root as i16).rem_euclid(12)) as u8;
                        if !chord_tone_intervals(c_qual).contains(&c_rel) {
                            val -= self.config.chord_guidance_lambda.abs();
                        }
                    }
                }
                logits[pid as usize] = val;
            }
        }
    }

    /// Masks `logits` in-place to `-inf` for all illegal next tokens according to Bab 8.2.
    pub fn apply_mask(&self, logits: &mut [f32]) {
        let hv = &vocab().harmonia;
        assert_eq!(logits.len(), hv.len(), "logits length must match Harmonia vocab");

        if self.phase == DecodePhase::Finished {
            logits.fill(f32::NEG_INFINITY);
            logits[self.stop_token_id() as usize] = 0.0;
            return;
        }

        let original = logits.to_vec();
        logits.fill(f32::NEG_INFINITY);
        let max_pos = self.config.time_sig.harmonia_positions_per_bar();
        let stop_id = self.stop_token_id();

        match self.phase {
            DecodePhase::ExpectBarOrStop => {
                if self.bars_started < self.config.target_bars {
                    logits[hv.bar_id as usize] = original[hv.bar_id as usize];
                } else {
                    let s = log_add_exp(original[hv.bar_id as usize], original[stop_id as usize]);
                    logits[stop_id as usize] = if s.is_finite() { s } else { 0.0 };
                }
            }
            DecodePhase::AfterBar => {
                let bar_idx = self.current_bar_idx();
                if !self.chord_at_bar_start_emitted {
                    if let Some(&forced_chord_id) = self.config.chord_plan.get(&(bar_idx, 0)) {
                        logits[forced_chord_id as usize] = original[forced_chord_id as usize];
                        return;
                    }
                    // Free chord choice when no plan constrains bar start.
                    for &id in hv.chord_ids.iter().flatten() {
                        logits[id as usize] = original[id as usize];
                    }
                    logits[hv.chord_n_id as usize] = original[hv.chord_n_id as usize];
                }
                for p in 0..max_pos {
                    if let Some(pid) = hv.pos_id(p) {
                        logits[pid as usize] = original[pid as usize];
                    }
                }
            }
            DecodePhase::AfterPos(pos) => {
                if !self.half_chord_emitted {
                    if let Some(half_p) = self.half_bar_pos() {
                        if pos >= half_p {
                            if let Some(&forced_chord_id) =
                                self.config.chord_plan.get(&(self.current_bar_idx(), half_p))
                            {
                                logits[forced_chord_id as usize] = original[forced_chord_id as usize];
                                return;
                            }
                        }
                    }
                }
                self.allow_pitch_tokens(logits, &original);
            }
            DecodePhase::AfterHalfChord(_) => {
                self.allow_pitch_tokens(logits, &original);
            }
            DecodePhase::AfterPitch { .. } => {
                for &vid in &hv.vel_ids {
                    logits[vid as usize] = original[vid as usize];
                }
            }
            DecodePhase::AfterVel { .. } => {
                for &(_, did) in &hv.dur_ids {
                    logits[did as usize] = original[did as usize];
                }
            }
            DecodePhase::AfterDur {
                pos,
                onset_polyphony,
            } => {
                if onset_polyphony < self.config.max_polyphony.max(1) {
                    self.allow_pitch_tokens(logits, &original);
                }
                for q in (pos + 1)..max_pos {
                    if let Some(pid) = hv.pos_id(q) {
                        logits[pid as usize] = original[pid as usize];
                    }
                }
                if self.bars_started < self.config.target_bars {
                    logits[hv.bar_id as usize] = original[hv.bar_id as usize];
                } else {
                    logits[stop_id as usize] =
                        log_add_exp(original[hv.bar_id as usize], original[stop_id as usize]);
                }
            }
            DecodePhase::Finished => unreachable!(),
        }
    }

    /// Advances the state machine after sampling `token_id`.
    pub fn advance(&mut self, token_id: u16) -> Result<(), GrammarError> {
        let hv = &vocab().harmonia;
        let tok = hv
            .parse(token_id)
            .ok_or_else(|| GrammarError(format!("unknown token id {token_id}")))?;

        match (self.phase, tok) {
            (DecodePhase::ExpectBarOrStop, HarmoniaToken::Bar)
                if self.bars_started < self.config.target_bars =>
            {
                self.bars_started += 1;
                self.chord_at_bar_start_emitted = false;
                self.half_chord_emitted = false;
                self.active_chord = None;
                self.phase = DecodePhase::AfterBar;
                Ok(())
            }
            (DecodePhase::ExpectBarOrStop, HarmoniaToken::Eos)
                if !self.config.is_fim && self.bars_started >= self.config.target_bars =>
            {
                self.phase = DecodePhase::Finished;
                Ok(())
            }
            (DecodePhase::ExpectBarOrStop, HarmoniaToken::Eom)
                if self.config.is_fim && self.bars_started >= self.config.target_bars =>
            {
                self.phase = DecodePhase::Finished;
                Ok(())
            }
            (DecodePhase::AfterBar, HarmoniaToken::Chord { root, quality })
                if !self.chord_at_bar_start_emitted =>
            {
                self.chord_at_bar_start_emitted = true;
                self.active_chord = Some((root, quality));
                Ok(())
            }
            (DecodePhase::AfterBar, HarmoniaToken::ChordNone)
                if !self.chord_at_bar_start_emitted =>
            {
                self.chord_at_bar_start_emitted = true;
                self.active_chord = None;
                Ok(())
            }
            (DecodePhase::AfterBar, HarmoniaToken::Pos(p))
                if p < self.config.time_sig.harmonia_positions_per_bar() =>
            {
                self.phase = DecodePhase::AfterPos(p);
                Ok(())
            }
            (DecodePhase::AfterPos(pos), HarmoniaToken::Chord { root, quality })
                if !self.half_chord_emitted =>
            {
                self.half_chord_emitted = true;
                self.active_chord = Some((root, quality));
                self.phase = DecodePhase::AfterHalfChord(pos);
                Ok(())
            }
            (DecodePhase::AfterPos(pos), HarmoniaToken::ChordNone)
                if !self.half_chord_emitted =>
            {
                self.half_chord_emitted = true;
                self.active_chord = None;
                self.phase = DecodePhase::AfterHalfChord(pos);
                Ok(())
            }
            (DecodePhase::AfterPos(pos), HarmoniaToken::Pitch(_))
            | (DecodePhase::AfterHalfChord(pos), HarmoniaToken::Pitch(_)) => {
                self.phase = DecodePhase::AfterPitch {
                    pos,
                    onset_polyphony: 1,
                };
                Ok(())
            }
            (DecodePhase::AfterPitch { pos, onset_polyphony }, HarmoniaToken::Vel(_)) => {
                self.phase = DecodePhase::AfterVel {
                    pos,
                    onset_polyphony,
                };
                Ok(())
            }
            (DecodePhase::AfterVel { pos, onset_polyphony }, HarmoniaToken::Dur(_)) => {
                self.phase = DecodePhase::AfterDur {
                    pos,
                    onset_polyphony,
                };
                Ok(())
            }
            (
                DecodePhase::AfterDur {
                    pos,
                    onset_polyphony,
                },
                HarmoniaToken::Pitch(_),
            ) if onset_polyphony < self.config.max_polyphony.max(1) => {
                self.phase = DecodePhase::AfterPitch {
                    pos,
                    onset_polyphony: onset_polyphony + 1,
                };
                Ok(())
            }
            (DecodePhase::AfterDur { pos, .. }, HarmoniaToken::Pos(q))
                if q > pos && q < self.config.time_sig.harmonia_positions_per_bar() =>
            {
                self.phase = DecodePhase::AfterPos(q);
                Ok(())
            }
            (DecodePhase::AfterDur { .. }, HarmoniaToken::Bar)
                if self.bars_started < self.config.target_bars =>
            {
                self.bars_started += 1;
                self.chord_at_bar_start_emitted = false;
                self.half_chord_emitted = false;
                self.active_chord = None;
                self.phase = DecodePhase::AfterBar;
                Ok(())
            }
            (DecodePhase::AfterDur { .. }, HarmoniaToken::Eos)
                if !self.config.is_fim && self.bars_started >= self.config.target_bars =>
            {
                self.phase = DecodePhase::Finished;
                Ok(())
            }
            (DecodePhase::AfterDur { .. }, HarmoniaToken::Eom)
                if self.config.is_fim && self.bars_started >= self.config.target_bars =>
            {
                self.phase = DecodePhase::Finished;
                Ok(())
            }
            _ => Err(GrammarError(format!(
                "illegal transition from {:?} on {:?}",
                self.phase, tok
            ))),
        }
    }

    /// Synchronizes `GrammarEngine` state from a continuation or FIM prompt prefix.
    pub fn sync_from_prefix(&mut self, prefix: &[u16]) -> usize {
        let hv = &vocab().harmonia;
        let start_idx = if self.config.is_fim {
            prefix
                .iter()
                .position(|&t| t == hv.fim_mid_id)
                .map(|i| i + 1)
                .unwrap_or(prefix.len())
        } else {
            prefix
                .iter()
                .position(|&t| t == hv.bar_id)
                .unwrap_or(prefix.len())
        };
        for &tok in &prefix[..start_idx] {
            if let Some(HarmoniaToken::TimeSig(ts)) = hv.parse(tok) {
                self.config.time_sig = ts;
            }
        }
        if start_idx >= prefix.len() {
            return self.bars_started;
        }
        for &tok in &prefix[start_idx..] {
            let _ = self.advance(tok);
        }
        self.bars_started
    }
}
