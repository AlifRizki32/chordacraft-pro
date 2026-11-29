//! Constrained decoding grammar for the Groove (drum) model.
//!
//! Guarantees that every sampled sequence decodes cleanly through `decode_groove`:
//! `Bar|Bar_FILL -> (Pos_p -> (Drum_* -> Vel_*)+)+ ... -> EOS`, with
//! strictly increasing positions inside a bar, no duplicated drum class per onset,
//! a user-selected `Bar_FILL` index, and final-bar `{Bar, Bar_FILL, EOS}` mass
//! marginalisation (same fix as Harmonia's `log_add_exp(Bar, stop_id)`).

use crate::grammar::GrammarError;
use crate::vocab::{vocab, GrooveToken, TimeSig};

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

#[derive(Debug, Clone)]
pub struct GrooveGrammarConfig {
    pub target_bars: usize,
    /// 0-based bar index that must open with `Bar_FILL` (None = no fill bar).
    pub fill_bar: Option<usize>,
    pub time_sig: TimeSig,
    /// Maximum simultaneous drum hits per onset (1..=9).
    pub max_hits_per_pos: u8,
}

impl Default for GrooveGrammarConfig {
    fn default() -> Self {
        Self {
            target_bars: 4,
            fill_bar: Some(3),
            time_sig: TimeSig::FourFour,
            max_hits_per_pos: 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroovePhase {
    ExpectBarOrStop,
    AfterBar,
    AfterPos { pos: u8 },
    AfterDrum { pos: u8 },
    AfterVel { pos: u8 },
    Finished,
}

#[derive(Debug, Clone)]
pub struct GrooveGrammarEngine {
    pub config: GrooveGrammarConfig,
    pub phase: GroovePhase,
    pub bars_started: usize,
    /// Bitmask over `GrooveVocab::drum_ids` indices used at the current onset.
    used_drums: u16,
    hits_at_pos: u8,
}

impl GrooveGrammarEngine {
    pub fn new(config: GrooveGrammarConfig) -> Self {
        Self {
            config,
            phase: GroovePhase::ExpectBarOrStop,
            bars_started: 0,
            used_drums: 0,
            hits_at_pos: 0,
        }
    }

    fn expected_bar_token(&self) -> u16 {
        let gv = &vocab().groove;
        if self.config.fill_bar == Some(self.bars_started) {
            gv.bar_fill_id
        } else {
            gv.bar_id
        }
    }

    fn drum_index(token_id: u16) -> Option<usize> {
        vocab().groove.drum_ids.iter().position(|&d| d == token_id)
    }

    fn allow_unused_drums(&self, logits: &mut [f32], original: &[f32]) {
        let gv = &vocab().groove;
        if self.hits_at_pos >= self.config.max_hits_per_pos.clamp(1, 9) {
            return;
        }
        for (idx, &did) in gv.drum_ids.iter().enumerate() {
            if self.used_drums & (1u16 << idx) == 0 {
                logits[did as usize] = original[did as usize];
            }
        }
    }

    /// Opens the next bar (merging both bar-type masses into the required one) or,
    /// on the final bar, merges `{Bar, Bar_FILL, EOS}` into `EOS`.
    fn allow_bar_or_stop(&self, logits: &mut [f32], original: &[f32]) {
        let gv = &vocab().groove;
        let bar_mass = log_add_exp(original[gv.bar_id as usize], original[gv.bar_fill_id as usize]);
        if self.bars_started < self.config.target_bars {
            let expected = self.expected_bar_token();
            logits[expected as usize] = if bar_mass.is_finite() { bar_mass } else { 0.0 };
        } else {
            let s = log_add_exp(bar_mass, original[gv.eos_id as usize]);
            logits[gv.eos_id as usize] = if s.is_finite() { s } else { 0.0 };
        }
    }

    pub fn apply_mask(&self, logits: &mut [f32]) {
        let gv = &vocab().groove;
        assert_eq!(logits.len(), gv.len(), "logits length must match Groove vocab");
        if self.phase == GroovePhase::Finished {
            logits.fill(f32::NEG_INFINITY);
            logits[gv.eos_id as usize] = 0.0;
            return;
        }
        let original = logits.to_vec();
        logits.fill(f32::NEG_INFINITY);
        let max_pos = self.config.time_sig.groove_positions_per_bar();

        match self.phase {
            GroovePhase::ExpectBarOrStop => self.allow_bar_or_stop(logits, &original),
            GroovePhase::AfterBar => {
                for p in 0..max_pos {
                    let pid = gv.pos_ids[p as usize];
                    logits[pid as usize] = original[pid as usize];
                }
            }
            GroovePhase::AfterPos { .. } => self.allow_unused_drums(logits, &original),
            GroovePhase::AfterDrum { .. } => {
                for &vid in &gv.vel_ids {
                    logits[vid as usize] = original[vid as usize];
                }
            }
            GroovePhase::AfterVel { pos } => {
                self.allow_unused_drums(logits, &original);
                for q in (pos + 1)..max_pos {
                    let pid = gv.pos_ids[q as usize];
                    logits[pid as usize] = original[pid as usize];
                }
                self.allow_bar_or_stop(logits, &original);
            }
            GroovePhase::Finished => unreachable!(),
        }
    }

    pub fn advance(&mut self, token_id: u16) -> Result<(), GrammarError> {
        let gv = &vocab().groove;
        let tok = gv
            .parse(token_id)
            .ok_or_else(|| GrammarError(format!("unknown groove token id {token_id}")))?;
        let max_pos = self.config.time_sig.groove_positions_per_bar();
        let can_open_bar = self.bars_started < self.config.target_bars;

        match (self.phase, tok) {
            (
                GroovePhase::ExpectBarOrStop | GroovePhase::AfterVel { .. },
                GrooveToken::Bar | GrooveToken::BarFill,
            ) if can_open_bar => {
                self.bars_started += 1;
                self.used_drums = 0;
                self.hits_at_pos = 0;
                self.phase = GroovePhase::AfterBar;
                Ok(())
            }
            (GroovePhase::ExpectBarOrStop | GroovePhase::AfterVel { .. }, GrooveToken::Eos)
                if !can_open_bar =>
            {
                self.phase = GroovePhase::Finished;
                Ok(())
            }
            (GroovePhase::AfterBar, GrooveToken::Pos(p)) if p < max_pos => {
                self.used_drums = 0;
                self.hits_at_pos = 0;
                self.phase = GroovePhase::AfterPos { pos: p };
                Ok(())
            }
            (GroovePhase::AfterVel { pos }, GrooveToken::Pos(q)) if q > pos && q < max_pos => {
                self.used_drums = 0;
                self.hits_at_pos = 0;
                self.phase = GroovePhase::AfterPos { pos: q };
                Ok(())
            }
            (GroovePhase::AfterPos { pos } | GroovePhase::AfterVel { pos }, GrooveToken::Drum(_)) => {
                let idx = Self::drum_index(token_id)
                    .ok_or_else(|| GrammarError(format!("drum id {token_id} not in vocab")))?;
                if self.used_drums & (1u16 << idx) != 0 {
                    return Err(GrammarError(format!("duplicate drum {token_id} at pos {pos}")));
                }
                self.used_drums |= 1u16 << idx;
                self.hits_at_pos += 1;
                self.phase = GroovePhase::AfterDrum { pos };
                Ok(())
            }
            (GroovePhase::AfterDrum { pos }, GrooveToken::Vel(_)) => {
                self.phase = GroovePhase::AfterVel { pos };
                Ok(())
            }
            _ => Err(GrammarError(format!(
                "illegal groove transition from {:?} on {:?}",
                self.phase, tok
            ))),
        }
    }

    /// Synchronises state from a Groove prompt (6-token header + optional bars).
    /// Header `TimeSig_*` tokens update `config.time_sig`.
    pub fn sync_from_prefix(&mut self, prefix: &[u16]) -> usize {
        let gv = &vocab().groove;
        let start_idx = prefix
            .iter()
            .position(|&t| t == gv.bar_id || t == gv.bar_fill_id)
            .unwrap_or(prefix.len());
        for &tok in &prefix[..start_idx] {
            if let Some(GrooveToken::TimeSig(ts)) = gv.parse(tok) {
                self.config.time_sig = ts;
            }
        }
        for &tok in &prefix[start_idx..] {
            let _ = self.advance(tok);
        }
        self.bars_started
    }
}
