use crate::vocab::{vocab, ChordQuality, GrooveToken, HarmoniaToken, TimeSig};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    UnknownTokenId(u16),
    PitchOutOfRange { pitch: i16, semitones: i8 },
    MalformedSequence(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::UnknownTokenId(id) => write!(f, "unknown token id {id}"),
            CodecError::PitchOutOfRange { pitch, semitones } => {
                write!(f, "pitch {pitch} out of piano range [21..=108] after shift {semitones}")
            }
            CodecError::MalformedSequence(msg) => write!(f, "malformed token sequence: {msg}"),
        }
    }
}

impl std::error::Error for CodecError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskMode {
    Continue,
    Fim,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfRangePolicy {
    Reject,
    OctaveFold,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarmoniaHeader {
    pub task: TaskMode,
    pub key_root: u8,
    pub key_is_minor: bool,
    pub density: u8,
    pub time_sig_str: String,
    pub tempo_bpm: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PianoNote {
    pub pos: u8,
    pub pitch: u8,
    pub velocity: u8,
    pub duration_ticks: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChordEvent {
    pub pos: u8,
    pub root: Option<u8>,
    pub quality: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PianoBar {
    pub chords: Vec<ChordEvent>,
    pub notes: Vec<PianoNote>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PianoPiece {
    pub header: HarmoniaHeader,
    pub bars: Vec<PianoBar>,
    pub fim_prefix_bars: Vec<PianoBar>,
    pub fim_suffix_bars: Vec<PianoBar>,
}

fn encode_bars_into(bars: &[PianoBar], out: &mut Vec<u16>) {
    let hv = &vocab().harmonia;
    for bar in bars {
        out.push(hv.bar_id);
        let mut chords: Vec<&ChordEvent> = bar.chords.iter().collect();
        chords.sort_by_key(|c| c.pos);
        let mut notes: Vec<&PianoNote> = bar
            .notes
            .iter()
            .filter(|n| hv.pitch_id(n.pitch).is_some())
            .collect();
        notes.sort_by_key(|n| (n.pos, n.pitch));

        let mut chord_idx = 0usize;
        let mut note_idx = 0usize;

        while chord_idx < chords.len() || note_idx < notes.len() {
            let next_chord_pos = chords.get(chord_idx).map(|c| c.pos).unwrap_or(u8::MAX);
            let next_note_pos = notes.get(note_idx).map(|n| n.pos).unwrap_or(u8::MAX);
            let cur_pos = next_chord_pos.min(next_note_pos);

            // Emit chords at pos 0 right after Bar (before Pos_0) when pos == 0
            if cur_pos == 0 {
                while chord_idx < chords.len() && chords[chord_idx].pos == 0 {
                    let ch = chords[chord_idx];
                    out.push(match (ch.root, ch.quality.as_deref()) {
                        (Some(r), Some(q)) => {
                            let qual = ChordQuality::from_str(q).unwrap_or(ChordQuality::Maj);
                            hv.chord_id(r, qual)
                        }
                        _ => hv.chord_n_id,
                    });
                    chord_idx += 1;
                }
            }

            let has_notes_at_pos = note_idx < notes.len() && notes[note_idx].pos == cur_pos;
            let has_chords_at_nonzero_pos =
                cur_pos > 0 && chord_idx < chords.len() && chords[chord_idx].pos == cur_pos;

            if has_notes_at_pos || has_chords_at_nonzero_pos {
                if let Some(pid) = hv.pos_id(cur_pos) {
                    out.push(pid);
                }
                while cur_pos > 0 && chord_idx < chords.len() && chords[chord_idx].pos == cur_pos {
                    let ch = chords[chord_idx];
                    out.push(match (ch.root, ch.quality.as_deref()) {
                        (Some(r), Some(q)) => {
                            let qual = ChordQuality::from_str(q).unwrap_or(ChordQuality::Maj);
                            hv.chord_id(r, qual)
                        }
                        _ => hv.chord_n_id,
                    });
                    chord_idx += 1;
                }
                while note_idx < notes.len() && notes[note_idx].pos == cur_pos {
                    let n = notes[note_idx];
                    if let Some(pitch_tok) = hv.pitch_id(n.pitch) {
                        let vel_bin = hv.quantize_velocity(n.velocity);
                        out.push(pitch_tok);
                        out.push(hv.vel_id(vel_bin));
                        out.push(hv.dur_id_for_ticks(n.duration_ticks));
                    }
                    note_idx += 1;
                }
            }
        }
    }
}

pub fn encode_harmonia(piece: &PianoPiece) -> Vec<u16> {
    let hv = &vocab().harmonia;
    let ts = TimeSig::from_str(&piece.header.time_sig_str).unwrap_or(TimeSig::FourFour);
    let mut out = Vec::with_capacity(64 + piece.bars.len() * 24);

    out.push(hv.bos_id);
    out.push(match piece.header.task {
        TaskMode::Continue => hv.task_cont_id,
        TaskMode::Fim => hv.task_fim_id,
    });
    out.push(hv.key_id(piece.header.key_root, piece.header.key_is_minor));
    out.push(hv.density_id(piece.header.density));
    out.push(hv.timesig_id(ts));
    out.push(hv.tempo_id(piece.header.tempo_bpm));

    match piece.header.task {
        TaskMode::Continue => {
            encode_bars_into(&piece.bars, &mut out);
            out.push(hv.eos_id);
        }
        TaskMode::Fim => {
            out.push(hv.fim_pre_id);
            encode_bars_into(&piece.fim_prefix_bars, &mut out);
            out.push(hv.fim_suf_id);
            encode_bars_into(&piece.fim_suffix_bars, &mut out);
            out.push(hv.fim_mid_id);
            encode_bars_into(&piece.bars, &mut out);
            out.push(hv.eom_id);
        }
    }
    out
}

pub fn decode_harmonia(tokens: &[u16]) -> Result<PianoPiece, CodecError> {
    let hv = &vocab().harmonia;
    let mut header = HarmoniaHeader {
        task: TaskMode::Continue,
        key_root: 0,
        key_is_minor: false,
        density: 2,
        time_sig_str: "4/4".to_string(),
        tempo_bpm: 120,
    };

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Section {
        Target,
        FimPre,
        FimSuf,
    }

    let mut section = Section::Target;
    let mut target_bars: Vec<PianoBar> = Vec::new();
    let mut pre_bars: Vec<PianoBar> = Vec::new();
    let mut suf_bars: Vec<PianoBar> = Vec::new();

    let mut cur_bar: Option<PianoBar> = None;
    let mut cur_pos: u8 = 0;
    let mut pending_pitch: Option<u8> = None;
    let mut pending_vel: Option<u8> = None;

    let flush_bar = |bar_opt: &mut Option<PianoBar>,
                     sec: Section,
                     target: &mut Vec<PianoBar>,
                     pre: &mut Vec<PianoBar>,
                     suf: &mut Vec<PianoBar>| {
        if let Some(b) = bar_opt.take() {
            match sec {
                Section::Target => target.push(b),
                Section::FimPre => pre.push(b),
                Section::FimSuf => suf.push(b),
            }
        }
    };

    for &id in tokens {
        let tok = hv.parse(id).ok_or(CodecError::UnknownTokenId(id))?;
        match tok {
            HarmoniaToken::Pad | HarmoniaToken::Bos | HarmoniaToken::Mask => {}
            HarmoniaToken::TaskCont => header.task = TaskMode::Continue,
            HarmoniaToken::TaskFim => header.task = TaskMode::Fim,
            HarmoniaToken::FimPre => {
                flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);
                section = Section::FimPre;
            }
            HarmoniaToken::FimSuf => {
                flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);
                section = Section::FimSuf;
            }
            HarmoniaToken::FimMid => {
                flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);
                section = Section::Target;
            }
            HarmoniaToken::Eos | HarmoniaToken::Eom => {
                flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);
                break;
            }
            HarmoniaToken::Key { root, is_minor } => {
                header.key_root = root;
                header.key_is_minor = is_minor;
            }
            HarmoniaToken::Density(d) => header.density = d,
            HarmoniaToken::TimeSig(ts) => header.time_sig_str = ts.as_str().to_string(),
            HarmoniaToken::Tempo(bpm) => header.tempo_bpm = bpm,
            HarmoniaToken::Bar => {
                flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);
                cur_bar = Some(PianoBar {
                    chords: Vec::new(),
                    notes: Vec::new(),
                });
                cur_pos = 0;
                pending_pitch = None;
                pending_vel = None;
            }
            HarmoniaToken::Pos(p) => {
                cur_pos = p;
                pending_pitch = None;
                pending_vel = None;
            }
            HarmoniaToken::Chord { root, quality } => {
                if let Some(ref mut bar) = cur_bar {
                    bar.chords.push(ChordEvent {
                        pos: cur_pos,
                        root: Some(root),
                        quality: Some(quality.as_str().to_string()),
                    });
                }
            }
            HarmoniaToken::ChordNone => {
                if let Some(ref mut bar) = cur_bar {
                    bar.chords.push(ChordEvent {
                        pos: cur_pos,
                        root: None,
                        quality: None,
                    });
                }
            }
            HarmoniaToken::Pitch(p) => {
                pending_pitch = Some(p);
                pending_vel = None;
            }
            HarmoniaToken::Vel(v) => {
                pending_vel = Some(hv.dequantize_velocity(v));
            }
            HarmoniaToken::Dur(ticks) => {
                if let (Some(bar), Some(pitch), Some(vel)) =
                    (cur_bar.as_mut(), pending_pitch.take(), pending_vel.take())
                {
                    bar.notes.push(PianoNote {
                        pos: cur_pos,
                        pitch,
                        velocity: vel,
                        duration_ticks: ticks,
                    });
                } else {
                    return Err(CodecError::MalformedSequence(
                        "Dur token without preceding Pitch and Vel".to_string(),
                    ));
                }
            }
        }
    }

    flush_bar(&mut cur_bar, section, &mut target_bars, &mut pre_bars, &mut suf_bars);

    Ok(PianoPiece {
        header,
        bars: target_bars,
        fim_prefix_bars: pre_bars,
        fim_suffix_bars: suf_bars,
    })
}

/// Simultaneously transposes ALL Pitch_*, Key_*, and Chord_* tokens by `semitones`.
/// `Chord_N` and all timing/velocity/structural tokens remain invariant.
pub fn transpose_harmonia_tokens(
    tokens: &[u16],
    semitones: i8,
    policy: OutOfRangePolicy,
) -> Result<Vec<u16>, CodecError> {
    let hv = &vocab().harmonia;
    if semitones == 0 {
        // Still validate token IDs.
        for &id in tokens {
            if hv.parse(id).is_none() {
                return Err(CodecError::UnknownTokenId(id));
            }
        }
        return Ok(tokens.to_vec());
    }

    let shift = i16::from(semitones);
    let mut out = Vec::with_capacity(tokens.len());

    for &id in tokens {
        let tok = hv.parse(id).ok_or(CodecError::UnknownTokenId(id))?;
        let new_id = match tok {
            HarmoniaToken::Pitch(p) => {
                let mut shifted = i16::from(p) + shift;
                let min_p = i16::from(hv.pitch_min);
                let max_p = i16::from(hv.pitch_max);
                if shifted < min_p || shifted > max_p {
                    match policy {
                        OutOfRangePolicy::Reject => {
                            return Err(CodecError::PitchOutOfRange {
                                pitch: i16::from(p),
                                semitones,
                            });
                        }
                        OutOfRangePolicy::OctaveFold => {
                            while shifted < min_p {
                                shifted += 12;
                            }
                            while shifted > max_p {
                                shifted -= 12;
                            }
                        }
                    }
                }
                hv.pitch_id(shifted as u8).ok_or(CodecError::PitchOutOfRange {
                    pitch: i16::from(p),
                    semitones,
                })?
            }
            HarmoniaToken::Key { root, is_minor } => {
                let new_root = (i16::from(root) + shift).rem_euclid(12) as u8;
                hv.key_id(new_root, is_minor)
            }
            HarmoniaToken::Chord { root, quality } => {
                let new_root = (i16::from(root) + shift).rem_euclid(12) as u8;
                hv.chord_id(new_root, quality)
            }
            _ => id,
        };
        out.push(new_id);
    }

    Ok(out)
}

/// Computes the largest safe `[min_shift, max_shift]` within `[-5, +5]` so that
/// no `Pitch_*` token leaves `[21..=108]`.
pub fn max_safe_transposition_range(tokens: &[u16]) -> (i8, i8) {
    let hv = &vocab().harmonia;
    let mut min_p = hv.pitch_max;
    let mut max_p = hv.pitch_min;
    let mut has_pitch = false;

    for &id in tokens {
        if let Some(HarmoniaToken::Pitch(p)) = hv.parse(id) {
            has_pitch = true;
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }

    if !has_pitch {
        return (-5, 5);
    }

    let down = -((min_p - hv.pitch_min) as i16).min(5) as i8;
    let up = ((hv.pitch_max - max_p) as i16).min(5) as i8;
    (down, up)
}

// ============================================================================
// Model B — Groove (Drum) Codec
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrooveHeader {
    pub style_idx: u8,
    pub tempo_bpm: u16,
    pub time_sig_str: String,
    pub is_fill_mode: bool,
    pub bars_count: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrumHit {
    pub pos: u8,
    pub gm_pitch: u8,
    pub velocity: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrumBar {
    pub is_fill: bool,
    pub hits: Vec<DrumHit>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrumPiece {
    pub header: GrooveHeader,
    pub bars: Vec<DrumBar>,
}

pub fn encode_groove(piece: &DrumPiece) -> Vec<u16> {
    let gv = &vocab().groove;
    let ts = TimeSig::from_str(&piece.header.time_sig_str).unwrap_or(TimeSig::FourFour);
    let mut out = Vec::with_capacity(32 + piece.bars.len() * 24);

    out.push(gv.bos_id);
    out.push(gv.style_ids[(piece.header.style_idx as usize).min(gv.style_ids.len() - 1)]);
    out.push(gv.tempo_id(piece.header.tempo_bpm));
    out.push(gv.timesig_id(ts));
    out.push(if piece.header.is_fill_mode {
        gv.fill_id
    } else {
        gv.beat_id
    });
    let bars_n = piece.header.bars_count.clamp(1, 16) as usize;
    out.push(gv.bars_ids[bars_n - 1]);

    for bar in &piece.bars {
        out.push(if bar.is_fill {
            gv.bar_fill_id
        } else {
            gv.bar_id
        });
        let mut hits: Vec<&DrumHit> = bar.hits.iter().collect();
        hits.sort_by_key(|h| (h.pos, h.gm_pitch));
        let mut last_pos: Option<u8> = None;
        for hit in hits {
            if let Some(gm_p) = gv.map_roland_pitch(hit.gm_pitch) {
                if let Some(drum_id) = gv.drum_id_for_gm(gm_p) {
                    if last_pos != Some(hit.pos) && (hit.pos as usize) < gv.pos_ids.len() {
                        out.push(gv.pos_ids[hit.pos as usize]);
                        last_pos = Some(hit.pos);
                    }
                    out.push(drum_id);
                    let vbin = gv.quantize_velocity(hit.velocity);
                    out.push(gv.vel_ids[vbin as usize]);
                }
            }
        }
    }

    out.push(gv.eos_id);
    out
}

pub fn decode_groove(tokens: &[u16]) -> Result<DrumPiece, CodecError> {
    let gv = &vocab().groove;
    let mut header = GrooveHeader {
        style_idx: 0,
        tempo_bpm: 120,
        time_sig_str: "4/4".to_string(),
        is_fill_mode: false,
        bars_count: 4,
    };
    let mut bars: Vec<DrumBar> = Vec::new();
    let mut cur_bar: Option<DrumBar> = None;
    let mut cur_pos: u8 = 0;
    let mut pending_drum: Option<u8> = None;

    for &id in tokens {
        let tok = gv.parse(id).ok_or(CodecError::UnknownTokenId(id))?;
        match tok {
            GrooveToken::Pad | GrooveToken::Bos | GrooveToken::Mask => {}
            GrooveToken::Eos => {
                if let Some(b) = cur_bar.take() {
                    bars.push(b);
                }
                break;
            }
            GrooveToken::Style(s) => header.style_idx = s,
            GrooveToken::Tempo(bpm) => header.tempo_bpm = bpm,
            GrooveToken::TimeSig(ts) => header.time_sig_str = ts.as_str().to_string(),
            GrooveToken::Beat => header.is_fill_mode = false,
            GrooveToken::Fill => header.is_fill_mode = true,
            GrooveToken::Bars(n) => header.bars_count = n,
            GrooveToken::Bar => {
                if let Some(b) = cur_bar.take() {
                    bars.push(b);
                }
                cur_bar = Some(DrumBar {
                    is_fill: false,
                    hits: Vec::new(),
                });
                cur_pos = 0;
                pending_drum = None;
            }
            GrooveToken::BarFill => {
                if let Some(b) = cur_bar.take() {
                    bars.push(b);
                }
                cur_bar = Some(DrumBar {
                    is_fill: true,
                    hits: Vec::new(),
                });
                cur_pos = 0;
                pending_drum = None;
            }
            GrooveToken::Pos(p) => {
                cur_pos = p;
                pending_drum = None;
            }
            GrooveToken::Drum(gm) => {
                pending_drum = Some(gm);
            }
            GrooveToken::Vel(v) => {
                if let (Some(bar), Some(gm)) = (cur_bar.as_mut(), pending_drum.take()) {
                    bar.hits.push(DrumHit {
                        pos: cur_pos,
                        gm_pitch: gm,
                        velocity: gv.dequantize_velocity(v),
                    });
                } else {
                    return Err(CodecError::MalformedSequence(
                        "Drum Vel token without preceding Drum_*".to_string(),
                    ));
                }
            }
        }
    }

    if let Some(b) = cur_bar.take() {
        bars.push(b);
    }

    Ok(DrumPiece { header, bars })
}
