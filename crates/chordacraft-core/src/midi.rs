use crate::codec::{DrumPiece, HarmoniaHeader, PianoBar, PianoNote, PianoPiece, TaskMode};
use crate::vocab::{vocab, TimeSig};
use midly::num::{u15, u24, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, Track, TrackEvent, TrackEventKind};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::fmt;

const PPQN: u16 = 480;
const TICKS_PER_HARMONIA_POS: u32 = (PPQN as u32) / 12; // 40 ticks
const TICKS_PER_GROOVE_POS: u32 = (PPQN as u32) / 24; // 20 ticks

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidiError(pub String);

impl fmt::Display for MidiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "midi error: {}", self.0)
    }
}

impl std::error::Error for MidiError {}

fn build_meta_track(tempo_bpm: u16, ts: TimeSig) -> Track<'static> {
    let us_per_quarter = (60_000_000u32 / u32::from(tempo_bpm.max(40))).min(0xFF_FFFF);
    let (num, den) = ts.numerator_denominator();
    let den_pow = match den {
        8 => 3u8,
        _ => 2u8,
    };
    vec![
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::from(us_per_quarter))),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::TimeSignature(num, den_pow, 24, 8)),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ]
}

fn events_from_abs(mut abs_events: Vec<(u32, MidiMessage)>) -> Track<'static> {
    abs_events.sort_by_key(|(tick, _)| *tick);
    let mut track = Vec::with_capacity(abs_events.len() + 1);
    let mut prev = 0u32;
    for (tick, msg) in abs_events {
        let delta = tick.saturating_sub(prev);
        prev = tick;
        track.push(TrackEvent {
            delta: u28::from(delta),
            kind: TrackEventKind::Midi {
                channel: match msg {
                    _ => u4::from(0),
                },
                message: msg,
            },
        });
    }
    track.push(TrackEvent {
        delta: u28::from(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    track
}

fn events_from_abs_ch(mut abs_events: Vec<(u32, u8, MidiMessage)>) -> Track<'static> {
    abs_events.sort_by_key(|(tick, _, _)| *tick);
    let mut track = Vec::with_capacity(abs_events.len() + 1);
    let mut prev = 0u32;
    for (tick, ch, msg) in abs_events {
        let delta = tick.saturating_sub(prev);
        prev = tick;
        track.push(TrackEvent {
            delta: u28::from(delta),
            kind: TrackEventKind::Midi {
                channel: u4::from(ch),
                message: msg,
            },
        });
    }
    track.push(TrackEvent {
        delta: u28::from(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    track
}

fn build_drum_track(d_piece: &DrumPiece, ts: TimeSig) -> Track<'static> {
    let bar_ticks = u32::from(ts.groove_positions_per_bar()) * TICKS_PER_GROOVE_POS;
    let mut abs = Vec::new();
    let drum_dur = TICKS_PER_GROOVE_POS * 2;
    for (bar_idx, bar) in d_piece.bars.iter().enumerate() {
        let bar_start = (bar_idx as u32) * bar_ticks;
        for hit in &bar.hits {
            let start = bar_start + u32::from(hit.pos) * TICKS_PER_GROOVE_POS;
            let key = u7::from(hit.gm_pitch.clamp(21, 108));
            let vel = u7::from(hit.velocity.clamp(1, 127));
            abs.push((start, 9u8, MidiMessage::NoteOn { key, vel }));
            abs.push((
                start + drum_dur,
                9u8,
                MidiMessage::NoteOff {
                    key,
                    vel: u7::from(0),
                },
            ));
        }
    }
    events_from_abs_ch(abs)
}

pub fn piano_piece_to_midi_bytes(piece: &PianoPiece) -> Vec<u8> {
    project_to_multitrack_midi(Some(piece), None)
}

pub fn project_to_multitrack_midi(
    piano: Option<&PianoPiece>,
    drums: Option<&DrumPiece>,
) -> Vec<u8> {
    let tempo_bpm = piano
        .map(|p| p.header.tempo_bpm)
        .or_else(|| drums.map(|d| d.header.tempo_bpm))
        .unwrap_or(120);
    let ts = piano
        .and_then(|p| TimeSig::from_str(&p.header.time_sig_str))
        .or_else(|| drums.and_then(|d| TimeSig::from_str(&d.header.time_sig_str)))
        .unwrap_or(TimeSig::FourFour);

    let mut tracks: Vec<Track<'static>> = vec![build_meta_track(tempo_bpm, ts)];

    if let Some(p_piece) = piano {
        let bar_ticks = u32::from(ts.harmonia_positions_per_bar()) * TICKS_PER_HARMONIA_POS;
        let mut abs = Vec::new();
        abs.push((
            0u32,
            0u8,
            MidiMessage::ProgramChange {
                program: u7::from(0),
            },
        ));
        for (bar_idx, bar) in p_piece.bars.iter().enumerate() {
            let bar_start = (bar_idx as u32) * bar_ticks;
            for n in &bar.notes {
                let start = bar_start + u32::from(n.pos) * TICKS_PER_HARMONIA_POS;
                let dur = u32::from(n.duration_ticks.max(1)) * TICKS_PER_HARMONIA_POS;
                let key = u7::from(n.pitch.clamp(21, 108));
                let vel = u7::from(n.velocity.clamp(1, 127));
                abs.push((start, 0u8, MidiMessage::NoteOn { key, vel }));
                abs.push((
                    start + dur,
                    0u8,
                    MidiMessage::NoteOff {
                        key,
                        vel: u7::from(0),
                    },
                ));
            }
        }
        tracks.push(events_from_abs_ch(abs));
    }

    if let Some(d_piece) = drums {
        tracks.push(build_drum_track(d_piece, ts));
    }

    let _ = events_from_abs;
    let smf = Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::from(PPQN))),
        tracks,
    };
    let mut bytes = Vec::new();
    smf.write_std(&mut bytes).expect("write SMF into Vec<u8>");
    bytes
}

pub fn midi_bytes_to_piano_piece(bytes: &[u8]) -> Result<PianoPiece, MidiError> {
    let smf = Smf::parse(bytes).map_err(|e| MidiError(format!("SMF parse failed: {e}")))?;
    let ppqn = match smf.header.timing {
        Timing::Metrical(t) => u16::from(t),
        Timing::Timecode(_, _) => {
            return Err(MidiError("SMPTE timing unsupported".to_string()));
        }
    };

    let hv = &vocab().harmonia;
    let mut tempo_bpm: u16 = 120;
    let mut time_sig = TimeSig::FourFour;
    let mut notes_abs: Vec<(u32, u8, u8, u32)> = Vec::new();

    for track in &smf.tracks {
        let mut abs_tick = 0u32;
        let mut active: HashMap<(u8, u8), (u32, u8)> = HashMap::new();
        for ev in track {
            abs_tick += u32::from(ev.delta);
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(us)) => {
                    let us_val = u32::from(us).max(1);
                    tempo_bpm = hv.quantize_tempo(60_000_000.0 / us_val as f32);
                }
                TrackEventKind::Meta(MetaMessage::TimeSignature(num, den_pow, _, _)) => {
                    let den = 1u8 << den_pow;
                    time_sig = match (num, den) {
                        (3, 4) => TimeSig::ThreeFour,
                        (6, 8) => TimeSig::SixEight,
                        _ => TimeSig::FourFour,
                    };
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = u8::from(channel);
                    if ch == 9 {
                        continue; // skip drum channel for piano extraction
                    }
                    match message {
                        MidiMessage::NoteOn { key, vel } => {
                            let k = u8::from(key);
                            let v = u8::from(vel);
                            if v > 0 {
                                active.insert((ch, k), (abs_tick, v));
                            } else if let Some((start, sv)) = active.remove(&(ch, k)) {
                                notes_abs.push((start, k, sv, abs_tick.saturating_sub(start)));
                            }
                        }
                        MidiMessage::NoteOff { key, .. } => {
                            let k = u8::from(key);
                            if let Some((start, sv)) = active.remove(&(ch, k)) {
                                notes_abs.push((start, k, sv, abs_tick.saturating_sub(start)));
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    let pos_per_bar = u32::from(time_sig.harmonia_positions_per_bar());
    let mut max_bar = 0usize;
    let mut quantized_notes: Vec<(usize, PianoNote)> = Vec::new();

    for (start_tick, pitch, vel, dur_tick) in notes_abs {
        if pitch < hv.pitch_min || pitch > hv.pitch_max {
            continue;
        }
        let total_pos = ((start_tick as f64) * 12.0 / f64::from(ppqn)).round() as u32;
        let bar_idx = (total_pos / pos_per_bar) as usize;
        let pos = (total_pos % pos_per_bar) as u8;
        let raw_dur_pos = ((dur_tick as f64) * 12.0 / f64::from(ppqn)).round().max(1.0) as u16;
        let q_dur = hv.quantize_duration_ticks(raw_dur_pos);
        let q_vel = hv.dequantize_velocity(hv.quantize_velocity(vel));
        max_bar = max_bar.max(bar_idx);
        quantized_notes.push((
            bar_idx,
            PianoNote {
                pos,
                pitch,
                velocity: q_vel,
                duration_ticks: q_dur,
            },
        ));
    }

    let num_bars = if quantized_notes.is_empty() {
        0
    } else {
        max_bar + 1
    };
    let mut bars = vec![
        PianoBar {
            chords: Vec::new(),
            notes: Vec::new(),
        };
        num_bars
    ];
    for (bar_idx, note) in quantized_notes {
        bars[bar_idx].notes.push(note);
    }
    for bar in &mut bars {
        bar.notes.sort_by_key(|n| (n.pos, n.pitch));
    }

    Ok(PianoPiece {
        header: HarmoniaHeader {
            task: TaskMode::Continue,
            key_root: 0,
            key_is_minor: false,
            density: 2,
            time_sig_str: time_sig.as_str().to_string(),
            tempo_bpm,
        },
        bars,
        fim_prefix_bars: Vec::new(),
        fim_suffix_bars: Vec::new(),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct HumanizedNote {
    pub onset_ms: f32,
    pub duration_ms: f32,
    pub pitch: u8,
    pub velocity: u8,
}

/// Applies bounded ±10 ms micro-timing humanization and metrical velocity expression
/// for browser/WAV playback without altering underlying symbolic scores.
pub fn humanize_piano_notes(
    piece: &PianoPiece,
    seed: u64,
    max_jitter_ms: f32,
) -> Vec<HumanizedNote> {
    let ts = TimeSig::from_str(&piece.header.time_sig_str).unwrap_or(TimeSig::FourFour);
    let ms_per_beat = 60_000.0f32 / f32::from(piece.header.tempo_bpm.max(40));
    let ms_per_pos = ms_per_beat / 12.0;
    let bar_ms = f32::from(ts.harmonia_positions_per_bar()) * ms_per_pos;
    let jitter_lim = max_jitter_ms.clamp(0.0, 10.0);

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for (bar_idx, bar) in piece.bars.iter().enumerate() {
        let bar_start = (bar_idx as f32) * bar_ms;
        for n in &bar.notes {
            let base_onset = bar_start + f32::from(n.pos) * ms_per_pos;
            let jitter = rng.gen_range(-jitter_lim..=jitter_lim);
            let beat_accent: i16 = if n.pos == 0 {
                7
            } else if n.pos == 24 {
                3
            } else if n.pos % 12 != 0 {
                -3
            } else {
                0
            };
            let vel_delta = rng.gen_range(-5i16..=5i16);
            let vel = (i16::from(n.velocity) + beat_accent + vel_delta).clamp(1, 127) as u8;
            out.push(HumanizedNote {
                onset_ms: (base_onset + jitter).max(0.0),
                duration_ms: (f32::from(n.duration_ticks) * ms_per_pos).max(15.0),
                pitch: n.pitch,
                velocity: vel,
            });
        }
    }
    out
}

fn build_humanized_piano_track(
    piece: &PianoPiece,
    tempo_bpm: u16,
    seed: u64,
    max_jitter_ms: f32,
) -> Track<'static> {
    let humanized = humanize_piano_notes(piece, seed, max_jitter_ms);
    let mut abs = Vec::with_capacity(humanized.len() * 2 + 1);
    abs.push((
        0u32,
        0u8,
        MidiMessage::ProgramChange {
            program: u7::from(0),
        },
    ));
    let ticks_per_ms = (f32::from(PPQN) * f32::from(tempo_bpm)) / 60_000.0f32;
    for hn in humanized {
        let start = (hn.onset_ms * ticks_per_ms).round().max(0.0) as u32;
        let dur_ticks = ((hn.duration_ms * ticks_per_ms).round() as u32).max(20);
        let key = u7::from(hn.pitch.clamp(21, 108));
        let vel = u7::from(hn.velocity.clamp(1, 127));
        abs.push((start, 0u8, MidiMessage::NoteOn { key, vel }));
        abs.push((
            start + dur_ticks,
            0u8,
            MidiMessage::NoteOff {
                key,
                vel: u7::from(0),
            },
        ));
    }
    events_from_abs_ch(abs)
}

/// Renders a `PianoPiece` directly to Standard MIDI File bytes with expressive humanization.
pub fn piano_piece_to_humanized_midi_bytes(
    piece: &PianoPiece,
    seed: u64,
    max_jitter_ms: f32,
) -> Vec<u8> {
    project_to_humanized_multitrack_midi(Some(piece), None, seed, max_jitter_ms)
}

/// Renders combined humanized Piano (channel 0) and Drum Groove (channel 9) tracks into Format 1 SMF.
pub fn project_to_humanized_multitrack_midi(
    piano: Option<&PianoPiece>,
    drums: Option<&DrumPiece>,
    seed: u64,
    max_jitter_ms: f32,
) -> Vec<u8> {
    let tempo_bpm = piano
        .map(|p| p.header.tempo_bpm)
        .or_else(|| drums.map(|d| d.header.tempo_bpm))
        .unwrap_or(120)
        .max(40);
    let ts = piano
        .and_then(|p| TimeSig::from_str(&p.header.time_sig_str))
        .or_else(|| drums.and_then(|d| TimeSig::from_str(&d.header.time_sig_str)))
        .unwrap_or(TimeSig::FourFour);

    let mut tracks: Vec<Track<'static>> = vec![build_meta_track(tempo_bpm, ts)];
    if let Some(p_piece) = piano {
        tracks.push(build_humanized_piano_track(
            p_piece,
            tempo_bpm,
            seed,
            max_jitter_ms,
        ));
    }
    if let Some(d_piece) = drums {
        tracks.push(build_drum_track(d_piece, ts));
    }

    let smf = Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::from(PPQN))),
        tracks,
    };
    let mut bytes = Vec::new();
    smf.write_std(&mut bytes).expect("write humanized multitrack SMF into Vec<u8>");
    bytes
}
