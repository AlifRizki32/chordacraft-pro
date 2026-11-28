use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

const VOCAB_JSON: &str = include_str!("../../../shared/vocab.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeSig {
    FourFour,
    ThreeFour,
    SixEight,
}

impl TimeSig {
    pub fn as_str(self) -> &'static str {
        match self {
            TimeSig::FourFour => "4/4",
            TimeSig::ThreeFour => "3/4",
            TimeSig::SixEight => "6/8",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "4/4" => Some(TimeSig::FourFour),
            "3/4" => Some(TimeSig::ThreeFour),
            "6/8" => Some(TimeSig::SixEight),
            _ => None,
        }
    }

    pub fn index(self) -> usize {
        match self {
            TimeSig::FourFour => 0,
            TimeSig::ThreeFour => 1,
            TimeSig::SixEight => 2,
        }
    }

    /// Number of 12-tick/beat positions per bar for Harmonia.
    /// 4/4 -> 48, 3/4 -> 36, 6/8 -> 36 (3 quarter-note beats).
    pub fn harmonia_positions_per_bar(self) -> u8 {
        match self {
            TimeSig::FourFour => 48,
            TimeSig::ThreeFour => 36,
            TimeSig::SixEight => 36,
        }
    }

    /// Number of 24-tick/beat positions per bar for Groove.
    pub fn groove_positions_per_bar(self) -> u8 {
        match self {
            TimeSig::FourFour => 96,
            TimeSig::ThreeFour => 72,
            TimeSig::SixEight => 72,
        }
    }

    pub fn numerator_denominator(self) -> (u8, u8) {
        match self {
            TimeSig::FourFour => (4, 4),
            TimeSig::ThreeFour => (3, 4),
            TimeSig::SixEight => (6, 8),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChordQuality {
    Maj,
    Min,
    Dom7,
    Maj7,
    Min7,
    Dim,
    Sus4,
}

impl ChordQuality {
    pub fn as_str(self) -> &'static str {
        match self {
            ChordQuality::Maj => "maj",
            ChordQuality::Min => "min",
            ChordQuality::Dom7 => "7",
            ChordQuality::Maj7 => "maj7",
            ChordQuality::Min7 => "min7",
            ChordQuality::Dim => "dim",
            ChordQuality::Sus4 => "sus4",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "maj" => Some(ChordQuality::Maj),
            "min" => Some(ChordQuality::Min),
            "7" => Some(ChordQuality::Dom7),
            "maj7" => Some(ChordQuality::Maj7),
            "min7" => Some(ChordQuality::Min7),
            "dim" => Some(ChordQuality::Dim),
            "sus4" => Some(ChordQuality::Sus4),
            _ => None,
        }
    }

    pub fn index(self) -> usize {
        match self {
            ChordQuality::Maj => 0,
            ChordQuality::Min => 1,
            ChordQuality::Dom7 => 2,
            ChordQuality::Maj7 => 3,
            ChordQuality::Min7 => 4,
            ChordQuality::Dim => 5,
            ChordQuality::Sus4 => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmoniaToken {
    Pad,
    Bos,
    Eos,
    Mask,
    TaskCont,
    TaskFim,
    FimPre,
    FimSuf,
    FimMid,
    Eom,
    Key { root: u8, is_minor: bool },
    Density(u8),
    TimeSig(TimeSig),
    Tempo(u16),
    Chord { root: u8, quality: ChordQuality },
    ChordNone,
    Bar,
    Pos(u8),
    Pitch(u8),
    Vel(u8),
    Dur(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrooveToken {
    Pad,
    Bos,
    Eos,
    Mask,
    Beat,
    Fill,
    Bar,
    BarFill,
    Bars(u8),
    TimeSig(TimeSig),
    Style(u8),
    Tempo(u16),
    Pos(u8),
    Drum(u8),
    Vel(u8),
}

#[derive(Debug, Deserialize)]
struct VocabJson {
    schema_version: String,
    locked: bool,
    pitch_classes: Vec<String>,
    chord_qualities: Vec<String>,
    tempo_bins: Vec<u16>,
    harmonia: HarmoniaJson,
    groove: GrooveJson,
}

#[derive(Debug, Deserialize)]
struct HarmoniaJson {
    beat_res: u16,
    max_context: usize,
    pitch_min: u8,
    pitch_max: u8,
    velocity_bins: u8,
    velocity_centers: Vec<u8>,
    duration_ticks: Vec<u16>,
    tokens: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct DrumClassJson {
    #[allow(dead_code)]
    name: String,
    gm_pitch: u8,
    roland_pitches: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct GrooveJson {
    beat_res: u16,
    max_context: usize,
    velocity_bins: u8,
    velocity_centers: Vec<u8>,
    drum_classes: Vec<DrumClassJson>,
    styles: Vec<String>,
    tokens: Vec<String>,
}

#[derive(Debug)]
pub struct HarmoniaVocab {
    pub beat_res: u16,
    pub max_context: usize,
    pub pitch_min: u8,
    pub pitch_max: u8,
    pub velocity_bins: u8,
    pub velocity_centers: Vec<u8>,
    pub tempo_bins: Vec<u16>,
    pub duration_ticks: Vec<u16>,
    pub id_to_str: Vec<String>,
    pub str_to_id: HashMap<String, u16>,
    pub id_to_tok: Vec<HarmoniaToken>,
    pub pad_id: u16,
    pub bos_id: u16,
    pub eos_id: u16,
    pub mask_id: u16,
    pub task_cont_id: u16,
    pub task_fim_id: u16,
    pub fim_pre_id: u16,
    pub fim_suf_id: u16,
    pub fim_mid_id: u16,
    pub eom_id: u16,
    pub bar_id: u16,
    pub chord_n_id: u16,
    pub key_ids: [[u16; 2]; 12],
    pub density_ids: [u16; 4],
    pub timesig_ids: [u16; 3],
    pub tempo_ids: Vec<(u16, u16)>,
    pub chord_ids: [[u16; 7]; 12],
    pub pos_ids: [u16; 48],
    pub pitch_ids: [u16; 88],
    pub vel_ids: [u16; 8],
    pub dur_ids: Vec<(u16, u16)>,
}

impl HarmoniaVocab {
    pub fn len(&self) -> usize {
        self.id_to_str.len()
    }

    pub fn token_str(&self, id: u16) -> Option<&str> {
        self.id_to_str.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_id(&self, s: &str) -> Option<u16> {
        self.str_to_id.get(s).copied()
    }

    pub fn parse(&self, id: u16) -> Option<HarmoniaToken> {
        self.id_to_tok.get(id as usize).copied()
    }

    pub fn key_id(&self, root: u8, is_minor: bool) -> u16 {
        self.key_ids[(root % 12) as usize][usize::from(is_minor)]
    }

    pub fn chord_id(&self, root: u8, quality: ChordQuality) -> u16 {
        self.chord_ids[(root % 12) as usize][quality.index()]
    }

    pub fn density_id(&self, density: u8) -> u16 {
        self.density_ids[density.clamp(1, 4) as usize - 1]
    }

    pub fn timesig_id(&self, ts: TimeSig) -> u16 {
        self.timesig_ids[ts.index()]
    }

    pub fn tempo_id(&self, bpm: u16) -> u16 {
        let mut best_id = self.tempo_ids[0].1;
        let mut best_diff = u16::MAX;
        for &(bin_bpm, id) in &self.tempo_ids {
            let diff = bin_bpm.abs_diff(bpm);
            if diff < best_diff {
                best_diff = diff;
                best_id = id;
            }
        }
        best_id
    }

    pub fn quantize_tempo(&self, bpm: f32) -> u16 {
        let clamped = bpm.round().clamp(40.0, 220.0) as u16;
        let mut best_bpm = self.tempo_bins[0];
        let mut best_diff = u16::MAX;
        for &b in &self.tempo_bins {
            let d = b.abs_diff(clamped);
            if d < best_diff {
                best_diff = d;
                best_bpm = b;
            }
        }
        best_bpm
    }

    pub fn pos_id(&self, pos: u8) -> Option<u16> {
        self.pos_ids.get(pos as usize).copied()
    }

    pub fn pitch_id(&self, pitch: u8) -> Option<u16> {
        if pitch < self.pitch_min || pitch > self.pitch_max {
            None
        } else {
            Some(self.pitch_ids[(pitch - self.pitch_min) as usize])
        }
    }

    pub fn quantize_velocity(&self, vel: u8) -> u8 {
        let v = vel.clamp(1, 127);
        ((v as u16 * self.velocity_bins as u16 - 1) / 127) as u8
    }

    pub fn dequantize_velocity(&self, bin: u8) -> u8 {
        self.velocity_centers
            .get(bin as usize)
            .copied()
            .unwrap_or(72)
    }

    pub fn vel_id(&self, bin: u8) -> u16 {
        self.vel_ids[(bin as usize).min(self.vel_ids.len() - 1)]
    }

    pub fn quantize_duration_ticks(&self, ticks: u16) -> u16 {
        let t = ticks.clamp(1, 144);
        let mut best = self.duration_ticks[0];
        let mut best_diff = u16::MAX;
        for &d in &self.duration_ticks {
            let diff = d.abs_diff(t);
            if diff < best_diff {
                best_diff = diff;
                best = d;
            }
        }
        best
    }

    pub fn dur_id_for_ticks(&self, ticks: u16) -> u16 {
        let q = self.quantize_duration_ticks(ticks);
        for &(d, id) in &self.dur_ids {
            if d == q {
                return id;
            }
        }
        self.dur_ids[0].1
    }
}

#[derive(Debug)]
pub struct GrooveVocab {
    pub beat_res: u16,
    pub max_context: usize,
    pub velocity_bins: u8,
    pub velocity_centers: Vec<u8>,
    pub tempo_bins: Vec<u16>,
    pub styles: Vec<String>,
    pub gm_drum_pitches: [u8; 9],
    pub roland_to_gm: [Option<u8>; 128],
    pub id_to_str: Vec<String>,
    pub str_to_id: HashMap<String, u16>,
    pub id_to_tok: Vec<GrooveToken>,
    pub pad_id: u16,
    pub bos_id: u16,
    pub eos_id: u16,
    pub mask_id: u16,
    pub beat_id: u16,
    pub fill_id: u16,
    pub bar_id: u16,
    pub bar_fill_id: u16,
    pub bars_ids: [u16; 16],
    pub timesig_ids: [u16; 3],
    pub style_ids: Vec<u16>,
    pub tempo_ids: Vec<(u16, u16)>,
    pub pos_ids: [u16; 96],
    pub drum_ids: [u16; 9],
    pub vel_ids: [u16; 16],
}

impl GrooveVocab {
    pub fn len(&self) -> usize {
        self.id_to_str.len()
    }

    pub fn token_str(&self, id: u16) -> Option<&str> {
        self.id_to_str.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_id(&self, s: &str) -> Option<u16> {
        self.str_to_id.get(s).copied()
    }

    pub fn parse(&self, id: u16) -> Option<GrooveToken> {
        self.id_to_tok.get(id as usize).copied()
    }

    pub fn map_roland_pitch(&self, pitch: u8) -> Option<u8> {
        self.roland_to_gm.get(pitch as usize).copied().flatten()
    }

    pub fn drum_id_for_gm(&self, gm_pitch: u8) -> Option<u16> {
        self.gm_drum_pitches
            .iter()
            .position(|&p| p == gm_pitch)
            .map(|idx| self.drum_ids[idx])
    }

    pub fn quantize_velocity(&self, vel: u8) -> u8 {
        let v = vel.clamp(1, 127);
        ((v as u16 * self.velocity_bins as u16 - 1) / 127) as u8
    }

    pub fn dequantize_velocity(&self, bin: u8) -> u8 {
        self.velocity_centers
            .get(bin as usize)
            .copied()
            .unwrap_or(68)
    }

    pub fn tempo_id(&self, bpm: u16) -> u16 {
        let mut best_id = self.tempo_ids[0].1;
        let mut best_diff = u16::MAX;
        for &(bin_bpm, id) in &self.tempo_ids {
            let diff = bin_bpm.abs_diff(bpm);
            if diff < best_diff {
                best_diff = diff;
                best_id = id;
            }
        }
        best_id
    }

    pub fn timesig_id(&self, ts: TimeSig) -> u16 {
        self.timesig_ids[ts.index()]
    }
}

#[derive(Debug)]
pub struct VocabBundle {
    pub schema_version: String,
    pub locked: bool,
    pub pitch_classes: Vec<String>,
    pub harmonia: HarmoniaVocab,
    pub groove: GrooveVocab,
}

static VOCAB_INSTANCE: OnceLock<VocabBundle> = OnceLock::new();

pub fn vocab() -> &'static VocabBundle {
    VOCAB_INSTANCE.get_or_init(build_vocab_bundle)
}

fn pc_index(pc_map: &HashMap<String, u8>, s: &str) -> u8 {
    *pc_map.get(s).expect("unknown pitch class in vocab.json")
}

fn parse_dur_ticks(spec: &str) -> u16 {
    let parts: Vec<&str> = spec.split('.').collect();
    assert_eq!(parts.len(), 3, "invalid Dur token: {spec}");
    let beats: u16 = parts[0].parse().expect("dur beats");
    let rem: u16 = parts[1].parse().expect("dur rem");
    let res: u16 = parts[2].parse().expect("dur res");
    match res {
        12 => beats * 12 + rem,
        4 => (beats * 4 + rem) * 3,
        _ => panic!("unexpected duration resolution {res}"),
    }
}

fn build_vocab_bundle() -> VocabBundle {
    let raw: VocabJson = serde_json::from_str(VOCAB_JSON).expect("valid shared/vocab.json");
    assert!(raw.locked, "shared/vocab.json must remain locked");

    let mut pc_map = HashMap::new();
    for (i, pc) in raw.pitch_classes.iter().enumerate() {
        pc_map.insert(pc.clone(), i as u8);
    }

    // Build Harmonia
    let mut h_str_to_id = HashMap::with_capacity(raw.harmonia.tokens.len());
    let mut h_id_to_tok = Vec::with_capacity(raw.harmonia.tokens.len());
    let mut key_ids = [[0u16; 2]; 12];
    let mut density_ids = [0u16; 4];
    let mut timesig_ids = [0u16; 3];
    let mut tempo_ids = Vec::new();
    let mut chord_ids = [[0u16; 7]; 12];
    let mut pos_ids = [0u16; 48];
    let mut pitch_ids = [0u16; 88];
    let mut vel_ids = [0u16; 8];
    let mut dur_ids = Vec::new();

    let (mut pad_id, mut bos_id, mut eos_id, mut mask_id) = (0, 0, 0, 0);
    let (mut task_cont_id, mut task_fim_id) = (0, 0);
    let (mut fim_pre_id, mut fim_suf_id, mut fim_mid_id, mut eom_id) = (0, 0, 0, 0);
    let (mut bar_id, mut chord_n_id) = (0, 0);

    for (idx, tok_str) in raw.harmonia.tokens.iter().enumerate() {
        let id = idx as u16;
        assert!(
            h_str_to_id.insert(tok_str.clone(), id).is_none(),
            "duplicate harmonia token {tok_str}"
        );
        let parsed = match tok_str.as_str() {
            "PAD" => {
                pad_id = id;
                HarmoniaToken::Pad
            }
            "BOS" => {
                bos_id = id;
                HarmoniaToken::Bos
            }
            "EOS" => {
                eos_id = id;
                HarmoniaToken::Eos
            }
            "MASK" => {
                mask_id = id;
                HarmoniaToken::Mask
            }
            "TASK_CONT" => {
                task_cont_id = id;
                HarmoniaToken::TaskCont
            }
            "TASK_FIM" => {
                task_fim_id = id;
                HarmoniaToken::TaskFim
            }
            "FIM_PRE" => {
                fim_pre_id = id;
                HarmoniaToken::FimPre
            }
            "FIM_SUF" => {
                fim_suf_id = id;
                HarmoniaToken::FimSuf
            }
            "FIM_MID" => {
                fim_mid_id = id;
                HarmoniaToken::FimMid
            }
            "EOM" => {
                eom_id = id;
                HarmoniaToken::Eom
            }
            "Chord_N" => {
                chord_n_id = id;
                HarmoniaToken::ChordNone
            }
            "Bar" => {
                bar_id = id;
                HarmoniaToken::Bar
            }
            s if s.starts_with("Key_") => {
                let rest = &s[4..];
                let (pc, mode) = rest.split_once(':').expect("Key_ format");
                let root = pc_index(&pc_map, pc);
                let is_minor = mode == "min";
                key_ids[root as usize][usize::from(is_minor)] = id;
                HarmoniaToken::Key { root, is_minor }
            }
            s if s.starts_with("Density_") => {
                let d: u8 = s[8..].parse().expect("Density");
                density_ids[(d - 1) as usize] = id;
                HarmoniaToken::Density(d)
            }
            s if s.starts_with("TimeSig_") => {
                let ts = TimeSig::from_str(&s[8..]).expect("TimeSig");
                timesig_ids[ts.index()] = id;
                HarmoniaToken::TimeSig(ts)
            }
            s if s.starts_with("Tempo_") => {
                let bpm: u16 = s[6..].parse().expect("Tempo");
                tempo_ids.push((bpm, id));
                HarmoniaToken::Tempo(bpm)
            }
            s if s.starts_with("Chord_") => {
                let rest = &s[6..];
                let (pc, q_str) = rest.split_once(':').expect("Chord_ format");
                let root = pc_index(&pc_map, pc);
                let quality = ChordQuality::from_str(q_str).expect("Chord quality");
                chord_ids[root as usize][quality.index()] = id;
                HarmoniaToken::Chord { root, quality }
            }
            s if s.starts_with("Pos_") => {
                let p: u8 = s[4..].parse().expect("Pos");
                pos_ids[p as usize] = id;
                HarmoniaToken::Pos(p)
            }
            s if s.starts_with("Pitch_") => {
                let p: u8 = s[6..].parse().expect("Pitch");
                pitch_ids[(p - raw.harmonia.pitch_min) as usize] = id;
                HarmoniaToken::Pitch(p)
            }
            s if s.starts_with("Vel_") => {
                let v: u8 = s[4..].parse().expect("Vel");
                vel_ids[v as usize] = id;
                HarmoniaToken::Vel(v)
            }
            s if s.starts_with("Dur_") => {
                let ticks = parse_dur_ticks(&s[4..]);
                dur_ids.push((ticks, id));
                HarmoniaToken::Dur(ticks)
            }
            other => panic!("unrecognized Harmonia token {other}"),
        };
        h_id_to_tok.push(parsed);
    }

    let harmonia = HarmoniaVocab {
        beat_res: raw.harmonia.beat_res,
        max_context: raw.harmonia.max_context,
        pitch_min: raw.harmonia.pitch_min,
        pitch_max: raw.harmonia.pitch_max,
        velocity_bins: raw.harmonia.velocity_bins,
        velocity_centers: raw.harmonia.velocity_centers,
        tempo_bins: raw.tempo_bins.clone(),
        duration_ticks: raw.harmonia.duration_ticks,
        id_to_str: raw.harmonia.tokens,
        str_to_id: h_str_to_id,
        id_to_tok: h_id_to_tok,
        pad_id,
        bos_id,
        eos_id,
        mask_id,
        task_cont_id,
        task_fim_id,
        fim_pre_id,
        fim_suf_id,
        fim_mid_id,
        eom_id,
        bar_id,
        chord_n_id,
        key_ids,
        density_ids,
        timesig_ids,
        tempo_ids,
        chord_ids,
        pos_ids,
        pitch_ids,
        vel_ids,
        dur_ids,
    };

    // Build Groove
    let mut style_map = HashMap::new();
    for (i, st) in raw.groove.styles.iter().enumerate() {
        style_map.insert(st.clone(), i as u8);
    }
    let mut roland_to_gm = [None; 128];
    let mut gm_drum_pitches = [0u8; 9];
    for (idx, dc) in raw.groove.drum_classes.iter().enumerate() {
        gm_drum_pitches[idx] = dc.gm_pitch;
        for &rp in &dc.roland_pitches {
            roland_to_gm[rp as usize] = Some(dc.gm_pitch);
        }
    }

    let mut g_str_to_id = HashMap::with_capacity(raw.groove.tokens.len());
    let mut g_id_to_tok = Vec::with_capacity(raw.groove.tokens.len());
    let (mut g_pad, mut g_bos, mut g_eos, mut g_mask) = (0, 0, 0, 0);
    let (mut g_beat, mut g_fill, mut g_bar, mut g_bar_fill) = (0, 0, 0, 0);
    let mut bars_ids = [0u16; 16];
    let mut g_timesig_ids = [0u16; 3];
    let mut style_ids = vec![0u16; raw.groove.styles.len()];
    let mut g_tempo_ids = Vec::new();
    let mut g_pos_ids = [0u16; 96];
    let mut drum_ids = [0u16; 9];
    let mut g_vel_ids = [0u16; 16];

    for (idx, tok_str) in raw.groove.tokens.iter().enumerate() {
        let id = idx as u16;
        assert!(
            g_str_to_id.insert(tok_str.clone(), id).is_none(),
            "duplicate groove token {tok_str}"
        );
        let parsed = match tok_str.as_str() {
            "PAD" => {
                g_pad = id;
                GrooveToken::Pad
            }
            "BOS" => {
                g_bos = id;
                GrooveToken::Bos
            }
            "EOS" => {
                g_eos = id;
                GrooveToken::Eos
            }
            "MASK" => {
                g_mask = id;
                GrooveToken::Mask
            }
            "BEAT" => {
                g_beat = id;
                GrooveToken::Beat
            }
            "FILL" => {
                g_fill = id;
                GrooveToken::Fill
            }
            "Bar" => {
                g_bar = id;
                GrooveToken::Bar
            }
            "Bar_FILL" => {
                g_bar_fill = id;
                GrooveToken::BarFill
            }
            s if s.starts_with("Bars_") => {
                let n: u8 = s[5..].parse().expect("Bars_");
                bars_ids[(n - 1) as usize] = id;
                GrooveToken::Bars(n)
            }
            s if s.starts_with("TimeSig_") => {
                let ts = TimeSig::from_str(&s[8..]).expect("TimeSig");
                g_timesig_ids[ts.index()] = id;
                GrooveToken::TimeSig(ts)
            }
            s if s.starts_with("Style_") => {
                let idx_s = *style_map.get(&s[6..]).expect("Style_");
                style_ids[idx_s as usize] = id;
                GrooveToken::Style(idx_s)
            }
            s if s.starts_with("Tempo_") => {
                let bpm: u16 = s[6..].parse().expect("Tempo");
                g_tempo_ids.push((bpm, id));
                GrooveToken::Tempo(bpm)
            }
            s if s.starts_with("Pos_") => {
                let p: u8 = s[4..].parse().expect("Pos");
                g_pos_ids[p as usize] = id;
                GrooveToken::Pos(p)
            }
            s if s.starts_with("Drum_") => {
                let gm: u8 = s[5..].parse().expect("Drum");
                let pos = gm_drum_pitches
                    .iter()
                    .position(|&p| p == gm)
                    .expect("known GM drum");
                drum_ids[pos] = id;
                GrooveToken::Drum(gm)
            }
            s if s.starts_with("Vel_") => {
                let v: u8 = s[4..].parse().expect("Vel");
                g_vel_ids[v as usize] = id;
                GrooveToken::Vel(v)
            }
            other => panic!("unrecognized Groove token {other}"),
        };
        g_id_to_tok.push(parsed);
    }

    let groove = GrooveVocab {
        beat_res: raw.groove.beat_res,
        max_context: raw.groove.max_context,
        velocity_bins: raw.groove.velocity_bins,
        velocity_centers: raw.groove.velocity_centers,
        tempo_bins: raw.tempo_bins,
        styles: raw.groove.styles,
        gm_drum_pitches,
        roland_to_gm,
        id_to_str: raw.groove.tokens,
        str_to_id: g_str_to_id,
        id_to_tok: g_id_to_tok,
        pad_id: g_pad,
        bos_id: g_bos,
        eos_id: g_eos,
        mask_id: g_mask,
        beat_id: g_beat,
        fill_id: g_fill,
        bar_id: g_bar,
        bar_fill_id: g_bar_fill,
        bars_ids,
        timesig_ids: g_timesig_ids,
        style_ids,
        tempo_ids: g_tempo_ids,
        pos_ids: g_pos_ids,
        drum_ids,
        vel_ids: g_vel_ids,
    };

    assert_eq!(raw.chord_qualities.len(), 7);

    VocabBundle {
        schema_version: raw.schema_version,
        locked: raw.locked,
        pitch_classes: raw.pitch_classes,
        harmonia,
        groove,
    }
}
