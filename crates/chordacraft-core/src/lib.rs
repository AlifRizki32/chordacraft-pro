pub mod chord;
pub mod codec;
pub mod grammar;
pub mod groove_grammar;
pub mod midi;
pub mod ngram;
pub mod sampler;
pub mod vocab;

#[cfg(feature = "python")]
pub mod python;
#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(test)]
mod tests {
    use crate::codec::{
        decode_groove, decode_harmonia, encode_groove, encode_harmonia,
        max_safe_transposition_range, transpose_harmonia_tokens, ChordEvent, CodecError, DrumBar,
        DrumHit, DrumPiece, GrooveHeader, HarmoniaHeader, OutOfRangePolicy, PianoBar, PianoNote,
        PianoPiece, TaskMode,
    };
    use crate::grammar::{DecodePhase, GrammarConfig, GrammarEngine};
    use crate::midi::{
        humanize_piano_notes, midi_bytes_to_piano_piece, piano_piece_to_humanized_midi_bytes,
        piano_piece_to_midi_bytes, project_to_multitrack_midi,
    };
    use crate::ngram::{check_memorization, extract_4bar_ngram_hashes};
    use crate::sampler::{Sampler, SamplerConfig};
    use crate::vocab::{vocab, ChordQuality, HarmoniaToken, TimeSig};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use std::collections::{HashMap, HashSet};

    fn sample_piano_piece() -> PianoPiece {
        PianoPiece {
            header: HarmoniaHeader {
                task: TaskMode::Continue,
                key_root: 9, // A:min
                key_is_minor: true,
                density: 2,
                time_sig_str: "4/4".to_string(),
                tempo_bpm: 98,
            },
            bars: vec![
                PianoBar {
                    chords: vec![
                        ChordEvent {
                            pos: 0,
                            root: Some(9),
                            quality: Some("min".to_string()),
                        },
                        ChordEvent {
                            pos: 24,
                            root: Some(7),
                            quality: Some("maj".to_string()),
                        },
                    ],
                    notes: vec![
                        PianoNote {
                            pos: 0,
                            pitch: 45, // A2
                            velocity: 72,
                            duration_ticks: 24,
                        },
                        PianoNote {
                            pos: 12,
                            pitch: 60, // C4
                            velocity: 88,
                            duration_ticks: 12,
                        },
                        PianoNote {
                            pos: 24,
                            pitch: 55, // G3
                            velocity: 72,
                            duration_ticks: 24,
                        },
                    ],
                },
                PianoBar {
                    chords: vec![ChordEvent {
                        pos: 0,
                        root: None, // Chord_N
                        quality: None,
                    }],
                    notes: vec![PianoNote {
                        pos: 0,
                        pitch: 41, // F2
                        velocity: 72,
                        duration_ticks: 48,
                    }],
                },
            ],
            fim_prefix_bars: Vec::new(),
            fim_suffix_bars: Vec::new(),
        }
    }

    #[test]
    fn test_vocab_integrity_and_roland_mapping() {
        let vb = vocab();
        assert!(vb.locked);
        assert_eq!(vb.harmonia.len(), 383);
        assert_eq!(vb.groove.len(), 196);

        let h_unique: HashSet<&str> = vb.harmonia.id_to_str.iter().map(|s| s.as_str()).collect();
        let g_unique: HashSet<&str> = vb.groove.id_to_str.iter().map(|s| s.as_str()).collect();
        assert_eq!(h_unique.len(), 383);
        assert_eq!(g_unique.len(), 196);

        // All 22 Roland TD-11 pitches map deterministically to the 9 GM canonical pitches
        let roland_pitches = [
            36, 38, 37, 40, 42, 22, 44, 46, 26, 48, 50, 45, 47, 43, 58, 49, 55, 57, 52, 51, 53, 59,
        ];
        for p in roland_pitches {
            assert!(
                vb.groove.map_roland_pitch(p).is_some(),
                "Roland pitch {p} must map to a canonical GM drum class"
            );
        }
        assert_eq!(vb.groove.map_roland_pitch(37), Some(38)); // cross-stick -> snare
        assert_eq!(vb.groove.map_roland_pitch(22), Some(42)); // hihat edge -> closed HH
        assert_eq!(vb.groove.map_roland_pitch(53), Some(51)); // ride bell -> ride
    }

    #[test]
    fn test_simultaneous_transposition_pitch_key_chord() {
        let hv = &vocab().harmonia;
        let piece = sample_piano_piece();
        let tokens = encode_harmonia(&piece);

        // Transpose +3 semitones:
        // Key_A:min (9) -> Key_C:min (0)
        // Chord_A:min (9) -> Chord_C:min (0), Chord_G:maj (7) -> Chord_A#:maj (10), Chord_N -> Chord_N
        // Pitches 45, 60, 55, 41 -> 48, 63, 58, 44
        let shifted =
            transpose_harmonia_tokens(&tokens, 3, OutOfRangePolicy::Reject).expect("shift +3");
        let decoded = decode_harmonia(&shifted).expect("decode shifted");

        assert_eq!(decoded.header.key_root, 0);
        assert!(decoded.header.key_is_minor);
        assert_eq!(decoded.bars[0].chords[0].root, Some(0));
        assert_eq!(decoded.bars[0].chords[0].quality.as_deref(), Some("min"));
        assert_eq!(decoded.bars[0].chords[1].root, Some(10));
        assert_eq!(decoded.bars[0].chords[1].quality.as_deref(), Some("maj"));
        assert_eq!(decoded.bars[1].chords[0].root, None);
        assert_eq!(decoded.bars[1].chords[0].quality, None);

        let pitches: Vec<u8> = decoded.bars[0].notes.iter().map(|n| n.pitch).collect();
        assert_eq!(pitches, vec![48, 63, 58]);
        assert_eq!(decoded.bars[1].notes[0].pitch, 44);

        // Relative pitch-class invariance against Key root
        for (orig_n, sh_n) in piece.bars[0].notes.iter().zip(decoded.bars[0].notes.iter()) {
            let rel_orig = (i16::from(orig_n.pitch) - i16::from(piece.header.key_root)).rem_euclid(12);
            let rel_sh = (i16::from(sh_n.pitch) - i16::from(decoded.header.key_root)).rem_euclid(12);
            assert_eq!(rel_orig, rel_sh);
        }

        // Exhaustive round-trip over all 24 keys, 84 chords, and shifts -5..=+5
        for shift in -5i8..=5i8 {
            for is_minor in [false, true] {
                for key_root in 0u8..12u8 {
                    let test_seq = vec![
                        hv.bos_id,
                        hv.task_cont_id,
                        hv.key_id(key_root, is_minor),
                        hv.density_id(2),
                        hv.timesig_id(TimeSig::FourFour),
                        hv.tempo_id(120),
                        hv.bar_id,
                        hv.chord_id(key_root, ChordQuality::Maj7),
                        hv.pos_id(0).unwrap(),
                        hv.pitch_id(60).unwrap(),
                        hv.vel_id(4),
                        hv.dur_id_for_ticks(12),
                        hv.chord_n_id,
                        hv.eos_id,
                    ];
                    let up = transpose_harmonia_tokens(&test_seq, shift, OutOfRangePolicy::Reject)
                        .unwrap();
                    let back = transpose_harmonia_tokens(&up, -shift, OutOfRangePolicy::Reject)
                        .unwrap();
                    assert_eq!(test_seq, back, "round-trip failed for shift={shift}");
                }
            }
        }
    }

    #[test]
    fn test_transposition_out_of_range_and_bounds() {
        let hv = &vocab().harmonia;
        let low_seq = vec![
            hv.bos_id,
            hv.task_cont_id,
            hv.key_id(0, false),
            hv.bar_id,
            hv.pos_id(0).unwrap(),
            hv.pitch_id(21).unwrap(),
            hv.vel_id(4),
            hv.dur_id_for_ticks(12),
            hv.eos_id,
        ];
        assert_eq!(
            transpose_harmonia_tokens(&low_seq, -1, OutOfRangePolicy::Reject),
            Err(CodecError::PitchOutOfRange {
                pitch: 21,
                semitones: -1
            })
        );
        let folded = transpose_harmonia_tokens(&low_seq, -1, OutOfRangePolicy::OctaveFold)
            .expect("octave fold");
        assert_eq!(hv.parse(folded[5]), Some(HarmoniaToken::Pitch(32)));
        assert_eq!(max_safe_transposition_range(&low_seq), (0, 5));

        let high_seq = vec![
            hv.bos_id,
            hv.bar_id,
            hv.pos_id(0).unwrap(),
            hv.pitch_id(108).unwrap(),
            hv.vel_id(4),
            hv.dur_id_for_ticks(12),
            hv.eos_id,
        ];
        assert!(matches!(
            transpose_harmonia_tokens(&high_seq, 1, OutOfRangePolicy::Reject),
            Err(CodecError::PitchOutOfRange { pitch: 108, semitones: 1 })
        ));
        assert_eq!(max_safe_transposition_range(&high_seq), (-5, 0));
    }

    #[test]
    fn test_harmonia_fim_and_groove_roundtrip() {
        let mut fim_piece = sample_piano_piece();
        fim_piece.header.task = TaskMode::Fim;
        fim_piece.fim_prefix_bars = vec![fim_piece.bars[0].clone()];
        fim_piece.fim_suffix_bars = vec![fim_piece.bars[1].clone()];

        let toks = encode_harmonia(&fim_piece);
        let dec = decode_harmonia(&toks).expect("decode FIM");
        assert_eq!(dec.header.task, TaskMode::Fim);
        assert_eq!(dec.fim_prefix_bars.len(), 1);
        assert_eq!(dec.fim_suffix_bars.len(), 1);
        assert_eq!(dec.bars.len(), 2);

        let drum = DrumPiece {
            header: GrooveHeader {
                style_idx: 1, // funk
                tempo_bpm: 104,
                time_sig_str: "4/4".to_string(),
                is_fill_mode: false,
                bars_count: 2,
            },
            bars: vec![
                DrumBar {
                    is_fill: false,
                    hits: vec![
                        DrumHit { pos: 0, gm_pitch: 36, velocity: 100 },
                        DrumHit { pos: 0, gm_pitch: 42, velocity: 76 },
                        DrumHit { pos: 13, gm_pitch: 37, velocity: 44 }, // cross-stick -> 38
                    ],
                },
                DrumBar {
                    is_fill: true,
                    hits: vec![
                        DrumHit { pos: 48, gm_pitch: 49, velocity: 116 },
                    ],
                },
            ],
        };
        let gtoks = encode_groove(&drum);
        let gdec = decode_groove(&gtoks).expect("decode groove");
        assert_eq!(gdec.bars.len(), 2);
        assert!(!gdec.bars[0].is_fill);
        assert!(gdec.bars[1].is_fill);
        assert_eq!(gdec.bars[0].hits[2].gm_pitch, 38); // Roland 37 -> canonical 38
    }

    #[test]
    fn test_grammar_forced_chords_and_10k_step_fuzz() {
        let hv = &vocab().harmonia;
        let mut chord_plan = HashMap::new();
        let c_maj = hv.chord_id(0, ChordQuality::Maj);
        let g_dom7 = hv.chord_id(7, ChordQuality::Dom7);
        chord_plan.insert((0, 0), c_maj);
        chord_plan.insert((0, 24), g_dom7);

        let cfg = GrammarConfig {
            target_bars: 4,
            is_fim: false,
            time_sig: TimeSig::FourFour,
            chord_plan,
            max_polyphony: 4,
            hand_range: Some((48, 72)),
            scale_lock: Some((0, false, 6.0)),
            chord_guidance_lambda: 0.0,
        };

        let mut engine = GrammarEngine::new(cfg.clone());
        let mut logits = vec![0.0f32; hv.len()];
        engine.apply_mask(&mut logits);
        assert!(logits[hv.bar_id as usize].is_finite());
        engine.advance(hv.bar_id).unwrap();

        // Right after Bar 0, ONLY c_maj must be unmasked
        let mut logits = vec![0.0f32; hv.len()];
        engine.apply_mask(&mut logits);
        let finite: Vec<usize> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if v.is_finite() { Some(i) } else { None })
            .collect();
        assert_eq!(finite, vec![c_maj as usize]);
        engine.advance(c_maj).unwrap();

        // Advance to Pos_24 -> ONLY g_dom7 must be unmasked
        engine.advance(hv.pos_id(24).unwrap()).unwrap();
        let mut logits = vec![0.0f32; hv.len()];
        engine.apply_mask(&mut logits);
        let finite_half: Vec<usize> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if v.is_finite() { Some(i) } else { None })
            .collect();
        assert_eq!(finite_half, vec![g_dom7 as usize]);

        // Fuzz test >= 10,000 generated steps across random configs/seeds
        let mut rng = SmallRng::seed_from_u64(2026);
        let mut total_steps = 0usize;
        let mut seq_idx = 0u64;

        while total_steps < 10_000 {
            seq_idx += 1;
            let is_fim = seq_idx % 3 == 0;
            let ts = match seq_idx % 3 {
                0 => TimeSig::FourFour,
                1 => TimeSig::ThreeFour,
                _ => TimeSig::SixEight,
            };
            let target_bars = ((seq_idx % 4) + 1) as usize;
            let mut plan = HashMap::new();
            plan.insert((0, 0), hv.chord_id((seq_idx % 12) as u8, ChordQuality::Min7));

            let fcfg = GrammarConfig {
                target_bars,
                is_fim,
                time_sig: ts,
                chord_plan: plan,
                max_polyphony: 5,
                hand_range: Some((36, 84)),
                scale_lock: Some(((seq_idx % 12) as u8, seq_idx % 2 == 0, 3.0)),
                chord_guidance_lambda: 0.0,
            };
            let mut eng = GrammarEngine::new(fcfg);
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 1.1,
                top_p: 0.95,
                repetition_penalty: 1.02,
                seed: seq_idx,
            });

            let mut generated = vec![
                hv.bos_id,
                if is_fim { hv.task_fim_id } else { hv.task_cont_id },
                hv.key_id(0, false),
                hv.density_id(2),
                hv.timesig_id(ts),
                hv.tempo_id(120),
            ];
            if is_fim {
                generated.push(hv.fim_mid_id);
            }

            let mut recent = Vec::new();
            let mut steps_in_seq = 0usize;
            while eng.phase != DecodePhase::Finished && steps_in_seq < 512 {
                let mut step_logits: Vec<f32> = (0..hv.len())
                    .map(|_| rng.gen_range(-2.0f32..2.0f32))
                    .collect();
                eng.apply_mask(&mut step_logits);
                let tok = sampler
                    .sample(&mut step_logits, &recent)
                    .expect("grammar must never dead-end");
                eng.advance(tok).expect("sampled token must be legal");
                generated.push(tok);
                recent.push(tok);
                if recent.len() > 32 {
                    recent.remove(0);
                }
                total_steps += 1;
                steps_in_seq += 1;
            }

            // If sequence hit step cap before natural EOS/EOM, check decoded bars <= target_bars;
            // otherwise it must finish cleanly and decode with 0 errors.
            let decoded = decode_harmonia(&generated).expect("fuzz output must decode cleanly");
            assert!(decoded.bars.len() <= target_bars);
            for bar in &decoded.bars {
                for n in &bar.notes {
                    assert!(n.pitch >= 36 && n.pitch <= 84);
                }
            }
        }
        assert!(total_steps >= 10_000);
    }

    #[test]
    fn test_midi_roundtrip_multitrack_and_humanizer() {
        let piece = sample_piano_piece();
        let bytes = piano_piece_to_midi_bytes(&piece);
        let parsed = midi_bytes_to_piano_piece(&bytes).expect("round-trip MIDI");
        assert_eq!(parsed.bars.len(), 2);
        assert_eq!(parsed.bars[0].notes.len(), 3);
        assert_eq!(parsed.bars[0].notes[0].pitch, 45);
        assert_eq!(parsed.bars[1].notes[0].pitch, 41);

        let drum = DrumPiece {
            header: GrooveHeader {
                style_idx: 0,
                tempo_bpm: 98,
                time_sig_str: "4/4".to_string(),
                is_fill_mode: false,
                bars_count: 1,
            },
            bars: vec![DrumBar {
                is_fill: false,
                hits: vec![DrumHit {
                    pos: 0,
                    gm_pitch: 36,
                    velocity: 100,
                }],
            }],
        };
        let multi = project_to_multitrack_midi(Some(&piece), Some(&drum));
        assert!(multi.starts_with(b"MThd"));

        let humanized = humanize_piano_notes(&piece, 7, 10.0);
        assert_eq!(humanized.len(), 4);
        assert!(humanized[0].onset_ms <= 10.0);
    }

    #[test]
    fn test_4bar_ngram_memorization_filter() {
        let mut piece = sample_piano_piece();
        let b0 = piece.bars[0].clone();
        let b1 = piece.bars[1].clone();
        piece.bars = vec![b0.clone(), b1.clone(), b0.clone(), b1.clone(), b0];
        let toks = encode_harmonia(&piece);
        let hashes = extract_4bar_ngram_hashes(&toks);
        assert_eq!(hashes.len(), 2);

        let index: HashSet<u64> = hashes.into_iter().collect();
        assert!(check_memorization(&toks, &index));

        let mut other = sample_piano_piece();
        other.bars = vec![other.bars[1].clone(); 4];
        let other_toks = encode_harmonia(&other);
        assert!(!check_memorization(&other_toks, &index));
    }

    #[test]
    fn test_200_golden_vectors_parity() {
        #[derive(serde::Deserialize)]
        struct HarmoniaGolden {
            piece: PianoPiece,
            tokens: Vec<u16>,
            shift: i8,
            transposed_tokens: Vec<u16>,
            ngram_4bar_hashes: Vec<u64>,
        }
        #[derive(serde::Deserialize)]
        struct GrooveGolden {
            piece: DrumPiece,
            tokens: Vec<u16>,
        }
        #[derive(serde::Deserialize)]
        struct GoldenFile {
            harmonia: Vec<HarmoniaGolden>,
            groove: Vec<GrooveGolden>,
        }

        let golden_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../shared/golden/golden_vectors.json");
        assert!(
            golden_path.exists(),
            "missing golden vectors at {}",
            golden_path.display()
        );
        let raw = std::fs::read_to_string(&golden_path).expect("read golden_vectors.json");
        let golden: GoldenFile = serde_json::from_str(&raw).expect("parse golden_vectors.json");
        assert_eq!(golden.harmonia.len() + golden.groove.len(), 200);

        for (idx, hv) in golden.harmonia.iter().enumerate() {
            let enc = encode_harmonia(&hv.piece);
            assert_eq!(enc, hv.tokens, "harmonia encode mismatch at idx {idx}");
            let tr = transpose_harmonia_tokens(&enc, hv.shift, OutOfRangePolicy::Reject)
                .expect("golden transpose");
            assert_eq!(
                tr, hv.transposed_tokens,
                "harmonia transpose mismatch at idx {idx}"
            );
            let hashes = extract_4bar_ngram_hashes(&enc);
            assert_eq!(
                hashes, hv.ngram_4bar_hashes,
                "harmonia 4-bar hash mismatch at idx {idx}"
            );
        }

        for (idx, gv) in golden.groove.iter().enumerate() {
            let enc = encode_groove(&gv.piece);
            assert_eq!(enc, gv.tokens, "groove encode mismatch at idx {idx}");
        }
    }

    #[test]
    fn test_chord_guidance_prefix_sync_and_humanized_midi() {
        let hv = &vocab().harmonia;
        let cfg = GrammarConfig {
            target_bars: 4,
            is_fim: false,
            time_sig: TimeSig::FourFour,
            chord_plan: HashMap::new(),
            max_polyphony: 8,
            hand_range: None,
            scale_lock: None,
            chord_guidance_lambda: 2.0,
        };
        let mut eng = GrammarEngine::new(cfg);
        let prefix = vec![
            hv.bos_id,
            hv.task_cont_id,
            hv.key_id(0, false),
            hv.density_id(2),
            hv.timesig_id(TimeSig::FourFour),
            hv.tempo_id(120),
            hv.bar_id,
            hv.chord_id(0, ChordQuality::Maj),
            hv.pos_id(0).unwrap(),
        ];
        let bars = eng.sync_from_prefix(&prefix);
        assert_eq!(bars, 1);
        assert_eq!(eng.active_chord, Some((0, ChordQuality::Maj)));

        let mut logits = vec![0.0f32; hv.len()];
        eng.apply_mask(&mut logits);
        let c4 = logits[hv.pitch_id(60).unwrap() as usize];
        let f_sharp4 = logits[hv.pitch_id(66).unwrap() as usize];
        assert!((c4 - 0.0).abs() < 1e-6);
        assert!((f_sharp4 + 2.0).abs() < 1e-6);

        // Verify TimeSig_6/8 sync and final-bar log_add_exp(Bar, stop_id) marginalization
        let mut ts_eng = GrammarEngine::new(GrammarConfig {
            target_bars: 1,
            is_fim: false,
            time_sig: TimeSig::FourFour,
            ..Default::default()
        });
        let prefix_68 = vec![
            hv.bos_id,
            hv.task_cont_id,
            hv.key_id(0, false),
            hv.density_id(1),
            hv.timesig_id(TimeSig::SixEight),
            hv.tempo_id(120),
            hv.bar_id,
            hv.pos_id(0).unwrap(),
            hv.pitch_id(60).unwrap(),
            hv.vel_id(4),
            hv.dur_id_for_ticks(12),
        ];
        assert_eq!(ts_eng.sync_from_prefix(&prefix_68), 1);
        assert_eq!(ts_eng.config.time_sig, TimeSig::SixEight);

        let mut end_logits = vec![-10.0f32; hv.len()];
        end_logits[hv.bar_id as usize] = 4.0;
        end_logits[hv.eos_id as usize] = -2.0;
        ts_eng.apply_mask(&mut end_logits);
        // P(EOS) must absorb Bar's mass via log_add_exp(4.0, -2.0) > 4.0
        assert!(end_logits[hv.eos_id as usize] > 4.0);
        // 6/8 has 36 positions (0..35), so Pos_36 must remain masked out (-inf)
        assert!(end_logits[hv.pos_id(36).unwrap() as usize].is_infinite());

        let piece = sample_piano_piece();
        let h_bytes = piano_piece_to_humanized_midi_bytes(&piece, 99, 8.0);
        assert!(h_bytes.starts_with(b"MThd"));
        let reparsed = midi_bytes_to_piano_piece(&h_bytes).expect("reparse humanized SMF");
        assert_eq!(reparsed.bars.len(), 2);
    }

    #[test]
    fn test_chord_detector_groove_grammar_and_humanized_multitrack() {
        use crate::chord::{detect_chord, detect_chord_token};
        use crate::groove_grammar::{GrooveGrammarConfig, GrooveGrammarEngine, GroovePhase};
        use crate::midi::project_to_humanized_multitrack_midi;

        assert_eq!(detect_chord(&[48, 60, 64, 67], &[]), Some((0, ChordQuality::Maj)));
        assert_eq!(detect_chord(&[45, 60, 64, 69], &[]), Some((9, ChordQuality::Min)));
        assert_eq!(detect_chord_token(&[43, 59, 62, 65], &[]), Some("Chord_G:7".to_string()));
        assert_eq!(detect_chord_token(&[41, 60, 64, 69], &[]), Some("Chord_F:maj7".to_string()));

        // Groove grammar fuzz test (>= 5,000 steps) + Bar_FILL placement + decode_groove verification
        let gv = &vocab().groove;
        let mut rng = SmallRng::seed_from_u64(31337);
        let mut total_steps = 0usize;
        let mut seq_idx = 0u64;
        while total_steps < 5_000 {
            seq_idx += 1;
            let ts = if seq_idx % 2 == 0 {
                TimeSig::FourFour
            } else {
                TimeSig::ThreeFour
            };
            let target_bars = ((seq_idx % 4) + 2) as usize;
            let fill_bar = Some(target_bars - 1);
            let mut geng = GrooveGrammarEngine::new(GrooveGrammarConfig {
                target_bars,
                fill_bar,
                time_sig: ts,
                max_hits_per_pos: 4,
            });
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 1.0,
                top_p: 0.95,
                repetition_penalty: 1.0,
                seed: seq_idx,
            });
            let mut toks = vec![
                gv.bos_id,
                gv.style_ids[0],
                gv.tempo_id(110),
                gv.timesig_id(ts),
                gv.fill_id,
                gv.bars_ids[target_bars - 1],
            ];
            let mut steps = 0usize;
            while geng.phase != GroovePhase::Finished && steps < 384 {
                let mut logits: Vec<f32> = (0..gv.len()).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
                geng.apply_mask(&mut logits);
                let tok = sampler.sample(&mut logits, &[]).expect("groove legal token");
                geng.advance(tok).expect("groove legal advance");
                toks.push(tok);
                steps += 1;
                total_steps += 1;
            }
            if geng.phase == GroovePhase::Finished {
                let dec = decode_groove(&toks).expect("decode generated groove");
                assert_eq!(dec.bars.len(), target_bars);
                assert!(dec.bars[target_bars - 1].is_fill);
            }
        }
        assert!(total_steps >= 5_000);

        let piece = sample_piano_piece();
        let drums = DrumPiece {
            header: GrooveHeader {
                style_idx: 0,
                tempo_bpm: 110,
                time_sig_str: "4/4".to_string(),
                is_fill_mode: true,
                bars_count: 2,
            },
            bars: vec![
                DrumBar {
                    is_fill: false,
                    hits: vec![DrumHit { pos: 0, gm_pitch: 36, velocity: 100 }],
                },
                DrumBar {
                    is_fill: true,
                    hits: vec![DrumHit { pos: 48, gm_pitch: 38, velocity: 112 }],
                },
            ],
        };
        let multi_h = project_to_humanized_multitrack_midi(Some(&piece), Some(&drums), 123, 8.0);
        assert!(multi_h.starts_with(b"MThd"));
        assert!(multi_h.len() > 60);
    }
}
