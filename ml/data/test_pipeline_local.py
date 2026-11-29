"""Local deterministic unit tests for ml/data/ pipeline + Rust PyO3 bindings."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path

import chordacraft_core
import mido
import pandas as pd

from ml.data.chord_annotator import annotate_bars_chords, detect_global_key
from ml.data.filter_pdmx import parse_and_filter_musicrender, select_pdmx_candidates
from ml.data.groove_map import process_gmd_dataset
from ml.data.split_and_shard import finalize_splits_and_shards


def test_chord_and_key_annotator() -> None:
    # 12 bars: Bar 0 = C:maj whole bar (smoothing should emit 1 chord),
    # Bar 1 = A:min first half + G:7 second half, Bar 2 = empty (Chord_N)
    notes = [
        # Bar 0: C2 bass + E4 G4 C5 throughout [0..48)
        (0, 36, 48), (0, 64, 48), (0, 67, 48), (0, 72, 48),
        # Bar 1 first half [48..72): A:min
        (48, 45, 24), (48, 60, 24), (48, 64, 24), (48, 69, 24),
        # Bar 1 second half [72..96): G:7
        (72, 43, 24), (72, 59, 24), (72, 62, 24), (72, 65, 24),
    ]
    chords = annotate_bars_chords(notes, num_bars=3, pos_per_bar=48, time_sig_str="4/4")
    assert len(chords[0]) == 1 and chords[0][0] == {"pos": 0, "root": 0, "quality": "maj"}, chords[0]
    assert len(chords[1]) == 2, chords[1]
    assert chords[1][0] == {"pos": 0, "root": 9, "quality": "min"}, chords[1]
    assert chords[1][1] == {"pos": 24, "root": 7, "quality": "7"}, chords[1]
    assert chords[2][0] == {"pos": 0, "root": None, "quality": None}, chords[2]

    root, is_minor, corr, _ = detect_global_key(notes)
    assert (root, is_minor) == (0, False) and corr > 0.5, (root, is_minor, corr)


def _make_musicrender_bytes(n_bars: int = 8, pitch_base: int = 60, program: int = 0) -> bytes:
    res = 480
    notes = []
    for b in range(n_bars):
        t0 = b * 4 * res
        notes.append({"time": t0, "pitch": pitch_base - 12, "duration": 960, "velocity": 72})
        notes.append({"time": t0, "pitch": pitch_base, "duration": 480, "velocity": 80})
        notes.append({"time": t0 + 480, "pitch": pitch_base + 4, "duration": 480, "velocity": 80})
        notes.append({"time": t0 + 960, "pitch": pitch_base + 7, "duration": 960, "velocity": 80})
    doc = {
        "resolution": res,
        "tempos": [{"time": 0, "qpm": 112.0}],
        "time_signatures": [{"time": 0, "numerator": 4, "denominator": 4}],
        "key_signatures": [{"time": 0, "root": 0, "mode": "major"}],
        "tracks": [{"program": program, "is_drum": False, "notes": notes}],
    }
    return json.dumps(doc).encode("utf-8")


def test_filter_split_shard_and_gmd() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Build synthetic PDMX.csv + subset_paths.tar.gz (tests blocklist, conflict, dedup, group split)
        rows = []
        for idx in range(20):
            rows.append(
                {
                    "path": f"./data/0/00/Piece_{idx}.json",
                    "n_tracks": 1,
                    "song_length.bars": 8,
                    "rating": 4.5,
                    "license_conflict": False,
                    "subset:no_license_conflict": True,
                    "subset:rated_deduplicated": True,
                    "subset:deduplicated": True,
                    "title": f"Sonata No {idx}",
                    "song_name": f"Sonata No {idx}",
                    "subtitle": "",
                    "artist_name": "W. A. Mozart",
                    "composer_name": "W. A. Mozart",
                    "tags": "classical,piano",
                }
            )
        # Blocked post-1960 row + license conflict row
        rows.append({**rows[0], "path": "./data/0/00/Blocked.json", "title": "Bohemian Rhapsody", "song_name": "Bohemian Rhapsody"})
        rows.append({**rows[0], "path": "./data/0/00/Conflict.json", "subset:no_license_conflict": False, "license_conflict": True})

        csv_path = tmp_dir / "PDMX.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        subset_tar = tmp_dir / "subset_paths.tar.gz"
        with tarfile.open(subset_tar, "w:gz") as tf:
            for name, content in [
                ("subset_paths/no_license_conflict.txt", "\n".join(f"./data/0/00/Piece_{i}.json" for i in range(20)) + "\n./data/0/00/Blocked.json\n"),
                ("subset_paths/rated_deduplicated.txt", "\n".join(f"./data/0/00/Piece_{i}.json" for i in range(20)) + "\n"),
                ("subset_paths/deduplicated.txt", "\n".join(f"./data/0/00/Piece_{i}.json" for i in range(20)) + "\n"),
            ]:
                b = content.encode("utf-8")
                ti = tarfile.TarInfo(name)
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))

        candidates, funnel = select_pdmx_candidates(csv_path, subset_tar)
        assert len(candidates) == 20, (len(candidates), funnel)

        # Parse JSON + reject out-of-range pitch
        ok, reason, rec = parse_and_filter_musicrender(
            "data/0/00/Piece_0.json", _make_musicrender_bytes(8, 60, 0), candidates["data/0/00/Piece_0.json"]
        )
        assert ok and rec is not None, reason
        bad_ok, bad_reason, _ = parse_and_filter_musicrender(
            "data/0/00/Bad.json", _make_musicrender_bytes(8, 120, 0), candidates["data/0/00/Piece_0.json"]
        )
        assert not bad_ok and bad_reason == "pitch_out_of_piano_range", bad_reason

        records = []
        for idx in range(20):
            rel = f"data/0/00/Piece_{idx}.json"
            ok_i, _, r_i = parse_and_filter_musicrender(
                rel, _make_musicrender_bytes(8, 60 + (idx % 5), 0), candidates[rel]
            )
            assert ok_i and r_i is not None
            records.append(r_i)

        # Build synthetic GMD zip with Roland TD-11 pitches (37 cross-stick, 22 edge HH, 53 ride bell)
        gmd_zip = tmp_dir / "gmd.zip"
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(104), time=0))
        tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        for p in (36, 37, 22, 53):
            tr.append(mido.Message("note_on", channel=9, note=p, velocity=95, time=240))
            tr.append(mido.Message("note_off", channel=9, note=p, velocity=0, time=120))
        mid.tracks.append(tr)
        mid_buf = io.BytesIO()
        mid.save(file=mid_buf)

        with zipfile.ZipFile(gmd_zip, "w") as zf:
            info_csv = "drummer,session,id,style,bpm,beat_type,time_signature,midi_filename,audio_filename,duration,split\n"
            for sp in ("train", "validation", "test"):
                fn = f"drummer1/{sp}.mid"
                info_csv += f"drummer1,s1,{sp},funk/purdie,104,beat,4-4,{fn},a.wav,4.0,{sp}\n"
                zf.writestr(f"groove/{fn}", mid_buf.getvalue())
            zf.writestr("groove/info.csv", info_csv)

        gmd_res = process_gmd_dataset(gmd_zip)
        assert gmd_res["stats"]["clips_kept"] == 3, gmd_res["stats"]

        out_dir = tmp_dir / "out"
        audit_dir = tmp_dir / "audit"
        summary = finalize_splits_and_shards(records, gmd_res, out_dir, audit_dir)
        assert summary["overlap_counts"] == {
            "train_val_groups": 0,
            "train_test_groups": 0,
            "val_test_groups": 0,
            "path_overlap": 0,
        }
        assert (out_dir / "index.parquet").exists()
        assert (out_dir / "split_manifest.json").exists()
        assert (out_dir / "golden_vectors.json").exists()
        assert (audit_dir / "chord_audit_manifest.json").exists()
        assert (audit_dir / "chord_audit_summary.md").exists()


def test_cut_time_mixed_meter_and_piano_dedup() -> None:
    # 1. Cut-time (2, 2) maps cleanly to "4/4"
    res = 480
    notes_22 = [
        {"time": b * 4 * res, "pitch": 60, "duration": 960, "velocity": 75}
        for b in range(8)
    ]
    doc_22 = {
        "resolution": res,
        "tempos": [{"time": 0, "qpm": 100.0}],
        "time_signatures": [{"time": 0, "numerator": 2, "denominator": 2}],
        "key_signatures": [],
        "tracks": [{"program": 0, "is_drum": False, "notes": notes_22}],
    }
    meta_dummy = {
        "group_key": "cut||test",
        "is_rated_dedup": False,
        "rating": 0.0,
        "sampling_weight": 0.5,
        "title": "Cut",
        "composer": "Test",
    }
    ok22, r22, rec22 = parse_and_filter_musicrender("data/0/cut.json", json.dumps(doc_22).encode(), meta_dummy)
    assert ok22 and rec22 is not None and rec22["time_sig_str"] == "4/4" and rec22["num_bars"] == 8, (ok22, r22, rec22)

    # 2. Mixed-meter: 2 bars of 2/4 [0..3840) + 10 bars of 4/4 [3840..23040) -> extracts 10-bar 4/4 span
    notes_mixed = [
        {"time": 0, "pitch": 60, "duration": 480, "velocity": 70},
        {"time": 960, "pitch": 62, "duration": 480, "velocity": 70},
    ] + [
        {"time": 3840 + b * 4 * res, "pitch": 64, "duration": 960, "velocity": 80}
        for b in range(10)
    ]
    doc_mixed = {
        "resolution": res,
        "tempos": [{"time": 0, "qpm": 110.0}],
        "time_signatures": [
            {"time": 0, "numerator": 2, "denominator": 4},
            {"time": 3840, "numerator": 4, "denominator": 4},
        ],
        "key_signatures": [],
        "tracks": [{"program": 0, "is_drum": False, "notes": notes_mixed}],
    }
    okm, rm, recm = parse_and_filter_musicrender("data/0/mix.json", json.dumps(doc_mixed).encode(), meta_dummy)
    assert okm and recm is not None and recm["time_sig_str"] == "4/4" and recm["num_bars"] == 10, (okm, rm, recm)

    # 3. Piano-aware per-group dedup prefers keyboard track over non-keyboard orchestral arrangement
    with tempfile.TemporaryDirectory() as tmp:
        csv_p = Path(tmp) / "PDMX.csv"
        pd.DataFrame([
            {
                "path": "./data/0/orch.json", "n_tracks": 2, "song_length.bars": 16, "rating": 4.9,
                "tracks": "40-41", "license_conflict": False, "subset:no_license_conflict": True,
                "subset:rated_deduplicated": True, "subset:deduplicated": True,
                "title": "Etude Op 10", "song_name": "Etude Op 10", "composer_name": "Chopin", "artist_name": "Chopin", "tags": "",
            },
            {
                "path": "./data/0/piano.json", "n_tracks": 1, "song_length.bars": 16, "rating": 3.0,
                "tracks": "0", "license_conflict": False, "subset:no_license_conflict": True,
                "subset:rated_deduplicated": False, "subset:deduplicated": False,
                "title": "Etude Op 10", "song_name": "Etude Op 10", "composer_name": "Chopin", "artist_name": "Chopin", "tags": "",
            },
        ]).to_csv(csv_p, index=False)
        cands, _ = select_pdmx_candidates(csv_p, None)
        assert list(cands.keys()) == ["data/0/piano.json"], cands


if __name__ == "__main__":
    test_chord_and_key_annotator()
    test_filter_split_shard_and_gmd()
    test_cut_time_mixed_meter_and_piano_dedup()
    print("LOCAL_DATA_PIPELINE_TESTS_OK")
