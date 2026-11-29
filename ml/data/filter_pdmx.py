"""PDMX 6-stage filtering & streaming MusicRender parser (Bab 3.2)."""

from __future__ import annotations

import json
import os
import re
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chordacraft_core
import pandas as pd

from ml.data.chord_annotator import annotate_bars_chords, detect_global_key

# Post-1960 copyrighted modern artists / franchises blocklist (case-insensitive)
POST_1960_BLOCKLIST: tuple[str, ...] = (
    "the beatles", "beatles", "taylor swift", "coldplay", "adele", "ed sheeran",
    "billie eilish", "freddie mercury", "michael jackson", "nirvana", "radiohead",
    "linkin park", "bts", "blackpink", "studio ghibli", "joe hisaishi", "hans zimmer",
    "john williams", "nobuo uematsu", "koji kondo", "toby fox", "undertale",
    "minecraft", "genshin impact", "naruto", "one piece", "attack on titan",
    "evangelion", "disney", "frozen", "star wars", "harry potter",
    "pirates of the caribbean", "lady gaga", "bruno mars", "beyonce", "eminem",
    "kanye west", "drake", "kendrick lamar", "the weeknd", "maroon 5",
    "imagine dragons", "twenty one pilots", "metallica", "pink floyd", "led zeppelin",
    "elton john", "billy joel", "stevie wonder", "ludovico einaudi", "yiruma",
    "max richter", "yann tiersen", "rihanna", "justin bieber", "ariana grande",
    "olivia rodrigo", "sabrina carpenter", "dua lipa", "alan walker", "marshmello",
    "avicii", "daft punk", "queen - bohemian", "bohemian rhapsody",
)


def normalize_rel_path(p: str) -> str:
    s = str(p).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def normalize_group_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).lower().strip()
    if s in ("", "na", "nan", "none", "unknown", "traditional", "anonymous"):
        return ""
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"\b(arr\.?|arranged|transcription|piano solo|easy piano|ver\.?\s*\d*)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def make_group_key(title: Any, song_name: Any, composer: Any, artist: Any, rel_path: str) -> str:
    t = normalize_group_text(song_name) or normalize_group_text(title)
    c = normalize_group_text(composer) or normalize_group_text(artist)
    if not t and not c:
        stem = Path(rel_path).stem.lower()
        return f"__stem__||{stem}"
    return f"{t}||{c}"


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


def _contains_blocklist(row_text: str) -> bool:
    low = row_text.lower()
    return any(kw in low for kw in POST_1960_BLOCKLIST)


def _load_subset_set(tar_path: Path | None, target_suffix: str) -> set[str]:
    if tar_path is None or not tar_path.exists():
        return set()
    out: set[str] = set()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(target_suffix):
                fh = tf.extractfile(member)
                if fh is not None:
                    for line in fh.read().decode("utf-8", errors="ignore").splitlines():
                        line = normalize_rel_path(line)
                        if line:
                            out.add(line)
                break
    return out


def _parse_csv_has_keyboard(tracks_val: Any) -> bool:
    if tracks_val is None or (isinstance(tracks_val, float) and pd.isna(tracks_val)):
        return False
    for tok in re.split(r"[-,\s]+", str(tracks_val).strip()):
        if not tok:
            continue
        try:
            if 0 <= int(tok) <= 7:
                return True
        except ValueError:
            continue
    return False


def select_pdmx_candidates(
    pdmx_csv_path: Path,
    subset_paths_tar: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Applies Stage 1-3 CSV pre-filtering on PDMX.csv & subset_paths.tar.gz with piano-aware group dedup."""
    df = pd.read_csv(pdmx_csv_path, low_memory=False)
    funnel: dict[str, int] = {"total_csv_rows": int(len(df))}

    nlc_paths = _load_subset_set(subset_paths_tar, "no_license_conflict.txt")
    rated_dedup_paths = _load_subset_set(subset_paths_tar, "rated_deduplicated.txt")
    dedup_paths = _load_subset_set(subset_paths_tar, "deduplicated.txt")

    best_by_group: dict[str, tuple[tuple[int, int, int, float], dict[str, Any]]] = {}
    c_no_conflict = 0
    c_post1960_kept = 0
    c_csv_tracks_bars = 0

    for row in df.to_dict(orient="records"):
        rel_path = normalize_rel_path(row.get("path", ""))
        if not rel_path:
            continue

        # Stage 1: License hygiene
        if not _is_truthy(row.get("subset:no_license_conflict")):
            continue
        if _is_truthy(row.get("license_conflict")):
            continue
        if nlc_paths and rel_path not in nlc_paths:
            continue
        c_no_conflict += 1

        meta_blob = " ".join(
            str(row.get(col) or "")
            for col in ("title", "song_name", "subtitle", "artist_name", "composer_name", "tags")
        )
        if _contains_blocklist(meta_blob):
            continue
        c_post1960_kept += 1

        # Stage 3 CSV track/length pre-filter before JSON inspection
        try:
            n_tracks = int(row.get("n_tracks") or 0)
        except (TypeError, ValueError):
            n_tracks = 0
        if n_tracks < 1 or n_tracks > 3:
            continue

        bars_raw = row.get("song_length.bars")
        if bars_raw is not None and not (isinstance(bars_raw, float) and pd.isna(bars_raw)):
            try:
                bars_est = float(bars_raw)
                if bars_est < 6.0 or bars_est > 320.0:
                    continue
            except (TypeError, ValueError):
                pass
        c_csv_tracks_bars += 1

        # Stage 2: Piano-aware per-group deduplication
        is_rated_dedup = _is_truthy(row.get("subset:rated_deduplicated")) or (
            rel_path in rated_dedup_paths
        )
        is_dedup = (
            is_rated_dedup
            or _is_truthy(row.get("subset:deduplicated"))
            or (rel_path in dedup_paths)
        )
        has_keyboard_csv = _parse_csv_has_keyboard(row.get("tracks"))

        try:
            rating = float(row.get("rating") or 0.0)
            if pd.isna(rating):
                rating = 0.0
        except (TypeError, ValueError):
            rating = 0.0

        if is_rated_dedup:
            sampling_weight = round(1.0 + 0.5 * max(0.0, min(5.0, rating)), 4)
        elif is_dedup:
            sampling_weight = 0.75
        else:
            sampling_weight = 0.5

        group_key = make_group_key(
            row.get("title"),
            row.get("song_name"),
            row.get("composer_name"),
            row.get("artist_name"),
            rel_path,
        )
        rank = (int(has_keyboard_csv), int(is_rated_dedup), int(is_dedup), float(rating))
        cand = {
            "path": rel_path,
            "group_key": group_key,
            "is_rated_dedup": bool(is_rated_dedup),
            "is_dedup": bool(is_dedup),
            "rating": float(rating),
            "sampling_weight": float(sampling_weight),
            "title": str(row.get("song_name") or row.get("title") or ""),
            "composer": str(row.get("composer_name") or row.get("artist_name") or ""),
        }
        prev = best_by_group.get(group_key)
        if prev is None or rank > prev[0]:
            best_by_group[group_key] = (rank, cand)

    candidates = {cand["path"]: cand for _, cand in best_by_group.values()}
    funnel["stage1_no_license_conflict"] = c_no_conflict
    funnel["stage1_after_blocklist"] = c_post1960_kept
    funnel["stage3_csv_pre_candidates"] = c_csv_tracks_bars
    funnel["stage2_piano_group_dedup"] = len(candidates)
    return candidates, funnel


_TS_MAP: dict[tuple[int, int], tuple[str, int]] = {
    (4, 4): ("4/4", 48),
    (2, 2): ("4/4", 48),  # Cut-time / alla breve = 4 quarter-note beats per bar
    (3, 4): ("3/4", 36),
    (6, 8): ("6/8", 36),
}


def _extract_best_meter_span(
    ts_list: list[dict[str, Any]],
    valid_tracks: list[dict[str, Any]],
) -> tuple[str, int, int, int | None] | None:
    """Extracts the single contiguous supported-meter span containing the most notes."""
    events: list[tuple[int, tuple[str, int] | None]] = []
    for ts_item in ts_list:
        t = int(ts_item.get("time", 0) or 0)
        key = (int(ts_item.get("numerator", 0)), int(ts_item.get("denominator", 0)))
        mapped = _TS_MAP.get(key)
        events.append((t, mapped))
    events.sort(key=lambda x: x[0])

    # Collapse consecutive entries with identical mapped meter
    spans: list[tuple[int, int | None, str, int]] = []
    cur_start: int | None = None
    cur_meter: tuple[str, int] | None = None
    for idx, (t, mapped) in enumerate(events):
        if idx == 0:
            cur_start = t
            cur_meter = mapped
        elif mapped != cur_meter:
            if cur_meter is not None and cur_start is not None and t > cur_start:
                spans.append((cur_start, t, cur_meter[0], cur_meter[1]))
            cur_start = t
            cur_meter = mapped
    if cur_meter is not None and cur_start is not None:
        spans.append((cur_start, None, cur_meter[0], cur_meter[1]))

    if not spans:
        return None
    if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] is None:
        return (spans[0][2], spans[0][3], 0, None)

    note_times = [
        int(n.get("time", 0))
        for tr in valid_tracks
        for n in tr.get("notes", [])
        if not n.get("is_grace", False) and (n.get("duration", 0) or 0) > 0
    ]
    best_span: tuple[str, int, int, int | None] | None = None
    best_count = -1
    for s_start, s_end, ts_str, ppb in spans:
        cnt = sum(1 for nt in note_times if nt >= s_start and (s_end is None or nt < s_end))
        if cnt > best_count:
            best_count = cnt
            best_span = (ts_str, ppb, s_start, s_end)
    return best_span


def parse_and_filter_musicrender(
    rel_path: str,
    json_bytes: bytes,
    meta: dict[str, Any],
) -> tuple[bool, str, dict[str, Any] | None]:
    """Runs Stages 3-6 + Chord/Key annotation + Rust PyO3 tokenization on 1 MusicRender JSON."""
    try:
        doc = json.loads(json_bytes.decode("utf-8"))
    except Exception:
        return False, "json_parse_error", None

    resolution = doc.get("resolution")
    if not isinstance(resolution, (int, float)) or resolution <= 0:
        return False, "invalid_resolution", None
    res = float(resolution)

    # Tempo validation (40-220 BPM)
    tempos = doc.get("tempos") or []
    if not tempos:
        return False, "missing_tempo", None
    qpm = tempos[0].get("qpm")
    if not isinstance(qpm, (int, float)) or qpm < 40.0 or qpm > 220.0:
        return False, "tempo_out_of_range", None
    tempo_bpm = chordacraft_core.quantize_tempo(float(qpm))

    # Stage 3: Keyboard/Piano tracks (1-3 non-drum tracks, >=1 with program 0..7)
    raw_tracks = doc.get("tracks") or []
    valid_tracks = [
        t for t in raw_tracks if not t.get("is_drum", False) and (t.get("notes") or [])
    ]
    if len(valid_tracks) < 1 or len(valid_tracks) > 3:
        return False, "track_count_rejected", None
    has_keyboard = any(0 <= int(t.get("program", 0)) <= 7 for t in valid_tracks)
    if not has_keyboard:
        return False, "no_keyboard_track", None

    # Time signature validation (4/4, 2/2->4/4, 3/4, 6/8; extract dominant uniform span if mixed)
    ts_list = doc.get("time_signatures") or []
    if not ts_list:
        return False, "missing_time_sig", None
    span = _extract_best_meter_span(ts_list, valid_tracks)
    if span is None:
        return False, "unsupported_time_sig", None
    time_sig_str, pos_per_bar, span_start, span_end = span

    # Stage 4 & 5: Merge notes in span, validate MIDI 21..108, quantize 12 ticks/beat
    raw_notes: list[tuple[int, int, int, int]] = []
    for t in valid_tracks:
        for n in t.get("notes", []):
            if n.get("is_grace", False):
                continue
            dur = n.get("duration", 0)
            time_val = n.get("time", 0)
            pitch = n.get("pitch")
            vel = n.get("velocity", 64)
            if not isinstance(dur, (int, float)) or dur <= 0:
                continue
            if not isinstance(time_val, (int, float)) or time_val < span_start:
                continue
            if span_end is not None and time_val >= span_end:
                continue
            if not isinstance(pitch, int) or pitch < 21 or pitch > 108:
                return False, "pitch_out_of_piano_range", None
            eff_dur = float(dur)
            if span_end is not None and (float(time_val) + eff_dur) > float(span_end):
                eff_dur = float(span_end) - float(time_val)
                if eff_dur <= 0:
                    continue
            rel_time = float(time_val) - float(span_start)
            pos_global = int(round(rel_time * 12.0 / res))
            dur_pos = max(1, int(round(eff_dur * 12.0 / res)))
            vel_i = max(1, min(127, int(vel if isinstance(vel, (int, float)) else 64)))
            raw_notes.append((pos_global, pitch, dur_pos, vel_i))

    if not raw_notes:
        return False, "no_valid_notes", None

    # Trim leading empty bars
    min_bar = min(p // pos_per_bar for p, _, _, _ in raw_notes)
    shift_ticks = min_bar * pos_per_bar
    shifted_notes = [(pg - shift_ticks, pitch, dur, vel) for pg, pitch, dur, vel in raw_notes]

    # Deduplicate (abs_pos, pitch) keeping longest duration & max velocity
    dedup_map: dict[tuple[int, int], tuple[int, int]] = {}
    for pg, pitch, dur, vel in shifted_notes:
        key = (pg, pitch)
        prev = dedup_map.get(key)
        if prev is None:
            dedup_map[key] = (dur, vel)
        else:
            dedup_map[key] = (max(prev[0], dur), max(prev[1], vel))

    abs_notes_sorted = sorted(
        ((pg, pitch, dur, vel) for (pg, pitch), (dur, vel) in dedup_map.items()),
        key=lambda x: (x[0], x[1]),
    )
    max_bar = max(pg // pos_per_bar for pg, _, _, _ in abs_notes_sorted)
    num_bars = max_bar + 1
    if num_bars < 8 or num_bars > 300:
        return False, "bar_count_out_of_range", None

    # Check empty bars & polyphony & density
    bars_notes: list[list[dict[str, int]]] = [[] for _ in range(num_bars)]
    onset_counts: dict[int, int] = defaultdict(int)
    for pg, pitch, dur, vel in abs_notes_sorted:
        onset_counts[pg] += 1
        if onset_counts[pg] > 10:
            return False, "polyphony_over_10", None
        b_idx = pg // pos_per_bar
        local_pos = pg % pos_per_bar
        bars_notes[b_idx].append(
            {
                "pos": local_pos,
                "pitch": pitch,
                "velocity": vel,
                "duration_ticks": min(144, dur),
            }
        )

    empty_bars = sum(1 for bn in bars_notes if not bn)
    if (empty_bars / num_bars) > 0.25:
        return False, "too_many_empty_bars", None

    total_notes = len(abs_notes_sorted)
    notes_per_bar = total_notes / float(num_bars)
    if notes_per_bar < 1.0 or notes_per_bar > 40.0:
        return False, "notes_per_bar_out_of_range", None

    # Bab 3.3: Global Key (KS) & Harmonic-window Chords
    annot_input = [(pg, pitch, dur) for pg, pitch, dur, _ in abs_notes_sorted]
    key_root, key_is_minor, ks_corr, xml_agreed = detect_global_key(
        annot_input, xml_keys=doc.get("key_signatures") or []
    )
    bar_chords = annotate_bars_chords(annot_input, num_bars, pos_per_bar, time_sig_str)

    bars_payload = [
        {"chords": bar_chords[i], "notes": bars_notes[i]} for i in range(num_bars)
    ]
    piece = {
        "header": {
            "task": "Continue",
            "key_root": key_root,
            "key_is_minor": key_is_minor,
            "density": 2,  # patched at token index 3 after Train split quartiles
            "time_sig_str": time_sig_str,
            "tempo_bpm": tempo_bpm,
        },
        "bars": bars_payload,
        "fim_prefix_bars": [],
        "fim_suffix_bars": [],
    }
    try:
        tokens = chordacraft_core.encode_harmonia_json(json.dumps(piece))
        ngram_hashes = chordacraft_core.compute_4bar_ngram_hashes(tokens)
    except Exception:
        return False, "rust_encode_error", None

    return True, "ok", {
        "path": rel_path,
        "group_key": meta["group_key"],
        "is_rated_dedup": meta["is_rated_dedup"],
        "rating": meta["rating"],
        "sampling_weight": meta["sampling_weight"],
        "title": meta["title"],
        "composer": meta["composer"],
        "num_bars": num_bars,
        "total_notes": total_notes,
        "notes_per_bar": round(notes_per_bar, 4),
        "time_sig_str": time_sig_str,
        "tempo_bpm": tempo_bpm,
        "key_root": key_root,
        "key_is_minor": key_is_minor,
        "ks_corr": round(float(ks_corr), 4),
        "xml_key_agreed": bool(xml_agreed),
        "tokens": tokens,
        "ngram_4bar_hashes": ngram_hashes,
    }


def _worker_batch(batch: list[tuple[str, bytes, dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    passed: list[dict[str, Any]] = []
    reasons: dict[str, int] = defaultdict(int)
    for rel_path, raw_bytes, meta in batch:
        ok, reason, rec = parse_and_filter_musicrender(rel_path, raw_bytes, meta)
        reasons[reason] += 1
        if ok and rec is not None:
            passed.append(rec)
    return passed, dict(reasons)


def stream_and_filter_pdmx(
    data_tar_gz: Path,
    candidates: dict[str, dict[str, Any]],
    max_workers: int | None = None,
    batch_size: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Streams PDMX data.tar.gz without extracting to disk, filtering candidates in parallel."""
    workers = max_workers or max(1, (os.cpu_count() or 4))
    all_passed: list[dict[str, Any]] = []
    reason_totals: dict[str, int] = defaultdict(int)
    reason_totals["tar_members_matched"] = 0

    pending_batch: list[tuple[str, bytes, dict[str, Any]]] = []
    futures = []

    with ProcessPoolExecutor(max_workers=workers) as pool:
        with tarfile.open(data_tar_gz, "r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                rel = normalize_rel_path(member.name)
                meta = candidates.get(rel)
                if meta is None:
                    continue
                reason_totals["tar_members_matched"] += 1
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                raw = fh.read()
                pending_batch.append((rel, raw, meta))
                if len(pending_batch) >= batch_size:
                    futures.append(pool.submit(_worker_batch, pending_batch))
                    pending_batch = []
                    # Drain completed futures periodically to keep RAM bounded
                    if len(futures) >= workers * 4:
                        for fut in futures:
                            p_list, r_map = fut.result()
                            all_passed.extend(p_list)
                            for k, v in r_map.items():
                                reason_totals[k] += v
                        futures.clear()

        if pending_batch:
            futures.append(pool.submit(_worker_batch, pending_batch))
        for fut in futures:
            p_list, r_map = fut.result()
            all_passed.extend(p_list)
            for k, v in r_map.items():
                reason_totals[k] += v

    # Stage 2 priority check: keep only rated_deduplicated if >= 30,000 piano scores
    rated_only = [r for r in all_passed if r["is_rated_dedup"]]
    reason_totals["passed_rated_dedup"] = len(rated_only)
    reason_totals["passed_all_dedup"] = len(all_passed)

    if len(rated_only) >= 30_000:
        reason_totals["expanded_to_unrated_dedup"] = 0
        return rated_only, dict(reason_totals)

    reason_totals["expanded_to_unrated_dedup"] = 1
    return all_passed, dict(reason_totals)
