"""Groove MIDI Dataset (GMD) 9-class canonical mapping & tokenization (Bab 3.4)."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import chordacraft_core
import mido

GMD_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"

CANONICAL_STYLES = {
    "rock",
    "funk",
    "jazz",
    "latin",
    "hiphop",
    "soul",
    "pop",
    "blues",
    "country",
    "reggae",
    "afrobeat",
    "punk",
    "afrocuban",
    "neworleans",
    "middleeastern",
    "other",
}


def normalize_gmd_style(raw_style: str) -> tuple[str, int]:
    """Maps GMD style string (e.g. 'funk/purdie', 'latin/brazilian-baiao') to canonical Style_*."""
    base = (raw_style or "other").strip().lower().split("/")[0].replace("-", "").replace("_", "")
    aliases = {
        "gospel": "soul",
        "rnb": "soul",
        "dance": "pop",
        "electronic": "pop",
        "highlife": "afrobeat",
        "soca": "latin",
        "bossa": "latin",
        "samba": "latin",
        "maracatu": "latin",
    }
    norm = aliases.get(base, base)
    if norm not in CANONICAL_STYLES:
        norm = "other"
    tokens = chordacraft_core.groove_vocab_tokens()
    style_tok = f"Style_{norm}"
    style_idx = tokens.index(style_tok) - tokens.index("Style_rock")
    return norm, style_idx


def _parse_gmd_midi_bytes(midi_bytes: bytes) -> tuple[int, str, list[tuple[int, int, int]]]:
    """Parses GMD MIDI into `(tempo_bpm, time_sig_str, [(abs_pos_24, gm_pitch, vel)])`."""
    mid = mido.MidiFile(file=io.BytesIO(midi_bytes))
    tpb = max(1, mid.ticks_per_beat)
    tempo_bpm = 120
    time_sig_str = "4/4"
    hits: list[tuple[int, int, int]] = []

    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.is_meta:
                if msg.type == "set_tempo" and msg.tempo > 0:
                    tempo_bpm = int(round(mido.tempo2bpm(msg.tempo)))
                elif msg.type == "time_signature":
                    ts = f"{msg.numerator}/{msg.denominator}"
                    if ts in ("4/4", "3/4", "6/8"):
                        time_sig_str = ts
            elif msg.type == "note_on" and msg.velocity > 0:
                gm = chordacraft_core.map_roland_drum_pitch(int(msg.note))
                if gm is not None:
                    pos24 = int(round(abs_tick * 24.0 / tpb))
                    hits.append((pos24, int(gm), int(msg.velocity)))

    return chordacraft_core.quantize_tempo(float(tempo_bpm)), time_sig_str, hits


def _pos_per_bar_groove(time_sig_str: str) -> int:
    return 96 if time_sig_str == "4/4" else 72


def process_gmd_dataset(gmd_zip_path: Path) -> dict[str, Any]:
    """Processes official GMD train/validation/test splits via Rust PyO3 encode_groove_json."""
    splits_tokens: dict[str, list[list[int]]] = {"train": [], "val": [], "test": []}
    split_map = {"train": "train", "validation": "val", "test": "test"}
    stats: dict[str, Any] = {
        "clips_read": 0,
        "clips_kept": 0,
        "segments_emitted": {"train": 0, "val": 0, "test": 0},
        "tokens_emitted": {"train": 0, "val": 0, "test": 0},
        "skipped_no_hits": 0,
        "sample_items": [],
    }

    with zipfile.ZipFile(gmd_zip_path, "r") as zf:
        names = set(zf.namelist())
        info_candidates = [n for n in names if n.endswith("info.csv")]
        if not info_candidates:
            raise FileNotFoundError("info.csv not found inside GMD zip")
        info_name = sorted(info_candidates, key=len)[0]
        prefix = info_name[: -len("info.csv")]

        info_text = zf.read(info_name).decode("utf-8")
        reader = csv.DictReader(io.StringIO(info_text))

        for row in reader:
            raw_split = (row.get("split") or "").strip().lower()
            split = split_map.get(raw_split)
            if split is None:
                continue
            rel_mid = (row.get("midi_filename") or "").strip().lstrip("./")
            zip_key = prefix + rel_mid if (prefix + rel_mid) in names else rel_mid
            if zip_key not in names:
                continue

            stats["clips_read"] += 1
            midi_bytes = zf.read(zip_key)
            tempo_bpm, time_sig_str, hits = _parse_gmd_midi_bytes(midi_bytes)
            if not hits:
                stats["skipped_no_hits"] += 1
                continue

            csv_bpm = row.get("bpm")
            if csv_bpm:
                try:
                    tempo_bpm = chordacraft_core.quantize_tempo(float(csv_bpm))
                except ValueError:
                    pass

            _, style_idx = normalize_gmd_style(row.get("style", "other"))
            beat_type = (row.get("beat_type") or "beat").strip().lower()
            is_fill = beat_type == "fill"

            pos_per_bar = _pos_per_bar_groove(time_sig_str)
            max_pos = max(p for p, _, _ in hits)
            total_bars = (max_pos // pos_per_bar) + 1
            bars: list[dict[str, Any]] = [{"is_fill": is_fill, "hits": []} for _ in range(total_bars)]
            for abs_pos, gm_pitch, vel in hits:
                b_idx = abs_pos // pos_per_bar
                local_pos = abs_pos % pos_per_bar
                bars[b_idx]["hits"].append(
                    {"pos": local_pos, "gm_pitch": gm_pitch, "velocity": vel}
                )

            # Trim trailing/leading empty bars
            while bars and not bars[0]["hits"]:
                bars.pop(0)
            while bars and not bars[-1]["hits"]:
                bars.pop()
            if not bars:
                stats["skipped_no_hits"] += 1
                continue

            stats["clips_kept"] += 1

            # Chunk into <=16-bar segments keeping token count <= 1024
            chunk_size = 16
            for start in range(0, len(bars), chunk_size):
                sub = bars[start : start + chunk_size]
                if not any(b["hits"] for b in sub):
                    continue
                # Shrink if a super-dense 16-bar clip exceeds 1024 tokens
                cur_sub = sub
                while len(cur_sub) > 1:
                    piece = {
                        "header": {
                            "style_idx": style_idx,
                            "tempo_bpm": tempo_bpm,
                            "time_sig_str": time_sig_str,
                            "is_fill_mode": is_fill,
                            "bars_count": len(cur_sub),
                        },
                        "bars": cur_sub,
                    }
                    toks = chordacraft_core.encode_groove_json(json.dumps(piece))
                    if len(toks) <= 1024:
                        break
                    cur_sub = cur_sub[: max(1, len(cur_sub) // 2)]
                else:
                    piece = {
                        "header": {
                            "style_idx": style_idx,
                            "tempo_bpm": tempo_bpm,
                            "time_sig_str": time_sig_str,
                            "is_fill_mode": is_fill,
                            "bars_count": len(cur_sub),
                        },
                        "bars": cur_sub,
                    }
                    toks = chordacraft_core.encode_groove_json(json.dumps(piece))[:1024]

                splits_tokens[split].append(toks)
                stats["segments_emitted"][split] += 1
                stats["tokens_emitted"][split] += len(toks)

                if len(stats["sample_items"]) < 50 and len(cur_sub) <= 4:
                    stats["sample_items"].append({"piece": piece, "tokens": toks})

    return {"splits_tokens": splits_tokens, "stats": stats}
