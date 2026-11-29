"""Custom harmonic-window Chord & Krumhansl-Schmuckler Key annotator (Bab 3.3)."""

from __future__ import annotations

import math
from typing import Iterable

PITCH_CLASSES: list[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORD_QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dim": (0, 3, 6),
    "sus4": (0, 5, 7),
}

# Krumhansl-Schmuckler (1990) key profiles
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

_NAME_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}


def _build_chord_templates() -> list[tuple[int, str, tuple[float, ...]]]:
    templates: list[tuple[int, str, tuple[float, ...]]] = []
    for root in range(12):
        for qual, intervals in CHORD_QUALITY_INTERVALS.items():
            vec = [0.0] * 12
            for iv in intervals:
                vec[(root + iv) % 12] = 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            templates.append((root, qual, tuple(v / norm for v in vec)))
    return templates


CHORD_TEMPLATES = _build_chord_templates()


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / 12.0
    my = sum(ys) / 12.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return -1.0
    return num / (dx * dy)


def _build_ks_profiles() -> list[tuple[int, bool, list[float]]]:
    profiles: list[tuple[int, bool, list[float]]] = []
    for root in range(12):
        maj = [_KS_MAJOR[(i - root) % 12] for i in range(12)]
        profiles.append((root, False, maj))
        minp = [_KS_MINOR[(i - root) % 12] for i in range(12)]
        profiles.append((root, True, minp))
    return profiles


KS_PROFILES = _build_ks_profiles()


def parse_xml_key_signature(key_sig: dict) -> tuple[int, bool] | None:
    """Extracts (root_pc, is_minor) from a PDMX MusicRender key_signatures entry."""
    mode_raw = str(key_sig.get("mode", "major")).lower()
    is_minor = "minor" in mode_raw or mode_raw == "min"
    root_val = key_sig.get("root")
    if isinstance(root_val, int) and 0 <= root_val < 12:
        return (root_val, is_minor)
    root_str = str(key_sig.get("root_str") or key_sig.get("key") or "").strip().upper()
    if root_str in _NAME_TO_PC:
        return (_NAME_TO_PC[root_str], is_minor)
    fifths = key_sig.get("fifths")
    if isinstance(fifths, int) and -7 <= fifths <= 7:
        major_pc = (fifths * 7) % 12
        root = (major_pc + 9) % 12 if is_minor else major_pc
        return (root, is_minor)
    return None


def detect_global_key(
    notes: Iterable[tuple[int, int, int]],
    xml_keys: list[dict] | None = None,
) -> tuple[int, bool, float, bool]:
    """Detects global key (root, is_minor, ks_corr, xml_agreed) via Krumhansl-Schmuckler.

    `notes` yields `(abs_pos_tick, pitch, dur_ticks)`.
    """
    hist = [0.0] * 12
    onset_min_pitch: dict[int, int] = {}
    note_list = list(notes)
    for abs_pos, pitch, _ in note_list:
        prev = onset_min_pitch.get(abs_pos)
        if prev is None or pitch < prev:
            onset_min_pitch[abs_pos] = pitch

    for abs_pos, pitch, dur in note_list:
        w = float(max(1, dur))
        if pitch == onset_min_pitch[abs_pos]:
            w *= 1.25
        hist[pitch % 12] += w

    scored = [(_pearson(hist, prof), root, is_minor) for root, is_minor, prof in KS_PROFILES]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_corr, best_root, best_minor = scored[0]

    xml_agreed = False
    if xml_keys:
        parsed_xml = parse_xml_key_signature(xml_keys[0])
        if parsed_xml is not None:
            x_root, x_minor = parsed_xml
            xml_agreed = (x_root, x_minor) == (best_root, best_minor)
            for corr, r, m in scored:
                if (r, m) == (x_root, x_minor) and (best_corr - corr) <= 0.05:
                    return (x_root, x_minor, corr, True)

    return (best_root, best_minor, best_corr, xml_agreed)


def match_chord_window(
    window_notes: list[tuple[int, float]],
    min_cosine: float = 0.60,
) -> tuple[int | None, str | None]:
    """Matches `(pitch, overlap_dur)` notes in one harmonic window against 84 templates."""
    if not window_notes:
        return (None, None)

    bass_pitch = min(p for p, _ in window_notes)
    hist = [0.0] * 12
    for pitch, overlap in window_notes:
        weight = overlap * (1.5 if pitch == bass_pitch else 1.0)
        hist[pitch % 12] += weight

    norm = math.sqrt(sum(v * v for v in hist))
    if norm <= 0.0:
        return (None, None)
    unit = [v / norm for v in hist]

    best_sim = -1.0
    best_root: int | None = None
    best_qual: str | None = None
    for root, qual, tpl in CHORD_TEMPLATES:
        sim = sum(a * b for a, b in zip(unit, tpl))
        if sim > best_sim:
            best_sim = sim
            best_root = root
            best_qual = qual

    if best_sim < min_cosine:
        return (None, None)
    return (best_root, best_qual)


def annotate_bars_chords(
    abs_notes: list[tuple[int, int, int]],
    num_bars: int,
    pos_per_bar: int,
    time_sig_str: str,
    min_cosine: float = 0.60,
) -> list[list[dict]]:
    """Computes per-bar chord events `[{'pos': int, 'root': int|None, 'quality': str|None}]` in O(N).

    Uses 1/2-bar windows (24 ticks) for 4/4 with smoothing if both halves match,
    and 1-bar windows (36 ticks) for 3/4 and 6/8.
    """
    is_four_four = time_sig_str == "4/4"
    win_per_bar = 2 if is_four_four else 1
    win_len = pos_per_bar // win_per_bar
    total_windows = num_bars * win_per_bar

    buckets: list[list[tuple[int, float]]] = [[] for _ in range(total_windows)]
    for ns, pitch, dur in abs_notes:
        ne = ns + max(1, dur)
        w0 = max(0, ns // win_len)
        w1 = min(total_windows - 1, (ne - 1) // win_len)
        for w in range(w0, w1 + 1):
            w_start = w * win_len
            w_end = w_start + win_len
            overlap = float(min(ne, w_end) - max(ns, w_start))
            if overlap > 0.0:
                buckets[w].append((pitch, overlap))

    bar_chords: list[list[dict]] = [[] for _ in range(num_bars)]
    for bar_idx in range(num_bars):
        if is_four_four:
            r1, q1 = match_chord_window(buckets[bar_idx * 2], min_cosine=min_cosine)
            r2, q2 = match_chord_window(buckets[bar_idx * 2 + 1], min_cosine=min_cosine)
            bar_chords[bar_idx].append({"pos": 0, "root": r1, "quality": q1})
            if (r2, q2) != (r1, q1):
                bar_chords[bar_idx].append({"pos": win_len, "root": r2, "quality": q2})
        else:
            r1, q1 = match_chord_window(buckets[bar_idx], min_cosine=min_cosine)
            bar_chords[bar_idx].append({"pos": 0, "root": r1, "quality": q1})

    return bar_chords


def format_chord_label(root: int | None, quality: str | None) -> str:
    if root is None or quality is None:
        return "Chord_N"
    return f"Chord_{PITCH_CLASSES[root % 12]}:{quality}"


def format_key_label(root: int, is_minor: bool) -> str:
    return f"Key_{PITCH_CLASSES[root % 12]}:{'min' if is_minor else 'maj'}"
