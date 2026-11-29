"""Anti-leakage group splitting, Density patching, binary sharding, FluidSynth audit & golden parity export."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
import pandas as pd

from ml.data.chord_annotator import format_chord_label, format_key_label


def assign_group_split(group_key: str) -> str:
    """Deterministic 95% train / 2.5% val / 2.5% test hash bucket on group_key."""
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 1000
    if bucket < 25:
        return "val"
    if bucket < 50:
        return "test"
    return "train"


def compute_density_quartiles(train_npb: list[float]) -> tuple[float, float, float]:
    if not train_npb:
        return (8.0, 14.0, 22.0)
    q25, q50, q75 = np.percentile(np.asarray(train_npb, dtype=np.float64), [25, 50, 75])
    return (float(q25), float(q50), float(q75))


def density_bin(notes_per_bar: float, quartiles: tuple[float, float, float]) -> int:
    q25, q50, q75 = quartiles
    if notes_per_bar <= q25:
        return 1
    if notes_per_bar <= q50:
        return 2
    if notes_per_bar <= q75:
        return 3
    return 4


def patch_density_token(tokens: list[int], density: int) -> list[int]:
    """Replaces the Density_* token at index 3 of a Harmonia sequence."""
    valid_density_ids = {
        chordacraft_core.harmonia_token_to_id(f"Density_{d}") for d in range(1, 5)
    }
    if len(tokens) < 6 or tokens[3] not in valid_density_ids:
        raise ValueError(f"Expected Density_* token at index 3, got id={tokens[3] if len(tokens) > 3 else None}")
    target_id = chordacraft_core.harmonia_token_to_id(f"Density_{density}")
    assert target_id is not None
    patched = list(tokens)
    patched[3] = int(target_id)
    return patched


def verify_transposition_on_samples(records: list[dict[str, Any]], sample_n: int = 200, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    chosen = records if len(records) <= sample_n else rng.sample(records, sample_n)
    checked = 0
    for rec in chosen:
        toks = rec["tokens"]
        lo, hi = chordacraft_core.safe_transposition_bounds(toks)
        for shift in (lo, hi):
            if shift == 0:
                continue
            shifted = chordacraft_core.transpose_harmonia(toks, shift, False)
            back = chordacraft_core.transpose_harmonia(shifted, -shift, False)
            if list(back) != list(toks):
                raise AssertionError(f"Transposition round-trip mismatch on {rec['path']} shift={shift}")
        checked += 1
    return {"samples_checked": checked, "passed": True}


def find_soundfont() -> Path | None:
    candidates = [
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _truncate_piece_bars(piece_json_str: str, max_bars: int = 16) -> tuple[dict[str, Any], list[int]]:
    piece = json.loads(piece_json_str)
    piece["bars"] = piece["bars"][:max_bars]
    toks = chordacraft_core.encode_harmonia_json(json.dumps(piece))
    return piece, toks


def render_chord_audit_samples(
    records: list[dict[str, Any]],
    audit_dir: Path,
    sample_n: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Exports 50 random PDMX samples (.mid + .wav via FluidSynth + chord transcript) for human ear audit."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pool = [r for r in records if r["num_bars"] >= 8]
    chosen = pool if len(pool) <= sample_n else rng.sample(pool, sample_n)

    fluidsynth_bin = shutil.which("fluidsynth")
    sf2_path = find_soundfont()

    manifest: list[dict[str, Any]] = []
    md_lines = [
        "# Stage 02 — Chord Annotator Manual Audit (50 Random PDMX Samples)",
        "",
        f"Target: >= 80% ({int(0.8 * len(chosen))}/{len(chosen)}) musically accurate chord & key labels.",
        "",
    ]
    wav_rendered = 0

    for idx, rec in enumerate(chosen, start=1):
        piece_str = chordacraft_core.decode_harmonia_json(rec["tokens"])
        short_piece, short_toks = _truncate_piece_bars(piece_str, max_bars=12)
        stem = f"audit_{idx:02d}"
        mid_path = audit_dir / f"{stem}.mid"
        wav_path = audit_dir / f"{stem}.wav"

        midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_midi_bytes(short_toks))
        mid_path.write_bytes(midi_bytes)

        wav_ok = False
        if fluidsynth_bin and sf2_path:
            cmd = [
                fluidsynth_bin,
                "-ni",
                "-q",
                "-F",
                str(wav_path),
                "-r",
                "22050",
                str(sf2_path),
                str(mid_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            wav_ok = res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44
            if wav_ok:
                wav_rendered += 1

        hdr = short_piece["header"]
        key_label = format_key_label(hdr["key_root"], hdr["key_is_minor"])
        bar_summaries = []
        for b_i, b in enumerate(short_piece["bars"], start=1):
            ch_labels = [
                f"@{c['pos']}:{format_chord_label(c.get('root'), c.get('quality'))}"
                for c in b["chords"]
            ]
            bar_summaries.append(f"B{b_i}[{' '.join(ch_labels)}]")

        entry = {
            "sample_id": stem,
            "path": rec["path"],
            "title": rec.get("title", ""),
            "composer": rec.get("composer", ""),
            "key": key_label,
            "xml_key_agreed": rec.get("xml_key_agreed", False),
            "time_sig": hdr["time_sig_str"],
            "tempo_bpm": hdr["tempo_bpm"],
            "midi_file": mid_path.name,
            "wav_file": wav_path.name if wav_ok else None,
            "bars_chords": bar_summaries,
        }
        manifest.append(entry)
        md_lines.append(
            f"## {idx:02d}. {rec.get('title') or rec['path']} ({key_label}, {hdr['time_sig_str']}, {hdr['tempo_bpm']} BPM)"
        )
        md_lines.append(f"- **Files:** `{mid_path.name}`" + (f" | `{wav_path.name}`" if wav_ok else " (WAV not rendered)"))
        md_lines.append(f"- **Chords (12 bars):** {' | '.join(bar_summaries)}")
        md_lines.append("")

    (audit_dir / "chord_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (audit_dir / "chord_audit_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return {
        "samples_exported": len(manifest),
        "wavs_rendered": wav_rendered,
        "fluidsynth_used": bool(fluidsynth_bin and sf2_path),
        "soundfont": str(sf2_path) if sf2_path else None,
    }


def build_golden_vectors(
    harmonia_records: list[dict[str, Any]],
    groove_samples: list[dict[str, Any]],
    out_path: Path,
    seed: int = 123,
) -> dict[str, int]:
    """Creates 200 golden parity vectors (150 Harmonia <=4-bar + 50 Groove) for PyO3<->WASM CI."""
    rng = random.Random(seed)
    h_pool = harmonia_records if len(harmonia_records) <= 150 else rng.sample(harmonia_records, 150)

    h_vectors = []
    for rec in h_pool:
        piece_str = chordacraft_core.decode_harmonia_json(rec["tokens"])
        short_piece, short_toks = _truncate_piece_bars(piece_str, max_bars=4)
        lo, hi = chordacraft_core.safe_transposition_bounds(short_toks)
        shift = 2 if hi >= 2 else (-2 if lo <= -2 else 0)
        transposed = chordacraft_core.transpose_harmonia(short_toks, shift, False)
        ngram = chordacraft_core.compute_4bar_ngram_hashes(short_toks)
        h_vectors.append(
            {
                "piece": short_piece,
                "tokens": list(short_toks),
                "shift": int(shift),
                "transposed_tokens": list(transposed),
                "ngram_4bar_hashes": [int(h) for h in ngram],
            }
        )

    g_pool = groove_samples[:50]
    g_vectors = [
        {"piece": g["piece"], "tokens": list(g["tokens"])} for g in g_pool
    ]

    payload = {
        "schema_version": "1.0.0",
        "harmonia_count": len(h_vectors),
        "groove_count": len(g_vectors),
        "harmonia": h_vectors,
        "groove": g_vectors,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {"harmonia_vectors": len(h_vectors), "groove_vectors": len(g_vectors)}


def _write_uint16_shard(sequences: list[list[int]], bin_path: Path) -> tuple[int, list[tuple[int, int]]]:
    offsets: list[tuple[int, int]] = []
    total_tokens = 0
    with open(bin_path, "wb") as fh:
        for seq in sequences:
            arr = np.asarray(seq, dtype="<u2")
            fh.write(arr.tobytes())
            offsets.append((total_tokens, len(seq)))
            total_tokens += len(seq)
    return total_tokens, offsets


def finalize_splits_and_shards(
    pdmx_records: list[dict[str, Any]],
    gmd_result: dict[str, Any],
    out_dir: Path,
    audit_dir: Path,
) -> dict[str, Any]:
    """Splits PDMX by group hash (overlap==0), patches Density_1..4, writes uint16 shards & manifests."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Anti-leakage group split
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_paths: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for rec in pdmx_records:
        sp = assign_group_split(rec["group_key"])
        split_records[sp].append(rec)
        split_groups[sp].add(rec["group_key"])
        split_paths[sp].add(rec["path"])

    ov_tv = len(split_groups["train"] & split_groups["val"])
    ov_tt = len(split_groups["train"] & split_groups["test"])
    ov_vt = len(split_groups["val"] & split_groups["test"])
    ov_path = (
        len(split_paths["train"] & split_paths["val"])
        + len(split_paths["train"] & split_paths["test"])
        + len(split_paths["val"] & split_paths["test"])
    )
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0 and ov_path == 0, (
        f"Split leakage detected: {ov_tv}, {ov_tt}, {ov_vt}, {ov_path}"
    )

    # 2. Compute Density quartiles strictly on Train split and patch index 3
    train_npb = [r["notes_per_bar"] for r in split_records["train"]]
    quartiles = compute_density_quartiles(train_npb)

    for sp, recs in split_records.items():
        for rec in recs:
            d = density_bin(rec["notes_per_bar"], quartiles)
            rec["density"] = d
            rec["tokens"] = patch_density_token(rec["tokens"], d)
            rec["ngram_4bar_hashes"] = chordacraft_core.compute_4bar_ngram_hashes(rec["tokens"])

    # 3. Verify simultaneous transposition on 200 real tokenized PDMX pieces
    transposition_check = verify_transposition_on_samples(pdmx_records, sample_n=200)

    # 4. Write Harmonia uint16 shards + index.parquet + train_4bar_hashes.bin
    harmonia_tokens_per_split: dict[str, int] = {}
    harmonia_seqs_per_split: dict[str, int] = {}
    index_rows: list[dict[str, Any]] = []
    train_4bar_hashes: set[int] = set()

    for sp in ("train", "val", "test"):
        recs = split_records[sp]
        seqs = [r["tokens"] for r in recs]
        tok_count, offsets = _write_uint16_shard(seqs, out_dir / f"harmonia_{sp}.bin")
        harmonia_tokens_per_split[sp] = tok_count
        harmonia_seqs_per_split[sp] = len(recs)
        for rec, (off, length) in zip(recs, offsets):
            if sp == "train":
                train_4bar_hashes.update(rec["ngram_4bar_hashes"])
            index_rows.append(
                {
                    "split": sp,
                    "path": rec["path"],
                    "group_key": rec["group_key"],
                    "offset": off,
                    "length": length,
                    "num_bars": rec["num_bars"],
                    "total_notes": rec["total_notes"],
                    "notes_per_bar": rec["notes_per_bar"],
                    "density": rec["density"],
                    "time_sig": rec["time_sig_str"],
                    "tempo_bpm": rec["tempo_bpm"],
                    "key_root": rec["key_root"],
                    "key_is_minor": rec["key_is_minor"],
                    "xml_key_agreed": rec["xml_key_agreed"],
                    "is_rated_dedup": rec["is_rated_dedup"],
                    "sampling_weight": rec["sampling_weight"],
                }
            )

    pd.DataFrame(index_rows).to_parquet(out_dir / "index.parquet", index=False)

    # Save unique 4-bar n-gram hashes from train split for anti-memorization <1% audit
    hash_arr = np.asarray(sorted(train_4bar_hashes), dtype="<u8")
    (out_dir / "train_4bar_hashes.bin").write_bytes(hash_arr.tobytes())

    # 5. Write Groove uint16 shards
    groove_tokens_per_split: dict[str, int] = {}
    groove_seqs_per_split: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        g_seqs = gmd_result["splits_tokens"][sp]
        tok_count, _ = _write_uint16_shard(g_seqs, out_dir / f"groove_{sp}.bin")
        groove_tokens_per_split[sp] = tok_count
        groove_seqs_per_split[sp] = len(g_seqs)

    # 6. Locked anti-leakage split manifest
    split_manifest = {
        "schema_version": "1.0.0",
        "locked": True,
        "overlap_counts": {
            "train_val_groups": ov_tv,
            "train_test_groups": ov_tt,
            "val_test_groups": ov_vt,
            "path_overlap": ov_path,
        },
        "density_quartiles_train": {
            "q25": quartiles[0],
            "q50": quartiles[1],
            "q75": quartiles[2],
        },
        "pdmx_counts": {sp: len(split_records[sp]) for sp in ("train", "val", "test")},
        "pdmx_group_counts": {sp: len(split_groups[sp]) for sp in ("train", "val", "test")},
        "val_paths": sorted(split_paths["val"]),
        "test_paths": sorted(split_paths["test"]),
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    # 7. Render 50 random Chord Annotator audit samples + build 200 golden vectors
    chord_audit_info = render_chord_audit_samples(pdmx_records, audit_dir, sample_n=50)
    golden_info = build_golden_vectors(
        pdmx_records, gmd_result["stats"]["sample_items"], out_dir / "golden_vectors.json"
    )

    xml_agreed_count = sum(1 for r in pdmx_records if r.get("xml_key_agreed"))
    summary = {
        "stage": "O2_data_complete",
        "harmonia": {
            "total_scores": len(pdmx_records),
            "seqs_per_split": harmonia_seqs_per_split,
            "tokens_per_split": harmonia_tokens_per_split,
            "total_tokens": sum(harmonia_tokens_per_split.values()),
            "density_quartiles_train": list(quartiles),
            "train_unique_4bar_hashes": len(train_4bar_hashes),
            "xml_key_agreement_pct": round(100.0 * xml_agreed_count / max(1, len(pdmx_records)), 2),
        },
        "groove": {
            "gmd_stats": {
                k: v for k, v in gmd_result["stats"].items() if k != "sample_items"
            },
            "seqs_per_split": groove_seqs_per_split,
            "tokens_per_split": groove_tokens_per_split,
            "total_tokens": sum(groove_tokens_per_split.values()),
        },
        "overlap_counts": split_manifest["overlap_counts"],
        "transposition_check": transposition_check,
        "chord_audit": chord_audit_info,
        "golden_vectors": golden_info,
    }
    (out_dir / "stage02_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
