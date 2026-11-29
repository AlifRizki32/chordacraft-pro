"""Memory-mapped uint16 shard datasets with bar-aligned slicing, FIM, and Rust PyO3 augmentation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.train.model import DEFAULT_VOCAB_PATH, load_vocab_meta


def _find_bar_positions(seq: list[int], bar_id: int) -> list[int]:
    return [i for i, t in enumerate(seq) if t == bar_id]


def build_fim_sequence(
    header: list[int],
    bar_slices: list[list[int]],
    seq_len: int,
    tok_ids: dict[str, int],
    rng: random.Random,
) -> list[int] | None:
    """Constructs Bab 4.2 FIM sequence:
    BOS TASK_FIM Key_* Density_* TimeSig_* Tempo_* FIM_PRE <pre> FIM_SUF <suf> FIM_MID <mid> EOM
    """
    n_bars = len(bar_slices)
    if n_bars < 3:
        return None

    # Trim bar_slices to fit seq_len - (len(header) + 4 FIM control tokens)
    budget = seq_len - len(header) - 4
    kept_bars: list[list[int]] = []
    used = 0
    for b in bar_slices:
        if used + len(b) > budget:
            break
        kept_bars.append(b)
        used += len(b)

    if len(kept_bars) < 3:
        return None

    k = len(kept_bars)
    max_mid = min(8, k - 2)
    mid_len = rng.randint(1, max_mid)
    mid_start = rng.randint(1, k - mid_len - 1)
    mid_end = mid_start + mid_len

    fim_header = list(header)
    fim_header[1] = tok_ids["TASK_FIM"]

    out: list[int] = list(fim_header)
    out.append(tok_ids["FIM_PRE"])
    for b in kept_bars[:mid_start]:
        out.extend(b)
    out.append(tok_ids["FIM_SUF"])
    for b in kept_bars[mid_end:]:
        out.extend(b)
    out.append(tok_ids["FIM_MID"])
    for b in kept_bars[mid_start:mid_end]:
        out.extend(b)
    out.append(tok_ids["EOM"])
    return out


class HarmoniaShardDataset(Dataset):
    """Memory-mapped uint16 Harmonia dataset with Rust PyO3 +/-5 transposition & 70/30 CONT/FIM."""

    def __init__(
        self,
        shards_dir: Path | str,
        split: str = "train",
        seq_len: int = 2048,
        fim_prob: float = 0.0,
        subset_mode: str = "all",
        augment: bool = True,
        pack_sequences: bool = True,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        seed: int = 42,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.split = split
        self.seq_len = int(seq_len)
        self.fim_prob = float(fim_prob) if split == "train" else float(fim_prob)
        self.augment = bool(augment and split == "train")
        self.pack_sequences = bool(pack_sequences and split == "train")
        self.base_seed = int(seed)

        meta = load_vocab_meta(vocab_path)
        tokens = meta["harmonia_tokens"]
        self.tok_ids = {
            "PAD": tokens.index("PAD"),
            "BOS": tokens.index("BOS"),
            "EOS": tokens.index("EOS"),
            "TASK_CONT": tokens.index("TASK_CONT"),
            "TASK_FIM": tokens.index("TASK_FIM"),
            "FIM_PRE": tokens.index("FIM_PRE"),
            "FIM_SUF": tokens.index("FIM_SUF"),
            "FIM_MID": tokens.index("FIM_MID"),
            "EOM": tokens.index("EOM"),
            "Bar": tokens.index("Bar"),
        }
        tempo_indices = [i for i, t in enumerate(tokens) if t.startswith("Tempo_")]
        self.tempo_min_id = min(tempo_indices)
        self.tempo_max_id = max(tempo_indices)

        self.bin_path = self.shards_dir / f"harmonia_{split}.bin"
        self._mem: np.memmap | None = None
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Missing Harmonia shard: {self.bin_path}")

        idx_df = pd.read_parquet(self.shards_dir / "index.parquet")
        df = idx_df[idx_df["split"] == split].reset_index(drop=True)

        if split == "train" and subset_mode == "polish_top20":
            rated_df = df[df["is_rated_dedup"] == True]  # noqa: E712
            unrated_df = df[df["is_rated_dedup"] == False].copy()  # noqa: E712
            if len(unrated_df) > 0:
                # Rank unrated dedup by musical quality proxies & take top 20%
                unrated_df["_qscore"] = (
                    unrated_df["xml_key_agreed"].astype(float) * 2.0
                    + unrated_df["sampling_weight"].astype(float)
                    + ((unrated_df["num_bars"] >= 16) & (unrated_df["num_bars"] <= 160)).astype(float)
                    + ((unrated_df["notes_per_bar"] >= 4.0) & (unrated_df["notes_per_bar"] <= 28.0)).astype(float)
                )
                top_k = max(1, int(round(0.20 * len(unrated_df))))
                top_unrated = unrated_df.sort_values("_qscore", ascending=False).head(top_k).drop(columns=["_qscore"])
                df = pd.concat([rated_df, top_unrated], ignore_index=True)
            else:
                df = rated_df.reset_index(drop=True)

        self.offsets = df["offset"].to_numpy(dtype=np.int64)
        self.lengths = df["length"].to_numpy(dtype=np.int64)
        self.weights = (
            df["sampling_weight"].to_numpy(dtype=np.float64)
            if "sampling_weight" in df.columns
            else np.ones(len(df), dtype=np.float64)
        )
        self.subset_mode = subset_mode

    @property
    def mem(self) -> np.memmap:
        if self._mem is None:
            self._mem = np.memmap(self.bin_path, dtype="<u2", mode="r")
        return self._mem

    def __len__(self) -> int:
        return len(self.offsets)

    def get_sample_weights(self) -> np.ndarray:
        return self.weights

    def _slice_bar_aligned(self, raw_seq: list[int], rng: random.Random) -> list[int]:
        if len(raw_seq) <= 6:
            return raw_seq[: self.seq_len]
        header = raw_seq[:6]
        body_end = len(raw_seq) - 1 if raw_seq[-1] == self.tok_ids["EOS"] else len(raw_seq)
        bar_pos = _find_bar_positions(raw_seq[:body_end], self.tok_ids["Bar"])
        if not bar_pos:
            return raw_seq[: self.seq_len]

        # Build list of individual bar token slices
        bar_slices: list[list[int]] = []
        for i, bp in enumerate(bar_pos):
            nxt = bar_pos[i + 1] if i + 1 < len(bar_pos) else body_end
            bar_slices.append(raw_seq[bp:nxt])

        # Choose random bar start for training (0 for deterministic val/test)
        start_bar = 0
        if self.split == "train" and len(bar_slices) > 8 and len(raw_seq) > self.seq_len:
            start_bar = rng.randint(0, max(0, len(bar_slices) - 8))
        window_bars = bar_slices[start_bar:]

        if self.fim_prob > 0.0 and rng.random() < self.fim_prob:
            fim_seq = build_fim_sequence(header, window_bars, self.seq_len, self.tok_ids, rng)
            if fim_seq is not None:
                return fim_seq

        # Standard TASK_CONT bar-aligned window keeping global header
        budget = self.seq_len - len(header) - 1  # reserve 1 for EOS
        out = list(header)
        used = 0
        reached_end = True
        for b in window_bars:
            if used + len(b) > budget:
                reached_end = False
                break
            out.extend(b)
            used += len(b)
        if reached_end and (start_bar + len(window_bars) == len(bar_slices)):
            out.append(self.tok_ids["EOS"])
        elif len(out) == len(header):
            # Fallback if single bar exceeds budget
            out.extend(window_bars[0][:budget])
        return out

    def _augment_harmonia(self, seq: list[int], rng: random.Random) -> list[int]:
        # 1. Simultaneous +/-5 semitone transposition via Rust PyO3 (Pitch + Key_* + Chord_*)
        lo, hi = chordacraft_core.safe_transposition_bounds(seq)
        if lo < hi:
            shift = rng.randint(lo, hi)
            if shift != 0:
                seq = list(chordacraft_core.transpose_harmonia(seq, shift, False))
        # 2. Tempo +/-1 bin jitter on header index 5
        if len(seq) > 5 and self.tempo_min_id <= seq[5] <= self.tempo_max_id:
            delta = rng.choice((-1, 0, 1))
            seq[5] = max(self.tempo_min_id, min(self.tempo_max_id, seq[5] + delta))
        return seq

    def _build_single_sample(self, idx: int, rng: random.Random, budget: int) -> list[int]:
        off = int(self.offsets[idx])
        length = int(self.lengths[idx])
        raw_seq = self.mem[off : off + length].astype(np.int64).tolist()
        orig_seq_len = self.seq_len
        self.seq_len = budget
        try:
            seq = self._slice_bar_aligned(raw_seq, rng)
        finally:
            self.seq_len = orig_seq_len
        if self.augment:
            seq = self._augment_harmonia(seq, rng)
        return seq[:budget]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train" and self.augment:
            rng = random.Random()
        else:
            rng = random.Random(self.base_seed + idx)

        seq = self._build_single_sample(idx, rng, self.seq_len)

        # Bar-aligned sequence packing (train only) to raise valid-token density & enable zero-pad SDPA
        if self.pack_sequences and len(self.offsets) > 1:
            n_items = len(self.offsets)
            packs = 0
            while len(seq) < self.seq_len - 96 and packs < 6:
                rem = self.seq_len - len(seq)
                extra_idx = rng.randrange(n_items)
                extra = self._build_single_sample(extra_idx, rng, rem)
                if not extra:
                    break
                seq.extend(extra)
                packs += 1

        seq = seq[: self.seq_len]
        pad_len = self.seq_len - len(seq)
        input_ids = seq + [self.tok_ids["PAD"]] * pad_len
        attn_mask = [1] * len(seq) + [0] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }


class GrooveShardDataset(Dataset):
    """Memory-mapped uint16 Groove dataset with +/-8% velocity jitter (no pitch transposition)."""

    def __init__(
        self,
        shards_dir: Path | str,
        split: str = "train",
        seq_len: int = 1024,
        velocity_jitter_pct: float = 0.08,
        augment: bool = True,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.split = split
        self.seq_len = int(seq_len)
        self.velocity_jitter_pct = float(velocity_jitter_pct)
        self.augment = bool(augment and split == "train")

        meta = load_vocab_meta(vocab_path)
        tokens = meta["groove_tokens"]
        self.pad_id = tokens.index("PAD")
        self.bos_id = tokens.index("BOS")
        self.eos_id = tokens.index("EOS")
        vel_indices = [i for i, t in enumerate(tokens) if t.startswith("Vel_")]
        self.vel_min_id = min(vel_indices)
        self.vel_max_id = max(vel_indices)
        self.vel_centers = meta["groove_velocity_centers"]

        self.bin_path = self.shards_dir / f"groove_{split}.bin"
        self._mem: np.memmap | None = None
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Missing Groove shard: {self.bin_path}")

        # Locate BOS..EOS segment boundaries once on init (close temporary memmap immediately)
        init_mem = np.memmap(self.bin_path, dtype="<u2", mode="r")
        arr = np.asarray(init_mem)
        bos_positions = np.flatnonzero(arr == self.bos_id)
        spans: list[tuple[int, int]] = []
        for i, start in enumerate(bos_positions):
            end = int(bos_positions[i + 1]) if i + 1 < len(bos_positions) else len(arr)
            if end > start + 2:
                spans.append((int(start), end))
        del init_mem
        self.spans = spans

    @property
    def mem(self) -> np.memmap:
        if self._mem is None:
            self._mem = np.memmap(self.bin_path, dtype="<u2", mode="r")
        return self._mem

    def __len__(self) -> int:
        return len(self.spans)

    def _jitter_velocity(self, seq: list[int], rng: random.Random) -> list[int]:
        if self.velocity_jitter_pct <= 0.0:
            return seq
        lo = 1.0 - self.velocity_jitter_pct
        hi = 1.0 + self.velocity_jitter_pct
        out = list(seq)
        for i, tok in enumerate(out):
            if self.vel_min_id <= tok <= self.vel_max_id:
                v_bin = tok - self.vel_min_id
                center = self.vel_centers[v_bin]
                jittered = max(1, min(127, int(round(center * rng.uniform(lo, hi)))))
                new_bin = min(15, max(0, (jittered - 1) // 8))
                out[i] = self.vel_min_id + new_bin
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start, end = self.spans[idx]
        seq = self.mem[start:end].astype(np.int64).tolist()[: self.seq_len]
        if self.augment:
            seq = self._jitter_velocity(seq, random.Random())

        pad_len = self.seq_len - len(seq)
        input_ids = seq + [self.pad_id] * pad_len
        attn_mask = [1] * len(seq) + [0] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }
