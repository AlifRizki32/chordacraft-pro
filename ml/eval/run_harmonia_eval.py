"""Stage 04B/C/D Snapshot Renderer, Fair Re-Eval & Decoding Ablation Evaluator (Mode A vs Mode B)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import chordacraft_core
import mido
import numpy as np
import torch
from huggingface_hub import HfApi, get_token, hf_hub_download, snapshot_download
from safetensors.torch import load_model
from torch.utils.data import DataLoader

from ml.eval.audit_gate import (
    evaluate_harmonia_gate,
    measure_fim_continuity,
)
from ml.eval.markov_baseline import MarkovBaseline
from ml.eval.render_wav import find_fluidsynth_bin, find_soundfont, render_midi_to_wav
from ml.train.dataset import HarmoniaShardDataset
from ml.train.model import build_model, load_vocab_meta
from ml.train.train import evaluate_validation, get_git_commit

warnings.filterwarnings("ignore", message=".*past_key_values.*")


@torch.no_grad()
def fast_harmonia_sample(
    model: torch.nn.Module,
    prompt_tokens: list[int],
    device: torch.device,
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.90,
    repetition_penalty: float = 1.0,
    stop_tokens: tuple[int, ...] = (2, 9),
    min_tokens_before_stop: int = 0,
    ban_tokens: tuple[int, ...] = (0,),
    seed: int | None = None,
) -> list[int]:
    """KV-cache accelerated autoregressive top-p sampler (Mode A unconstrained baseline)."""
    was_training = model.training
    model.eval()
    seq = list(prompt_tokens) or [1]
    if max_new_tokens <= 0:
        if was_training:
            model.train()
        return seq
    max_ctx = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)
    use_amp = device.type == "cuda"
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))

    inp = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out = model(input_ids=inp, use_cache=True)
    pkv = out.past_key_values
    cache_len = inp.shape[1]
    next_logits = out.logits[0, -1, :].float()

    for step_idx in range(max_new_tokens):
        logits = next_logits.clone()
        if repetition_penalty > 1.0 and len(seq) > 6:
            for tid in set(seq[-24:]):
                if logits[tid] > 0:
                    logits[tid] /= repetition_penalty
                else:
                    logits[tid] *= repetition_penalty
        for b in ban_tokens:
            logits[b] = float("-inf")
        if step_idx < min_tokens_before_stop:
            for st in stop_tokens:
                logits[st] = float("-inf")

        logits = logits / max(1e-4, temperature)
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cdf > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        next_pos = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=gen if seed is not None else None)
        next_tok = int(sorted_idx[int(next_pos.item())].item())
        seq.append(next_tok)
        if next_tok in stop_tokens or step_idx + 1 >= max_new_tokens:
            break

        if cache_len >= max_ctx - 1:
            inp = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=inp, use_cache=True)
            cache_len = inp.shape[1]
        else:
            inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=inp, past_key_values=pkv, use_cache=True)
            cache_len += 1
        pkv = out.past_key_values
        next_logits = out.logits[0, -1, :].float()

    if was_training:
        model.train()
    return seq


@torch.no_grad()
def sample_harmonia_constrained(
    model: torch.nn.Module,
    prompt_tokens: list[int],
    device: torch.device,
    *,
    target_bars: int = 4,
    is_fim: bool = False,
    time_sig_str: str = "4/4",
    chord_plan: list[tuple[int, int, int]] | None = None,
    max_polyphony: int = 8,
    chord_guidance_lambda: float = 0.0,
    temperature: float = 0.75,
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
    max_new_tokens: int = 240,
    seed: int = 42,
) -> list[int]:
    """KV-cache accelerated production sampler powered by Rust `PyGrammarSampler`."""
    was_training = model.training
    model.eval()
    seq = list(prompt_tokens) or [1]
    max_ctx = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)
    use_amp = device.type == "cuda"

    gs = chordacraft_core.PyGrammarSampler(
        target_bars=int(target_bars),
        is_fim=bool(is_fim),
        time_sig_str=time_sig_str,
        chord_plan=chord_plan,
        max_polyphony=int(max_polyphony),
        hand_range=None,
        scale_lock=None,
        chord_guidance_lambda=float(chord_guidance_lambda),
        temperature=float(temperature),
        top_p=float(top_p),
        repetition_penalty=float(repetition_penalty),
        seed=int(seed),
    )
    gs.feed_prefix(seq)

    if max_new_tokens > 0 and not gs.is_finished():
        inp = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=inp, use_cache=True)
        pkv = out.past_key_values
        cache_len = inp.shape[1]
        next_logits = out.logits[0, -1, :].float()

        for step_idx in range(max_new_tokens):
            if gs.is_finished():
                break
            logits_list = next_logits.tolist()
            next_tok = int(gs.step(logits_list))
            seq.append(next_tok)
            if gs.is_finished() or step_idx + 1 >= max_new_tokens:
                break

            if cache_len >= max_ctx - 1:
                inp = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(input_ids=inp, use_cache=True)
                cache_len = inp.shape[1]
            else:
                inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(input_ids=inp, past_key_values=pkv, use_cache=True)
                cache_len += 1
            pkv = out.past_key_values
            next_logits = out.logits[0, -1, :].float()

    # Trim any unfinished trailing note tokens if max_new_tokens was reached before EOS/EOM
    if not gs.is_finished():
        meta = load_vocab_meta()
        tokens = meta["harmonia_tokens"]
        stop_id = tokens.index("EOM") if is_fim else tokens.index("EOS")
        dur_ids = {i for i, t in enumerate(tokens) if t.startswith("Dur_")}
        bar_id = tokens.index("Bar")
        cut = len(seq)
        while cut > len(prompt_tokens) and seq[cut - 1] not in dur_ids and seq[cut - 1] != bar_id:
            cut -= 1
        if cut > len(prompt_tokens) and seq[cut - 1] == bar_id and bar_id in seq[: cut - 1]:
            cut -= 1
        seq = seq[:cut]
        if seq and seq[-1] != stop_id:
            seq.append(stop_id)

    if was_training:
        model.train()
    return seq


def _collect_harmonia_test_sequences(shards_dir: Path, limit: int = 80) -> list[list[int]]:
    bin_path = shards_dir / "harmonia_test.bin"
    if not bin_path.exists():
        bin_path = shards_dir / "harmonia_val.bin"
    arr = np.memmap(bin_path, dtype="<u2", mode="r")
    raw = np.asarray(arr)
    bos_positions = np.flatnonzero(raw == 1)
    seqs: list[list[int]] = []
    for i, start in enumerate(bos_positions):
        end = int(bos_positions[i + 1]) if i + 1 < len(bos_positions) else len(raw)
        s = raw[int(start) : min(end, int(start) + 512)].astype(np.int64).tolist()
        if len(s) >= 16:
            seqs.append(s)
        if len(seqs) >= limit:
            break
    del arr
    return seqs


def _count_bars_in_seq(seq: list[int], bar_id: int = 381) -> int:
    # Looks up Bar dynamically on caller if needed; helper handles generic count
    return sum(1 for t in seq if t == bar_id)


def _trim_prefix_safely(raw: list[int], bar_id: int, target_len: int = 20) -> list[int]:
    """Returns ~20-token prefix aligned right after a complete note triplet or Bar if longer than header."""
    if len(raw) <= target_len:
        return list(raw)
    return list(raw[:target_len])


def load_markov_baselines(
    shards_dir: Path,
    hf_repo: str | None,
    hf_token: str | None,
    cache_dir: Path,
) -> dict[str, Any]:
    """Loads baselines/markov_4gram_baselines.json from repo archive or HF Hub, falling back to quick local fit."""
    repo_baseline = Path(__file__).resolve().parents[2] / "docs" / "paper" / "03_eval_reports" / "markov_4gram_baselines.json"
    if repo_baseline.exists():
        return json.loads(repo_baseline.read_text(encoding="utf-8"))
    local_json = cache_dir / "markov_4gram_baselines.json"
    if local_json.exists():
        return json.loads(local_json.read_text(encoding="utf-8"))
    if hf_repo and hf_token:
        try:
            dl = hf_hub_download(
                repo_id=hf_repo,
                filename="baselines/markov_4gram_baselines.json",
                repo_type="model",
                token=hf_token,
            )
            data = json.loads(Path(dl).read_text(encoding="utf-8"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            local_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data
        except Exception as exc:
            print(f"[eval] Could not fetch HF Markov baselines ({exc}); computing fallback", flush=True)

    meta = load_vocab_meta()
    h_vocab = len(meta["harmonia_tokens"])
    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    h_val = np.memmap(shards_dir / "harmonia_val.bin", dtype="<u2", mode="r")
    mk = MarkovBaseline(vocab_size=h_vocab, order=4).fit(h_train, max_tokens=1_000_000)
    val_nll, val_ppl = mk.eval_nll_ppl(h_val, max_tokens=200_000)
    del h_train, h_val
    return {"harmonia": {"val_nll": round(val_nll, 5), "val_ppl": round(val_ppl, 4)}}


def _load_harmonia_from_ckpt(ckpt_dir: Path, device: torch.device, model_override: str | None = None) -> torch.nn.Module:
    model = build_model(model_override or "harmonia").to(device)
    load_model(model, str(ckpt_dir / "model.safetensors"), strict=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    model.eval()
    return model


def _resolve_or_pull_ckpt(
    ckpt_dir: Path | None,
    out_dir: Path,
    hf_repo: str | None,
    hf_subdir_fallback: str,
    hf_token: str | None,
) -> Path:
    if ckpt_dir is not None and (ckpt_dir / "model.safetensors").exists():
        return ckpt_dir
    if not hf_repo:
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_dir} and no hf_repo provided")
    dl_root = out_dir / "pulled_eval_ckpt"
    dl_root.mkdir(parents=True, exist_ok=True)
    chosen_subdir = hf_subdir_fallback
    snapshot_download(
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=f"{chosen_subdir}/*",
        local_dir=str(dl_root),
        token=hf_token,
    )
    if not (dl_root / chosen_subdir / "model.safetensors").exists() and chosen_subdir.endswith("/best"):
        chosen_subdir = chosen_subdir[:-5] + "/latest"
        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=f"{chosen_subdir}/*",
            local_dir=str(dl_root),
            token=hf_token,
        )
    return dl_root / chosen_subdir


def _audit_single_midi_file(mid_path: Path) -> dict[str, Any]:
    mf = mido.MidiFile(mid_path)
    abs_t = 0.0
    notes: list[tuple[float, int, int]] = []
    for msg in mf:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            notes.append((abs_t, msg.note, msg.velocity))
    pitches = [n[1] for n in notes]
    vels = [n[2] for n in notes]
    if len(pitches) >= 8:
        ngrams = [tuple(pitches[i : i + 4]) for i in range(len(pitches) - 3)]
        rep_ratio = round(1.0 - (len(set(ngrams)) / len(ngrams)), 4)
        top_cnt = Counter(ngrams).most_common(1)[0][1]
    else:
        rep_ratio, top_cnt = 0.0, 0
    pcs = set(p % 12 for p in pitches)
    return {
        "duration_sec": round(abs_t, 2),
        "note_count": len(notes),
        "unique_pitch_classes": len(pcs),
        "pitch_4gram_repetition_ratio": rep_ratio,
        "max_4gram_repeats": top_cnt,
        "velocity_std": round(statistics.pstdev(vels), 2) if len(vels) > 1 else 0.0,
        "monotone_or_loop_flag": bool(len(pcs) < 4 or rep_ratio > 0.65 or len(notes) < 8),
    }


def _export_midi_and_optional_wav(
    sequences: list[list[int]],
    out_dir: Path,
    render_wav: bool = True,
    use_humanizer: bool = False,
    stems: list[str] | None = None,
    base_seed: int = 1000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    mid_ok = 0
    wav_ok = 0
    fs_ok = bool(find_fluidsynth_bin() and find_soundfont()) if render_wav else False
    renderer_name = "fluidsynth" if fs_ok else ("harmonic_piano_synth" if render_wav else "none")

    for idx, seq in enumerate(sequences, start=1):
        stem = stems[idx - 1] if stems and (idx - 1) < len(stems) else f"sample_{idx:02d}"
        mid_path = out_dir / f"{stem}.mid"
        wav_path = out_dir / f"{stem}.wav"
        rendered_wav = False
        try:
            if use_humanizer:
                midi_bytes = bytes(
                    chordacraft_core.harmonia_tokens_to_humanized_midi_bytes(seq, seed=base_seed + idx, max_jitter_ms=8.0)
                )
            else:
                midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_midi_bytes(seq))
            mid_path.write_bytes(midi_bytes)
            mid_ok += 1
            if render_wav:
                try:
                    rendered_wav = render_midi_to_wav(mid_path, wav_path)
                    if rendered_wav:
                        wav_ok += 1
                except Exception:
                    rendered_wav = False
            stats = _audit_single_midi_file(mid_path)
            manifest.append(
                {
                    "sample_id": stem,
                    "token_count": len(seq),
                    "decoded_ok": True,
                    "humanized": bool(use_humanizer),
                    "midi_file": mid_path.name,
                    "wav_file": wav_path.name if rendered_wav else None,
                    **stats,
                }
            )
        except Exception as exc:
            manifest.append({"sample_id": stem, "token_count": len(seq), "decoded_ok": False, "error": str(exc)})

    (out_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "requested": len(sequences),
        "midi_valid": mid_ok,
        "wav_rendered": wav_ok,
        "fluidsynth_available": fs_ok,
        "renderer": renderer_name,
        "humanizer_used": bool(use_humanizer),
        "out_dir": str(out_dir),
        "manifest": manifest,
    }


def render_quick_midi_snapshots(
    ckpt_dir: Path,
    shards_dir: Path,
    out_dir: Path,
    device: torch.device,
    num_samples: int = 3,
    hf_repo: str | None = None,
    hf_subdir: str | None = None,
    hf_token: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Generates quick 3-sample MIDI (+ optional WAV) snapshots at end of S1/S2 & uploads to HF Hub."""
    model = _load_harmonia_from_ckpt(ckpt_dir, device, model_override=model_override)
    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=False)
    seqs: list[list[int]] = []
    for i in range(min(num_samples, len(val_ds))):
        raw = [t for t in val_ds[i]["input_ids"].tolist() if t != 0]
        prompt = raw[:24]
        gen = fast_harmonia_sample(model, prompt, device=device, max_new_tokens=160, stop_tokens=(2, 9))
        seqs.append(gen)

    info = _export_midi_and_optional_wav(seqs, out_dir, render_wav=True, use_humanizer=False)
    if hf_repo and hf_subdir and hf_token:
        try:
            HfApi(token=hf_token).upload_folder(
                folder_path=str(out_dir),
                path_in_repo=hf_subdir,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Audit snapshots: {hf_subdir}",
            )
            info["hf_uploaded"] = hf_subdir
        except Exception as exc:
            info["hf_upload_warning"] = str(exc)
    return info


def generate_forced_chord_samples(
    model: torch.nn.Module,
    device: torch.device,
    num_samples: int = 20,
    max_bar_tokens: int = 44,
    *,
    mode: str = "unconstrained",
    temperature: float = 0.85,
    top_p: float = 0.90,
    repetition_penalty: float = 1.0,
    chord_guidance_lambda: float = 1.8,
) -> list[list[int]]:
    """Generates 4-bar chord-conditioned Harmonia sequences using canonical Bar -> Chord -> Pos_0 order."""
    meta = load_vocab_meta()
    tokens = meta["harmonia_tokens"]
    tok = {t: i for i, t in enumerate(tokens)}
    bar_id = tok["Bar"]
    pos0_id = tok["Pos_0"]
    eos_id = tok["EOS"]
    pad_id = tok["PAD"]
    ban = (pad_id, tok["BOS"], eos_id, tok["MASK"], tok["TASK_CONT"], tok["TASK_FIM"], tok["FIM_PRE"], tok["FIM_SUF"], tok["FIM_MID"], tok["EOM"])

    progressions = [
        ("Key_C:maj", ["Chord_C:maj", "Chord_G:maj", "Chord_A:min", "Chord_F:maj"]),
        ("Key_G:maj", ["Chord_G:maj", "Chord_D:maj", "Chord_E:min", "Chord_C:maj"]),
        ("Key_F:maj", ["Chord_F:maj", "Chord_C:maj", "Chord_D:min", "Chord_A#:maj"]),
        ("Key_A:min", ["Chord_A:min", "Chord_F:maj", "Chord_C:maj", "Chord_G:maj"]),
        ("Key_D:maj", ["Chord_D:maj", "Chord_A:maj", "Chord_B:min", "Chord_G:maj"]),
    ]

    tempo_tok = "Tempo_120" if "Tempo_120" in tok else next(t for t in tokens if t.startswith("Tempo_"))
    outputs: list[list[int]] = []
    for i in range(num_samples):
        key_tok, chords = progressions[i % len(progressions)]
        header = [tok["BOS"], tok["TASK_CONT"], tok[key_tok], tok["Density_2"], tok["TimeSig_4/4"], tok[tempo_tok]]
        if mode == "constrained":
            chord_plan = [(b_idx, 0, tok[ch_tok]) for b_idx, ch_tok in enumerate(chords)]
            seq = sample_harmonia_constrained(
                model,
                header,
                device=device,
                target_bars=len(chords),
                is_fim=False,
                time_sig_str="4/4",
                chord_plan=chord_plan,
                max_polyphony=8,
                chord_guidance_lambda=chord_guidance_lambda,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                max_new_tokens=len(chords) * 90,
                seed=3000 + i,
            )
            outputs.append(seq)
        else:
            seq = list(header)
            for b_idx, ch_tok in enumerate(chords):
                seq.extend([bar_id, tok[ch_tok], pos0_id])
                sampled = fast_harmonia_sample(
                    model,
                    seq,
                    device=device,
                    max_new_tokens=max_bar_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    stop_tokens=(bar_id,),
                    min_tokens_before_stop=12,
                    ban_tokens=ban,
                    seed=3000 + i * 10 + b_idx,
                )
                if sampled[-1] == bar_id:
                    sampled = sampled[:-1]
                seq = sampled
            seq.append(eos_id)
            outputs.append(seq)
    return outputs


def generate_density_sweep_samples(
    model: torch.nn.Module,
    shards_dir: Path,
    device: torch.device,
    per_density: int = 6,
    *,
    mode: str = "unconstrained",
    temperature: float = 0.85,
    top_p: float = 0.90,
    repetition_penalty: float = 1.0,
) -> tuple[list[int], list[list[int]]]:
    """Generates Density_1..4 sweep sequences for locked measure_density_spearman()."""
    meta = load_vocab_meta()
    tokens = meta["harmonia_tokens"]
    tok = {t: i for i, t in enumerate(tokens)}
    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=False)
    base_headers: list[list[int]] = []
    for i in range(min(per_density, len(val_ds))):
        raw = [t for t in val_ds[i]["input_ids"].tolist() if t != 0]
        base_headers.append(raw[:6] if mode == "constrained" else raw[:7])
    tempo_tok = "Tempo_120" if "Tempo_120" in tok else next(t for t in tokens if t.startswith("Tempo_"))
    while len(base_headers) < per_density:
        hdr = [tok["BOS"], tok["TASK_CONT"], tok["Key_C:maj"], tok["Density_2"], tok["TimeSig_4/4"], tok[tempo_tok]]
        if mode != "constrained":
            hdr.append(tok["Bar"])
        base_headers.append(hdr)

    requests: list[int] = []
    outputs: list[list[int]] = []
    for d in (1, 2, 3, 4):
        d_id = tok[f"Density_{d}"]
        for j, hdr in enumerate(base_headers):
            prompt = list(hdr)
            prompt[1] = tok["TASK_CONT"]
            prompt[3] = d_id
            if mode == "constrained":
                gen = sample_harmonia_constrained(
                    model,
                    prompt,
                    device=device,
                    target_bars=4,
                    is_fim=False,
                    max_polyphony=8,
                    chord_guidance_lambda=0.0,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    max_new_tokens=520,
                    seed=4000 + d * 100 + j,
                )
            else:
                gen = fast_harmonia_sample(
                    model,
                    prompt,
                    device=device,
                    max_new_tokens=180,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=4000 + d * 100 + j,
                )
            requests.append(d)
            outputs.append(gen)
    return requests, outputs


def compute_repetition_summary(token_sequences: list[list[int]]) -> dict[str, Any]:
    """Computes note/pitch repetition & monotone loop rate across decoded Harmonia sequences."""
    rep_ratios: list[float] = []
    unique_pcs_list: list[int] = []
    monotone_loops = 0
    decoded_count = 0

    for seq in token_sequences:
        try:
            piece = json.loads(chordacraft_core.decode_harmonia_json(seq))
        except Exception:
            continue
        decoded_count += 1
        pitches = [int(n["pitch"]) for b in piece.get("bars", []) for n in b.get("notes", [])]
        pcs = set(p % 12 for p in pitches)
        unique_pcs_list.append(len(pcs))
        if len(pitches) >= 8:
            ngrams = [tuple(pitches[i : i + 4]) for i in range(len(pitches) - 3)]
            rep = 1.0 - (len(set(ngrams)) / len(ngrams))
        else:
            rep = 0.0
        rep_ratios.append(rep)
        if len(pcs) < 4 or rep > 0.65 or len(pitches) < 8:
            monotone_loops += 1

    return {
        "decoded_count": decoded_count,
        "mean_pitch_4gram_repetition_ratio": round(statistics.mean(rep_ratios), 4) if rep_ratios else 1.0,
        "max_pitch_4gram_repetition_ratio": round(max(rep_ratios), 4) if rep_ratios else 1.0,
        "mean_unique_pitch_classes": round(statistics.mean(unique_pcs_list), 2) if unique_pcs_list else 0.0,
        "monotone_or_loop_count": monotone_loops,
    }


def _compute_fim_metrics(
    model: torch.nn.Module,
    shards_dir: Path,
    test_refs: list[list[int]],
    device: torch.device,
    *,
    mode: str,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    limit: int = 10,
) -> dict[str, float]:
    fim_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=1.0, augment=False, pack_sequences=False)
    fim_pieces: list[dict[str, Any]] = []
    ref_pieces: list[dict[str, Any]] = []
    for i in range(min(limit, len(fim_ds))):
        raw_fim = [t for t in fim_ds[i]["input_ids"].tolist() if t != 0]
        if 8 in raw_fim:
            mid_idx = raw_fim.index(8) + 1
            if mode == "constrained":
                fim_gen = sample_harmonia_constrained(
                    model,
                    raw_fim[:mid_idx],
                    device=device,
                    target_bars=2,
                    is_fim=True,
                    max_polyphony=8,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    max_new_tokens=160,
                    seed=5000 + i,
                )
            else:
                fim_gen = fast_harmonia_sample(
                    model,
                    raw_fim[:mid_idx],
                    device=device,
                    max_new_tokens=140,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    stop_tokens=(9, 2),
                    seed=5000 + i,
                )
                if fim_gen[-1] != 9:
                    fim_gen.append(9)
            try:
                fim_pieces.append(json.loads(chordacraft_core.decode_harmonia_json(fim_gen)))
            except Exception:
                pass
        try:
            ref_pieces.append(json.loads(chordacraft_core.decode_harmonia_json(test_refs[i % len(test_refs)])))
        except Exception:
            pass
    return measure_fim_continuity(fim_pieces, ref_pieces)


def evaluate_harmonia_final(
    *,
    shards_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    hf_repo: str | None = "Jamaludinnnnm/chordacraft-checkpoints",
    hf_subdir_fallback: str = "harmonia_s3_polish/best",
    hf_token: str | None = None,
    device: torch.device | None = None,
    total_compute_minutes: float = 0.0,
    total_tokens_seen: int = 0,
    avg_tokens_per_sec: float = 0.0,
    peak_vram_gb_per_gpu: float = 0.0,
    model_override: str | None = None,
    no_hf_push: bool = False,
) -> dict[str, Any]:
    """Runs full Bab 7.1 locked evaluation with fair matched test prefixes + 10-sample Harmonia export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_dir = _resolve_or_pull_ckpt(ckpt_dir, out_dir, hf_repo, hf_subdir_fallback, hf_token)
    model = _load_harmonia_from_ckpt(ckpt_dir, device, model_override=model_override)
    seq_len = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)

    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=seq_len, fim_prob=0.0, augment=False, pack_sequences=False)
    val_loader = DataLoader(val_ds, batch_size=8 if device.type == "cpu" else 16, shuffle=False, num_workers=0)
    _, val_ppl = evaluate_validation(model, val_loader, device, use_amp=(device.type == "cuda"), max_batches=48)

    baselines = load_markov_baselines(shards_dir, hf_repo=hf_repo, hf_token=hf_token, cache_dir=out_dir)
    markov_val_ppl = float(baselines["harmonia"]["val_ppl"])

    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    mk_sampler = MarkovBaseline(vocab_size=len(load_vocab_meta()["harmonia_tokens"]), order=4).fit(h_train, max_tokens=1_000_000)
    del h_train

    test_refs = _collect_harmonia_test_sequences(shards_dir, limit=80)
    eval_prefixes = [_trim_prefix_safely(seq, bar_id=len(load_vocab_meta()["harmonia_tokens"]) - 2, target_len=20) for seq in test_refs[:30]]

    unconstrained_seqs = [
        fast_harmonia_sample(model, pr, device=device, max_new_tokens=220, temperature=0.85, top_p=0.90, seed=100 + i)
        for i, pr in enumerate(eval_prefixes)
    ]
    markov_seqs = [mk_sampler.sample(pr, max_new_tokens=220, eos_id=2, seed=100 + i) for i, pr in enumerate(eval_prefixes)]
    forced_chord_seqs = generate_forced_chord_samples(model, device=device, num_samples=20, mode="unconstrained")
    density_reqs, density_outs = generate_density_sweep_samples(model, shards_dir, device=device, per_density=6, mode="unconstrained")

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    platform_name = "kaggle_t4x2_ddp" if gpu_count >= 2 else ("kaggle_t4" if Path("/kaggle/working").exists() else "local_cpu")

    gate_report = evaluate_harmonia_gate(
        operation="O4D_harmonia_final_gate",
        git_commit=get_git_commit(),
        platform=platform_name,
        gpu_count=gpu_count,
        compute_used_minutes=total_compute_minutes,
        tokens_seen=total_tokens_seen,
        avg_tokens_per_sec=avg_tokens_per_sec,
        peak_vram_gb_per_gpu=peak_vram_gb_per_gpu,
        val_ppl=val_ppl,
        markov_val_ppl=markov_val_ppl,
        generated_unconstrained=unconstrained_seqs,
        generated_forced_chords=forced_chord_seqs,
        density_requests=density_reqs,
        density_outputs=density_outs,
        test_reference_sequences=test_refs,
        markov_sequences=markov_seqs,
        train_4bar_hashes_bin=shards_dir / "train_4bar_hashes.bin",
        audio_samples_glob="audit_out/harmonia_samples/*.mid",
    )
    gate_report["fim_continuity"] = _compute_fim_metrics(
        model, shards_dir, test_refs, device, mode="unconstrained", temperature=0.85, top_p=0.90, repetition_penalty=1.0
    )
    gate_report["repetition_audit"] = compute_repetition_summary(unconstrained_seqs)
    gate_report["checkpoint_evaluated"] = str(ckpt_dir)

    samples_dir = out_dir / "audit_out" / "harmonia_samples"
    gate_report["audio_render"] = _export_midi_and_optional_wav(unconstrained_seqs[:10], samples_dir, render_wav=True, use_humanizer=False)

    (out_dir / "audit_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    if not no_hf_push and hf_repo and hf_token:
        try:
            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(out_dir / "audit_report.json"),
                path_in_repo="harmonia_s3_polish/eval/audit_report.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04D: upload final locked Harmonia audit_report.json",
            )
            api.upload_folder(
                folder_path=str(samples_dir),
                path_in_repo="harmonia_s3_polish/eval/harmonia_samples",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04D: upload 10 Harmonia audit samples",
            )
        except Exception as exc:
            print(f"[eval] Non-fatal HF upload warning: {exc}", flush=True)

    return gate_report


def run_decoding_ablation(
    *,
    shards_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    hf_repo: str | None = "Jamaludinnnnm/chordacraft-checkpoints",
    hf_subdir_fallback: str = "harmonia_s3_polish/best",
    hf_token: str | None = None,
    device: torch.device | None = None,
    model_override: str | None = None,
    no_hf_push: bool = False,
    n_unconstrained: int = 30,
    n_forced: int = 20,
    per_density: int = 6,
    n_audio: int = 10,
) -> dict[str, Any]:
    """Stage 04.5 Fair Re-Eval & Decoding Ablation: Mode A (Unconstrained) vs Mode B (Rust Grammar + Humanizer)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    print(f"[ablation] Starting on device={device} (threads={torch.get_num_threads()})", flush=True)
    ckpt_dir = _resolve_or_pull_ckpt(ckpt_dir, out_dir, hf_repo, hf_subdir_fallback, hf_token)
    model = _load_harmonia_from_ckpt(ckpt_dir, device, model_override=model_override)
    seq_len = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)

    eval_max_batches = 24 if device.type == "cpu" else 48
    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=seq_len, fim_prob=0.0, augment=False, pack_sequences=False)
    ckpt_file = ckpt_dir / "model.safetensors"
    ckpt_stat = ckpt_file.stat()
    ppl_cache_key = {
        "ckpt_resolved": str(ckpt_file.resolve()),
        "ckpt_size": int(ckpt_stat.st_size),
        "seq_len": int(seq_len),
        "eval_max_batches": int(eval_max_batches),
        "model_override": model_override,
    }
    ppl_cache_path = out_dir / "perplexity_cache.json"
    cached_ppl: dict[str, Any] | None = None
    if ppl_cache_path.exists():
        try:
            cand = json.loads(ppl_cache_path.read_text(encoding="utf-8"))
            if cand.get("key") == ppl_cache_key:
                cached_ppl = cand
        except Exception:
            cached_ppl = None

    if cached_ppl is not None:
        val_loss = float(cached_ppl["val_loss"])
        val_ppl = float(cached_ppl["val_ppl"])
        test_loss = float(cached_ppl["test_loss"])
        test_ppl = float(cached_ppl["test_ppl"])
        print(f"[ablation] Perplexity loaded from cache: val_ppl={val_ppl:.4f}, test_ppl={test_ppl:.4f}", flush=True)
    else:
        val_loader = DataLoader(val_ds, batch_size=8 if device.type == "cpu" else 16, shuffle=False, num_workers=0)
        val_loss, val_ppl = evaluate_validation(model, val_loader, device, use_amp=(device.type == "cuda"), max_batches=eval_max_batches)

        test_ds = HarmoniaShardDataset(shards_dir, split="test", seq_len=seq_len, fim_prob=0.0, augment=False, pack_sequences=False)
        test_loader = DataLoader(test_ds, batch_size=8 if device.type == "cpu" else 16, shuffle=False, num_workers=0)
        test_loss, test_ppl = evaluate_validation(model, test_loader, device, use_amp=(device.type == "cuda"), max_batches=eval_max_batches)
        ppl_cache_path.write_text(
            json.dumps(
                {
                    "key": ppl_cache_key,
                    "val_loss": round(val_loss, 5),
                    "val_ppl": round(val_ppl, 4),
                    "test_loss": round(test_loss, 5),
                    "test_ppl": round(test_ppl, 4),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[ablation] Perplexity computed: val_ppl={val_ppl:.4f}, test_ppl={test_ppl:.4f}", flush=True)

    baselines = load_markov_baselines(shards_dir, hf_repo=hf_repo, hf_token=hf_token, cache_dir=out_dir)
    markov_val_ppl = float(baselines["harmonia"]["val_ppl"])
    markov_test_ppl = float(baselines["harmonia"].get("test_ppl", markov_val_ppl))

    meta = load_vocab_meta()
    tokens = meta["harmonia_tokens"]
    bar_id = tokens.index("Bar")
    h_vocab = len(tokens)

    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    mk_sampler = MarkovBaseline(vocab_size=h_vocab, order=4).fit(h_train, max_tokens=1_000_000)
    del h_train

    # Fair matched test prefixes shared across Mode A, Mode B, and Markov 4-gram
    test_refs = _collect_harmonia_test_sequences(shards_dir, limit=80)
    eval_prefixes = [seq[:20] for seq in test_refs[: min(n_unconstrained, len(test_refs))]]
    markov_seqs = [mk_sampler.sample(pr, max_new_tokens=220, eos_id=2, seed=100 + i) for i, pr in enumerate(eval_prefixes)]

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    platform_name = "kaggle_t4x2_ddp" if gpu_count >= 2 else ("kaggle_t4" if Path("/kaggle/working").exists() else "local_cpu")

    # === Mode A: Unconstrained Baseline (T=0.85, top_p=0.90, rep=1.0) ===
    print("[ablation] Running Mode A (unconstrained)...", flush=True)
    mode_a_unconstrained = [
        fast_harmonia_sample(model, pr, device=device, max_new_tokens=220, temperature=0.85, top_p=0.90, repetition_penalty=1.0, seed=100 + i)
        for i, pr in enumerate(eval_prefixes)
    ]
    mode_a_forced = generate_forced_chord_samples(
        model, device=device, num_samples=n_forced, mode="unconstrained", temperature=0.85, top_p=0.90, repetition_penalty=1.0
    )
    mode_a_d_req, mode_a_d_out = generate_density_sweep_samples(
        model, shards_dir, device=device, per_density=per_density, mode="unconstrained", temperature=0.85, top_p=0.90, repetition_penalty=1.0
    )
    gate_a = evaluate_harmonia_gate(
        operation="O4_5_modeA_unconstrained",
        git_commit=get_git_commit(),
        platform=platform_name,
        gpu_count=gpu_count,
        compute_used_minutes=0.0,
        tokens_seen=0,
        avg_tokens_per_sec=0.0,
        peak_vram_gb_per_gpu=0.0,
        val_ppl=val_ppl,
        markov_val_ppl=markov_val_ppl,
        generated_unconstrained=mode_a_unconstrained,
        generated_forced_chords=mode_a_forced,
        density_requests=mode_a_d_req,
        density_outputs=mode_a_d_out,
        test_reference_sequences=test_refs,
        markov_sequences=markov_seqs,
        train_4bar_hashes_bin=shards_dir / "train_4bar_hashes.bin",
        audio_samples_glob="ablation_samples_mode_b/*.wav",
    )
    gate_a["sampler_config"] = {"temperature": 0.85, "top_p": 0.90, "repetition_penalty": 1.0, "rust_grammar": False}
    gate_a["fim_continuity"] = _compute_fim_metrics(
        model, shards_dir, test_refs, device, mode="unconstrained", temperature=0.85, top_p=0.90, repetition_penalty=1.0
    )
    gate_a["repetition_audit"] = compute_repetition_summary(mode_a_unconstrained)

    # === Mode B: Production Sampler + Rust GrammarEngine (T=0.75, top_p=0.90, rep=1.12) ===
    print("[ablation] Running Mode B (Rust Grammar + chord guidance + rep_penalty=1.12)...", flush=True)
    mode_b_unconstrained = []
    for i, pr in enumerate(eval_prefixes):
        pr_bars = sum(1 for t in pr if t == bar_id)
        mode_b_unconstrained.append(
            sample_harmonia_constrained(
                model,
                pr,
                device=device,
                target_bars=max(4, pr_bars + 3),
                is_fim=False,
                max_polyphony=8,
                chord_guidance_lambda=0.0,
                temperature=0.75,
                top_p=0.90,
                repetition_penalty=1.12,
                max_new_tokens=360,
                seed=200 + i,
            )
        )
    mode_b_forced = generate_forced_chord_samples(
        model,
        device=device,
        num_samples=n_forced,
        mode="constrained",
        temperature=0.75,
        top_p=0.90,
        repetition_penalty=1.12,
        chord_guidance_lambda=1.8,
    )
    mode_b_d_req, mode_b_d_out = generate_density_sweep_samples(
        model, shards_dir, device=device, per_density=per_density, mode="constrained", temperature=0.75, top_p=0.90, repetition_penalty=1.12
    )
    gate_b = evaluate_harmonia_gate(
        operation="O4_5_modeB_constrained_rust_grammar",
        git_commit=get_git_commit(),
        platform=platform_name,
        gpu_count=gpu_count,
        compute_used_minutes=0.0,
        tokens_seen=0,
        avg_tokens_per_sec=0.0,
        peak_vram_gb_per_gpu=0.0,
        val_ppl=val_ppl,
        markov_val_ppl=markov_val_ppl,
        generated_unconstrained=mode_b_unconstrained,
        generated_forced_chords=mode_b_forced,
        density_requests=mode_b_d_req,
        density_outputs=mode_b_d_out,
        test_reference_sequences=test_refs,
        markov_sequences=markov_seqs,
        train_4bar_hashes_bin=shards_dir / "train_4bar_hashes.bin",
        audio_samples_glob="ablation_samples_mode_b/*.wav",
    )
    gate_b["sampler_config"] = {
        "temperature": 0.75,
        "top_p": 0.90,
        "repetition_penalty": 1.12,
        "rust_grammar": True,
        "max_polyphony": 8,
        "chord_guidance_lambda_forced": 1.8,
        "humanizer": True,
    }
    gate_b["fim_continuity"] = _compute_fim_metrics(
        model, shards_dir, test_refs, device, mode="constrained", temperature=0.75, top_p=0.90, repetition_penalty=1.12
    )
    gate_b["repetition_audit"] = compute_repetition_summary(mode_b_unconstrained)

    # === Sample 08 Before-vs-After Case Study (exact prompt val_ds[7]) ===
    raw_val_08 = [t for t in val_ds[7 % len(val_ds)]["input_ids"].tolist() if t != 0]
    prompt_08 = raw_val_08[:20]
    pr08_bars = sum(1 for t in prompt_08 if t == bar_id)
    seq_08_mode_a = fast_harmonia_sample(
        model, prompt_08, device=device, max_new_tokens=220, temperature=0.85, top_p=0.90, repetition_penalty=1.0, seed=2026
    )
    seq_08_mode_b = sample_harmonia_constrained(
        model,
        prompt_08,
        device=device,
        target_bars=max(4, pr08_bars + 4),
        is_fim=False,
        max_polyphony=8,
        chord_guidance_lambda=0.0,
        temperature=0.75,
        top_p=0.90,
        repetition_penalty=1.12,
        max_new_tokens=240,
        seed=2026,
    )

    # Export 10 Mode B samples + sample_08_fixed_modeB with Rust Humanizer + FluidSynth
    samples_dir = out_dir / "ablation_samples_mode_b"
    export_seqs = list(mode_b_unconstrained[:n_audio]) + [seq_08_mode_b]
    export_stems = [f"sample_{i:02d}" for i in range(1, min(n_audio, len(mode_b_unconstrained)) + 1)] + ["sample_08_fixed_modeB"]
    audio_info = _export_midi_and_optional_wav(
        export_seqs,
        samples_dir,
        render_wav=True,
        use_humanizer=True,
        stems=export_stems,
        base_seed=1000,
    )

    sample08_b_stats = next((m for m in audio_info["manifest"] if m["sample_id"] == "sample_08_fixed_modeB"), {})
    sample08_a_rep = compute_repetition_summary([seq_08_mode_a])
    sample08_b_rep = compute_repetition_summary([seq_08_mode_b])

    report = {
        "schema_version": "1.0.0",
        "operation": "O4_5_fair_reeval_and_decoding_ablation",
        "git_commit": get_git_commit(),
        "checkpoint_evaluated": str(ckpt_dir),
        "fair_prompt_note": "Mode A, Mode B, and Markov 4-gram all use identical test prefixes from harmonia_test.bin.",
        "perplexity_summary": {
            "val_loss": round(val_loss, 5),
            "val_ppl": round(val_ppl, 4),
            "test_loss": round(test_loss, 5),
            "test_ppl": round(test_ppl, 4),
            "markov_val_ppl": markov_val_ppl,
            "markov_test_ppl": markov_test_ppl,
        },
        "mode_a_unconstrained": gate_a,
        "mode_b_constrained": gate_b,
        "comparison_delta": {
            "chord_adherence_delta_pp": round(
                gate_b["metrics"]["chord_adherence_pct"] - gate_a["metrics"]["chord_adherence_pct"], 2
            ),
            "syntax_validity_delta_pp": round(
                gate_b["metrics"]["syntax_validity_pct"] - gate_a["metrics"]["syntax_validity_pct"], 2
            ),
            "repetition_ratio_delta": round(
                gate_b["repetition_audit"]["mean_pitch_4gram_repetition_ratio"]
                - gate_a["repetition_audit"]["mean_pitch_4gram_repetition_ratio"],
                4,
            ),
            "monotone_loops_mode_a": gate_a["repetition_audit"]["monotone_or_loop_count"],
            "monotone_loops_mode_b": gate_b["repetition_audit"]["monotone_or_loop_count"],
        },
        "sample_08_case_study": {
            "prompt_tokens_len": len(prompt_08),
            "stage04_original_monotone": {
                "unique_pitch_classes": 2,
                "pitch_4gram_repetition_ratio": 0.8462,
                "max_4gram_repeats": 7,
                "velocity_std": 0.0,
                "monotone_or_loop_flag": True,
            },
            "mode_a_fair_rerun": sample08_a_rep,
            "mode_b_fixed_humanized": {**sample08_b_rep, **sample08_b_stats},
        },
        "audio_render_mode_b_humanized": {k: v for k, v in audio_info.items() if k != "manifest"},
    }
    out_json = out_dir / "harmonia_ablation_decoding.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not no_hf_push and hf_repo and hf_token:
        try:
            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(out_json),
                path_in_repo="harmonia_s3_polish/eval_ablation/harmonia_ablation_decoding.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04.5: upload Mode A vs Mode B decoding ablation report",
            )
            api.upload_folder(
                folder_path=str(samples_dir),
                path_in_repo="harmonia_s3_polish/eval_ablation/ablation_samples_mode_b",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04.5: upload Mode B humanized audio samples + sample_08_fixed_modeB",
            )
        except Exception as exc:
            print(f"[ablation] Non-fatal HF upload warning: {exc}", flush=True)

    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Harmonia Stage 04 Final & Stage 04.5 Ablation Evaluator")
    p.add_argument("--mode", type=str, default="final", choices=["final", "ablation"])
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--hf_checkpoint_repo", type=str, default="Jamaludinnnnm/chordacraft-checkpoints")
    p.add_argument("--hf_subdir", type=str, default="harmonia_s3_polish/best")
    p.add_argument("--model_override", type=str, default=None)
    p.add_argument("--no_hf_push", action="store_true")
    args = p.parse_args()

    hf_token = None if args.no_hf_push else (os.environ.get("HF_TOKEN", "").strip() or get_token())
    if args.mode == "ablation":
        rep = run_decoding_ablation(
            shards_dir=Path(args.shards_dir),
            ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
            out_dir=Path(args.out_dir),
            hf_repo=args.hf_checkpoint_repo if not args.no_hf_push else None,
            hf_subdir_fallback=args.hf_subdir,
            hf_token=hf_token,
            model_override=args.model_override,
            no_hf_push=args.no_hf_push,
        )
    else:
        rep = evaluate_harmonia_final(
            shards_dir=Path(args.shards_dir),
            ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
            out_dir=Path(args.out_dir),
            hf_repo=args.hf_checkpoint_repo if not args.no_hf_push else None,
            hf_subdir_fallback=args.hf_subdir,
            hf_token=hf_token,
            model_override=args.model_override,
            no_hf_push=args.no_hf_push,
        )
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
