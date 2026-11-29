"""Mandatory 10-sample FluidSynth WAV audit renderer (Guardrail 5, Bab 6.2)."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import chordacraft_core
import mido
import numpy as np
import torch


_REPO_ROOT = Path(__file__).resolve().parents[2]


def find_fluidsynth_bin() -> str | None:
    """Locate FluidSynth binary on PATH or inside gitignored raw_data/tools/fluidsynth."""
    fs_bin = shutil.which("fluidsynth")
    if fs_bin:
        return fs_bin
    tools_dir = _REPO_ROOT / "raw_data" / "tools" / "fluidsynth"
    if tools_dir.exists():
        for exe in sorted(tools_dir.rglob("fluidsynth.exe")):
            if exe.is_file():
                return str(exe)
    return None


def find_soundfont() -> Path | None:
    """Locate an available GM SoundFont locally or in standard OS directories."""
    tools_dir = _REPO_ROOT / "raw_data" / "tools" / "fluidsynth"
    candidates: list[Path] = [
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ]
    if tools_dir.exists():
        for pat in ("FluidR3_GM.sf2", "TimGM6mb.sf2", "*.sf2"):
            candidates.extend(sorted(tools_dir.rglob(pat)))
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _render_midi_to_wav_piano_fallback(mid_path: Path, wav_path: Path, sample_rate: int = 22050) -> bool:
    """Velocity-sensitive polyphonic harmonic piano synthesizer fallback when FluidSynth is unavailable."""
    mid = mido.MidiFile(str(mid_path))
    ticks_per_beat = mid.ticks_per_beat or 480
    tempo_us = 500_000
    events: list[tuple[float, int, int, int]] = []  # (time_sec, pitch, vel, is_on)

    # Merge track events with tempo changes in seconds
    merged = mido.merge_tracks(mid.tracks)
    cur_sec = 0.0
    for msg in merged:
        if msg.time > 0:
            cur_sec += mido.tick2second(msg.time, ticks_per_beat, tempo_us)
        if msg.type == "set_tempo":
            tempo_us = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            events.append((cur_sec, int(msg.note), int(msg.velocity), 1))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            events.append((cur_sec, int(msg.note), 0, 0))

    active: dict[int, tuple[float, int]] = {}
    notes: list[tuple[float, float, int, int]] = []
    for t_sec, pitch, vel, is_on in events:
        if is_on:
            if pitch in active:
                st, sv = active.pop(pitch)
                notes.append((st, max(st + 0.05, t_sec), pitch, sv))
            active[pitch] = (t_sec, vel)
        elif pitch in active:
            st, sv = active.pop(pitch)
            notes.append((st, max(st + 0.05, t_sec), pitch, sv))
    max_t = cur_sec
    for pitch, (st, sv) in active.items():
        notes.append((st, max(st + 0.25, max_t), pitch, sv))

    total_dur = max(0.5, max((e for _, e, _, _ in notes), default=1.0) + 0.8)
    buf = np.zeros(int(total_dur * sample_rate), dtype=np.float32)

    harmonics = (1.0, 0.55, 0.28, 0.14, 0.08, 0.04)
    for st, en, pitch, vel in notes:
        i0 = max(0, int(st * sample_rate))
        # Natural piano sustain tail even after note-off
        ring_en = min(total_dur, en + 0.35)
        i1 = min(len(buf), int(ring_en * sample_rate))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)
        freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        vel_norm = max(0.1, min(1.0, vel / 127.0))
        bright = 0.4 + 0.6 * vel_norm

        # Envelope: fast hammer attack, double decay + release after note_off
        attack = np.minimum(1.0, t / 0.008)
        decay_rate = 1.6 + max(0.0, (pitch - 48) / 24.0)
        body = 0.65 * np.exp(-decay_rate * t) + 0.35 * np.exp(-0.45 * decay_rate * t)
        rel_start = max(0.02, en - st)
        release = np.where(t > rel_start, np.exp(-12.0 * (t - rel_start)), 1.0)
        env = attack * body * release

        wave_sig = np.zeros_like(t)
        inharm = 0.00018 * (freq / 261.63)
        for h_idx, amp in enumerate(harmonics, start=1):
            h_freq = freq * h_idx * np.sqrt(1.0 + inharm * (h_idx ** 2))
            if h_freq >= 0.45 * sample_rate:
                break
            h_amp = amp * (bright ** max(0, h_idx - 2)) * np.exp(-0.35 * (h_idx - 1) * t)
            wave_sig += h_amp * np.sin(2.0 * np.pi * h_freq * t)

        buf[i0:i1] += (0.18 * vel_norm) * env * wave_sig

    peak = float(np.max(np.abs(buf))) if buf.size > 0 else 0.0
    if peak > 0.0:
        buf = buf * (0.88 / max(1.0, peak))
    pcm = np.clip(buf * 32767.0, -32767.0, 32767.0).astype("<i2")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path.exists() and wav_path.stat().st_size > 44


def render_midi_to_wav(mid_path: Path, wav_path: Path, sample_rate: int = 22050) -> bool:
    fs_bin = find_fluidsynth_bin()
    sf2 = find_soundfont()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if fs_bin and sf2:
        cmd = [
            fs_bin,
            "-ni",
            "-q",
            "-F",
            str(wav_path.resolve()),
            "-r",
            str(sample_rate),
            str(sf2.resolve()),
            str(mid_path.resolve()),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, cwd=str(Path(fs_bin).parent))
        if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44:
            return True
    return _render_midi_to_wav_piano_fallback(mid_path, wav_path, sample_rate=sample_rate)


@torch.no_grad()
def autoregressive_sample(
    model: torch.nn.Module,
    prompt_tokens: list[int],
    device: torch.device,
    max_new_tokens: int = 256,
    temperature: float = 0.95,
    top_p: float = 0.92,
    eos_id: int = 2,
    eom_id: int = 9,
) -> list[int]:
    """Simple top-p sampler for unconstrained model generation & WAV audit."""
    was_training = model.training
    model.eval()
    seq = list(prompt_tokens)
    max_ctx = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)

    for _ in range(max_new_tokens):
        ctx = seq[-max_ctx:]
        inp = torch.tensor([ctx], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, -1, :].float()
        logits[0] = float("-inf")  # never emit PAD
        logits = logits / max(1e-4, temperature)
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cdf > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        next_pos = torch.multinomial(sorted_probs, num_samples=1)
        next_tok = int(sorted_idx[next_pos].item())
        seq.append(next_tok)
        if next_tok in (eos_id, eom_id):
            break

    if was_training:
        model.train()
    return seq


def _collect_val_prompts(shards_dir: Path, model_type: str, num_samples: int) -> list[list[int]]:
    bin_name = "harmonia_val.bin" if model_type == "harmonia" else "groove_val.bin"
    bin_path = shards_dir / bin_name
    if not bin_path.exists():
        # Fallback minimal valid headers
        if model_type == "harmonia":
            return [[1, 4, 10, 35, 38, 52, 158] for _ in range(num_samples)]
        return [[1, 27, 52, 24, 4, 11, 6] for _ in range(num_samples)]

    arr = np.memmap(bin_path, dtype="<u2", mode="r")
    bos_positions = np.flatnonzero(np.asarray(arr) == 1)
    prompts: list[list[int]] = []
    prompt_len = 24 if model_type == "harmonia" else 16
    for i in range(min(num_samples, len(bos_positions))):
        start = int(bos_positions[i])
        end = int(bos_positions[i + 1]) if i + 1 < len(bos_positions) else len(arr)
        prompts.append(arr[start : min(end, start + prompt_len)].astype(np.int64).tolist())
    while len(prompts) < num_samples and prompts:
        prompts.append(list(prompts[len(prompts) % len(prompts)]))
    return prompts


def render_eval_samples(
    model: torch.nn.Module,
    model_type: str,
    shards_dir: Path,
    out_dir: Path,
    device: torch.device,
    num_samples: int = 10,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Generates `num_samples` sequences and renders .mid + .wav via FluidSynth into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = _collect_val_prompts(shards_dir, model_type, num_samples)
    manifest: list[dict[str, Any]] = []
    mid_ok = 0
    wav_ok = 0

    for idx, prompt in enumerate(prompts, start=1):
        gen = autoregressive_sample(
            model,
            prompt_tokens=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            eos_id=2,
            eom_id=9 if model_type == "harmonia" else 2,
        )
        stem = f"sample_{idx:02d}"
        mid_path = out_dir / f"{stem}.mid"
        wav_path = out_dir / f"{stem}.wav"
        decoded_ok = False
        rendered_wav = False

        try:
            if model_type == "harmonia":
                midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_midi_bytes(gen))
            else:
                midi_bytes = bytes(chordacraft_core.groove_tokens_to_midi_bytes(gen))
            mid_path.write_bytes(midi_bytes)
            decoded_ok = True
            mid_ok += 1
            rendered_wav = render_midi_to_wav(mid_path, wav_path)
            if rendered_wav:
                wav_ok += 1
        except Exception as exc:
            manifest.append({"sample_id": stem, "decoded_ok": False, "error": str(exc)})
            continue

        manifest.append(
            {
                "sample_id": stem,
                "token_count": len(gen),
                "decoded_ok": decoded_ok,
                "midi_file": mid_path.name,
                "wav_file": wav_path.name if rendered_wav else None,
            }
        )

    (out_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "requested": num_samples,
        "midi_valid": mid_ok,
        "wav_rendered": wav_ok,
        "fluidsynth_available": bool(shutil.which("fluidsynth") and find_soundfont()),
        "out_dir": str(out_dir),
    }
