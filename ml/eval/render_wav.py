"""Mandatory 10-sample FluidSynth WAV audit renderer (Guardrail 5, Bab 6.2)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
import torch


def find_soundfont() -> Path | None:
    for p in (
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ):
        if p.exists():
            return p
    return None


def render_midi_to_wav(mid_path: Path, wav_path: Path, sample_rate: int = 22050) -> bool:
    fs_bin = shutil.which("fluidsynth")
    sf2 = find_soundfont()
    if not fs_bin or not sf2:
        return False
    cmd = [fs_bin, "-ni", "-q", "-F", str(wav_path), "-r", str(sample_rate), str(sf2), str(mid_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44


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
