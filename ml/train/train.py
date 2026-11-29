"""ChordaCraft v1 Training Loop with 5 Hard Guardrails, HF Hub State Bus, TensorBoard & Sanity Mode."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from huggingface_hub import HfApi, snapshot_download
from safetensors.torch import load_model, save_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from ml.eval.render_wav import render_eval_samples
from ml.train.dataset import GrooveShardDataset, HarmoniaShardDataset
from ml.train.model import build_model, count_parameters


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        marker = Path(__file__).resolve().parents[2] / ".git_commit"
        if marker.exists():
            return marker.read_text(encoding="utf-8").strip() or "unknown"
        return "unknown"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def detect_sdpa_backend(device: torch.device) -> dict[str, Any]:
    """Probes and verifies active PyTorch SDPA backend (Memory-Efficient Attention on Turing T4 sm_75)."""
    if device.type != "cuda":
        return {"active_backend": "cpu_math", "mem_efficient_ok": False, "flash_ok": False}

    flash_enabled = bool(torch.backends.cuda.flash_sdp_enabled())
    mem_eff_enabled = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    math_enabled = bool(torch.backends.cuda.math_sdp_enabled())

    mem_eff_ok = False
    flash_ok = False
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q = torch.randn(2, 8, 64, 64, device=device, dtype=torch.float16)
        k = torch.randn(2, 8, 64, 64, device=device, dtype=torch.float16)
        v = torch.randn(2, 8, 64, 64, device=device, dtype=torch.float16)
        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            mem_eff_ok = True
        except Exception:
            mem_eff_ok = False
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            flash_ok = True
        except Exception:
            flash_ok = False
    except Exception:
        mem_eff_ok = mem_eff_enabled

    if flash_ok and flash_enabled:
        active = "flash_attention"
    elif mem_eff_ok and mem_eff_enabled:
        active = "efficient_attention"
    else:
        active = "math_fallback"

    return {
        "active_backend": active,
        "mem_efficient_ok": mem_eff_ok,
        "flash_ok": flash_ok,
        "flags": {
            "flash_sdp_enabled": flash_enabled,
            "mem_efficient_sdp_enabled": mem_eff_enabled,
            "math_sdp_enabled": math_enabled,
        },
    }


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    prefer_fused: bool = True,
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    seen: set[int] = set()
    all_cuda = True
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if not p.is_cuda:
            all_cuda = False
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)

    kwargs: dict[str, Any] = {"lr": lr, "betas": betas}
    if prefer_fused and all_cuda and len(seen) > 0:
        if "fused" in inspect.signature(torch.optim.AdamW).parameters:
            kwargs["fused"] = True

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        **kwargs,
    )


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = max(0.0, min_lr / max(lr, 1e-12))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_fp32_causal_loss(logits: torch.Tensor, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Computes CrossEntropyLoss strictly in FP32 (Turing T4 sm_75 numerical stability, Bab 5.3)."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=pad_id,
    )


def save_full_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    trainer_state: dict[str, Any],
    run_dir: Path | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    save_model(raw_model, str(ckpt_dir / "model.safetensors"))
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    torch.save(scaler.state_dict(), ckpt_dir / "scaler.pt")
    torch.save(capture_rng_state(), ckpt_dir / "rng_state.pth")
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2), encoding="utf-8")

    # Mirror TensorBoard runs/ & metrics.jsonl into checkpoint bundle for HF Hub backup
    if run_dir is not None:
        mfile = run_dir / "metrics.jsonl"
        if mfile.exists():
            shutil.copy2(mfile, ckpt_dir / "metrics.jsonl")
        runs_src = run_dir / "runs"
        runs_dst = ckpt_dir / "runs"
        if runs_src.exists():
            if runs_dst.exists():
                shutil.rmtree(runs_dst)
            shutil.copytree(runs_src, runs_dst)


def load_full_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    restore_rng: bool = True,
    weights_only_init: bool = False,
) -> dict[str, Any]:
    raw_model = unwrap_model(model)
    load_model(raw_model, str(ckpt_dir / "model.safetensors"), strict=True)
    if hasattr(raw_model, "tie_weights"):
        raw_model.tie_weights()

    state: dict[str, Any] = {}
    state_path = ckpt_dir / "trainer_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    if not weights_only_init:
        if optimizer is not None and (ckpt_dir / "optimizer.pt").exists():
            optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=False))
        if scheduler is not None and (ckpt_dir / "scheduler.pt").exists():
            scheduler.load_state_dict(torch.load(ckpt_dir / "scheduler.pt", map_location="cpu", weights_only=False))
        if scaler is not None and (ckpt_dir / "scaler.pt").exists():
            scaler.load_state_dict(torch.load(ckpt_dir / "scaler.pt", map_location="cpu", weights_only=False))
        if restore_rng and (ckpt_dir / "rng_state.pth").exists():
            restore_rng_state(torch.load(ckpt_dir / "rng_state.pth", map_location="cpu", weights_only=False))
    return state


def push_checkpoint_to_hf(ckpt_dir: Path, repo_id: str, subdir: str, hf_token: str | None) -> bool:
    if not hf_token:
        return False
    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        path_in_repo=subdir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Checkpoint sync: {subdir}",
    )
    return True


def pull_checkpoint_from_hf(repo_id: str, subdir: str, local_dir: Path, hf_token: str | None) -> Path:
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=f"{subdir}/*",
        local_dir=str(local_dir),
        token=hf_token,
    )
    return local_dir / subdir


def _resolve_hf_resume_subdir(resume_arg: str) -> str:
    clean = resume_arg.strip("/")
    return clean if "/" in clean else f"{clean}/latest"


def _broadcast_int(val: int, device: torch.device, is_distributed: bool) -> int:
    if not is_distributed:
        return int(val)
    t = torch.tensor([int(val)], dtype=torch.long, device=device)
    dist.broadcast(t, src=0)
    return int(t.item())


def _update_pipeline_state_file(
    state_file: str | None,
    stage_key: str | None,
    patch: dict[str, Any],
    hf_repo: str,
    hf_token: str | None,
    no_hf_push: bool,
) -> None:
    if not state_file or not stage_key:
        return
    p = Path(state_file)
    try:
        if p.exists():
            state = json.loads(p.read_text(encoding="utf-8"))
        else:
            state = {"schema_version": "1.0.0", "stages": {}}
        stages = state.setdefault("stages", {})
        cur = stages.get(stage_key, {})
        cur.update(patch)
        stages[stage_key] = cur
        state["updated_at_epoch"] = round(time.time(), 1)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(p)
        if not no_hf_push and hf_token:
            HfApi(token=hf_token).upload_file(
                path_or_fileobj=str(p),
                path_in_repo="harmonia_pipeline_state.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Pipeline state sync: {stage_key} -> {patch.get('status', 'update')}",
            )
    except Exception as exc:
        print(f"[pipeline_state] Non-fatal state sync warning: {exc}", flush=True)


class DistributedWeightedSampler(Sampler[int]):
    """DDP-safe deterministic weighted sampler without replacement bias across ranks."""

    def __init__(self, weights: torch.Tensor, num_samples: int, num_replicas: int, rank: int, seed: int = 42) -> None:
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples_per_rank = int(math.ceil(num_samples / self.num_replicas))
        self.total_size = self.num_samples_per_rank * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        drawn = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(drawn[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples_per_rank


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 32,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn_mask = batch["attention_mask"].to(device, non_blocking=True)
        attn_arg = None if bool(attn_mask.all()) else attn_mask
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attn_arg, use_cache=False)
            loss = compute_fp32_causal_loss(out.logits, input_ids)
        total_loss += float(loss.item())
        n_batches += 1
        if n_batches >= max_batches:
            break
    model.train()
    mean_loss = total_loss / max(1, n_batches)
    ppl = math.exp(min(20.0, mean_loss))
    return mean_loss, ppl


def run_sanity_check(
    cfg: dict[str, Any],
    shards_dir: Path,
    out_dir: Path,
    device: torch.device,
    hf_repo: str,
    hf_token: str | None,
    no_hf_push: bool,
    model_override: str | None = None,
    max_overfit_steps: int = 160,
    sanity_batch: int | None = None,
    sanity_seq_len: int | None = None,
) -> dict[str, Any]:
    """Executes Stage 03 Sanity Check (Bab 6.3):
    1) 1-batch overfit (loss < 0.05, VRAM < 9 GB on T4, measure tok/s)
    2) Full Save -> Wipe -> Resume equivalence (HF Hub if token present, else local dir)
    3) FluidSynth audio sample render test (2 samples)
    """
    set_all_seeds(2026)
    model_name = model_override or str(cfg.get("model", "harmonia"))
    seq_len = int(sanity_seq_len or cfg.get("seq_len", 2048))
    batch_size = int(sanity_batch or cfg.get("per_device_batch", 16))
    use_amp = device.type == "cuda"

    ds_cls = HarmoniaShardDataset if "harmonia" in model_name else GrooveShardDataset
    if ds_cls is HarmoniaShardDataset:
        ds = HarmoniaShardDataset(shards_dir, split="train", seq_len=seq_len, fim_prob=0.0, augment=False)
    else:
        ds = GrooveShardDataset(shards_dir, split="train", seq_len=seq_len, augment=False)

    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=False, drop_last=False)
    fixed_batch = next(iter(loader))
    input_ids = fixed_batch["input_ids"].to(device)
    attn_mask = fixed_batch["attention_mask"].to(device)
    valid_tokens_per_step = int(attn_mask.sum().item())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --- 1. 1-Batch Overfit + Peak VRAM + Throughput ---
    model = build_model(model_name, overrides={"attention_dropout": 0.0}).to(device)
    opt = build_optimizer(model, lr=1.5e-3, weight_decay=0.0, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t_start = time.perf_counter()
    overfit_loss = float("inf")
    steps_taken = 0
    for step in range(1, max_overfit_steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            loss = compute_fp32_causal_loss(out.logits, input_ids)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        overfit_loss = float(loss.item())
        steps_taken = step
        if step % 20 == 0 or overfit_loss < 0.05:
            print(f"[sanity:overfit] step={step} loss={overfit_loss:.5f}", flush=True)
        if overfit_loss < 0.05:
            break

    elapsed = max(1e-6, time.perf_counter() - t_start)
    tok_per_sec = (valid_tokens_per_step * steps_taken) / elapsed
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    # --- 2. Save -> Wipe -> Resume Curve Equivalence ---
    set_all_seeds(777)
    m_a = build_model(model_name, overrides={"attention_dropout": 0.0}).to(device)
    opt_a = build_optimizer(m_a, lr=5e-4, weight_decay=0.1, betas=(0.9, 0.95))
    sched_a = build_cosine_scheduler(opt_a, warmup_steps=5, total_steps=50, lr=5e-4, min_lr=5e-5)
    scaler_a = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _one_step(m, o, s, sc) -> float:
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out_s = m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            l_s = compute_fp32_causal_loss(out_s.logits, input_ids)
        sc.scale(l_s).backward()
        sc.unscale_(o)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        sc.step(o)
        sc.update()
        s.step()
        return float(l_s.item())

    for _ in range(5):
        _one_step(m_a, opt_a, sched_a, scaler_a)

    ckpt_dir = out_dir / "sanity_ckpt"
    save_full_checkpoint(
        ckpt_dir,
        m_a,
        opt_a,
        sched_a,
        scaler_a,
        {"step": 5, "run_name": "sanity_check_test"},
    )
    hf_roundtrip_used = False
    if hf_token and not no_hf_push:
        push_checkpoint_to_hf(ckpt_dir, hf_repo, "sanity_check_test/latest", hf_token)
        hf_roundtrip_used = True

    losses_cont = [_one_step(m_a, opt_a, sched_a, scaler_a) for _ in range(5)]

    # Wipe local checkpoint & restore
    restore_dir = ckpt_dir
    if hf_roundtrip_used:
        shutil.rmtree(ckpt_dir)
        restore_dir = pull_checkpoint_from_hf(hf_repo, "sanity_check_test/latest", out_dir / "sanity_restored", hf_token)

    m_b = build_model(model_name, overrides={"attention_dropout": 0.0}).to(device)
    opt_b = build_optimizer(m_b, lr=5e-4, weight_decay=0.1, betas=(0.9, 0.95))
    sched_b = build_cosine_scheduler(opt_b, warmup_steps=5, total_steps=50, lr=5e-4, min_lr=5e-5)
    scaler_b = torch.amp.GradScaler("cuda", enabled=use_amp)
    load_full_checkpoint(restore_dir, m_b, opt_b, sched_b, scaler_b, restore_rng=True)
    losses_resumed = [_one_step(m_b, opt_b, sched_b, scaler_b) for _ in range(5)]

    max_resume_diff = max(abs(a - b) for a, b in zip(losses_cont, losses_resumed))
    print(f"[sanity:resume] cont={losses_cont} resumed={losses_resumed} max_diff={max_resume_diff:.2e}", flush=True)

    # --- 3. FluidSynth Audio Pipeline Render Test (2 short samples) ---
    audio_info = render_eval_samples(
        model=model,
        model_type="harmonia" if "harmonia" in model_name else "groove",
        shards_dir=shards_dir,
        out_dir=out_dir / "audit_out" / "sanity_samples",
        device=device,
        num_samples=2,
        max_new_tokens=96,
    )

    vram_ok = (peak_vram_gb < 9.0) if device.type == "cuda" else True
    overfit_ok = overfit_loss < 0.05
    resume_ok = max_resume_diff < 1e-3

    report = {
        "operation": "O3_sanity_check",
        "git_commit": get_git_commit(),
        "device": str(device),
        "model": model_name,
        "param_count": count_parameters(model),
        "overfit_1batch": {
            "steps_taken": steps_taken,
            "final_loss": round(overfit_loss, 6),
            "passed": overfit_ok,
        },
        "vram_and_speed": {
            "peak_vram_gb": round(peak_vram_gb, 3),
            "vram_under_9gb": vram_ok,
            "tokens_per_sec": round(tok_per_sec, 1),
        },
        "save_wipe_resume": {
            "hf_hub_roundtrip": hf_roundtrip_used,
            "losses_cont": [round(x, 6) for x in losses_cont],
            "losses_resumed": [round(x, 6) for x in losses_resumed],
            "max_abs_diff": max_resume_diff,
            "passed": resume_ok,
        },
        "audio_render": audio_info,
        "sanity_passed": bool(overfit_ok and vram_ok and resume_ok),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sanity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def train_main(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = Path(args.shards_dir)
    hf_repo = args.hf_checkpoint_repo or str(cfg.get("hf_checkpoint_repo", "Jamaludinnnnm/chordacraft-checkpoints"))
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    # Distributed init if launched via torchrun
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    if args.sanity_check:
        if is_main:
            rep = run_sanity_check(
                cfg=cfg,
                shards_dir=shards_dir,
                out_dir=out_dir,
                device=device,
                hf_repo=hf_repo,
                hf_token=hf_token,
                no_hf_push=args.no_hf_push,
                model_override=args.model_override,
                max_overfit_steps=args.sanity_max_steps,
                sanity_batch=args.per_device_batch,
                sanity_seq_len=args.seq_len_override,
            )
            return 0 if rep["sanity_passed"] else 1
        return 0

    set_all_seeds(int(args.seed) + rank)
    t_wall_start = time.time()

    model_name = args.model_override or str(cfg["model"])
    seq_len = int(args.seq_len_override or cfg.get("seq_len", 2048))
    per_device_batch = int(args.per_device_batch or cfg.get("per_device_batch", 16))
    grad_accum = int(args.grad_accum or cfg.get("grad_accum", 1))
    use_amp = device.type == "cuda"

    # Build datasets
    if "harmonia" in model_name:
        train_ds = HarmoniaShardDataset(
            shards_dir=shards_dir,
            split="train",
            seq_len=seq_len,
            fim_prob=float(cfg.get("fim_prob", 0.0)),
            subset_mode=str(cfg.get("subset_mode", "all")),
            augment=bool(cfg.get("augment", True)),
        )
        val_ds = HarmoniaShardDataset(
            shards_dir=shards_dir,
            split="val",
            seq_len=seq_len,
            fim_prob=float(cfg.get("fim_prob", 0.0)),
            subset_mode="all",
            augment=False,
        )
    else:
        train_ds = GrooveShardDataset(
            shards_dir=shards_dir,
            split="train",
            seq_len=seq_len,
            velocity_jitter_pct=float(cfg.get("velocity_jitter_pct", 0.08)),
            augment=bool(cfg.get("augment", True)),
        )
        val_ds = GrooveShardDataset(
            shards_dir=shards_dir,
            split="val",
            seq_len=seq_len,
            velocity_jitter_pct=0.0,
            augment=False,
        )

    sampler = None
    shuffle = True
    if is_distributed:
        if isinstance(train_ds, HarmoniaShardDataset) and str(cfg.get("subset_mode", "all")) == "weighted":
            weights = torch.as_tensor(train_ds.get_sample_weights(), dtype=torch.double)
            sampler = DistributedWeightedSampler(weights, len(train_ds), num_replicas=world_size, rank=rank, seed=int(args.seed))
        else:
            sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        shuffle = False
    elif isinstance(train_ds, HarmoniaShardDataset) and str(cfg.get("subset_mode", "all")) == "weighted":
        weights = torch.as_tensor(train_ds.get_sample_weights(), dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        shuffle = False

    # Auto-select DataLoader workers (2-4 on Linux CUDA; 0 on local CPU/Windows unless overridden)
    if int(args.num_workers) < 0:
        if device.type == "cuda" and os.name != "nt":
            cpu_cnt = os.cpu_count() or 2
            resolved_workers = min(4, max(2, cpu_cnt // max(1, world_size)))
        else:
            resolved_workers = 0
    else:
        resolved_workers = int(args.num_workers)

    dl_extra: dict[str, Any] = {}
    if resolved_workers > 0:
        dl_extra["persistent_workers"] = True
        dl_extra["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds,
        batch_size=per_device_batch,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=resolved_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= per_device_batch,
        **dl_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=per_device_batch,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Calculate total optimizer steps
    tokens_per_opt_step = world_size * per_device_batch * grad_accum * seq_len
    if args.max_steps is not None:
        total_steps = int(args.max_steps)
    elif "target_tokens" in cfg:
        total_steps = max(1, math.ceil(int(cfg["target_tokens"]) / max(1, tokens_per_opt_step)))
    else:
        steps_per_epoch = max(1, len(train_loader) // max(1, grad_accum))
        total_steps = int(cfg.get("max_epochs", 60)) * steps_per_epoch

    sdpa_info = detect_sdpa_backend(device)
    model = build_model(model_name).to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    lr = float(cfg.get("lr", 6e-4))
    min_lr = float(cfg.get("min_lr", 6e-5))
    betas = tuple(cfg.get("betas", [0.9, 0.95]))
    optimizer = build_optimizer(
        model,
        lr=lr,
        weight_decay=float(cfg.get("weight_decay", 0.1)),
        betas=(float(betas[0]), float(betas[1])),
        prefer_fused=True,
    )
    adamw_fused = bool(optimizer.defaults.get("fused", False))
    if is_main:
        print(
            f"[perf] SDPA={sdpa_info['active_backend']} (mem_eff={sdpa_info['mem_efficient_ok']}, flash={sdpa_info['flash_ok']}) | "
            f"AdamW_fused={adamw_fused} | workers={resolved_workers} | pin_memory={device.type == 'cuda'} | "
            f"persistent_workers={resolved_workers > 0}",
            flush=True,
        )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=int(cfg.get("warmup_steps", 1000)),
        total_steps=total_steps,
        lr=lr,
        min_lr=min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    run_name = str(cfg.get("run_name", model_name))

    # Optional resume (exact full state or weights-only stage handoff)
    if args.resume_from_hf:
        ckpt_local = out_dir / "resumed_ckpt"
        resume_subdir = _resolve_hf_resume_subdir(args.resume_from_hf)
        if is_main:
            pulled = pull_checkpoint_from_hf(hf_repo, resume_subdir, ckpt_local, hf_token)
            if not (pulled / "model.safetensors").exists() and resume_subdir.endswith("/best"):
                fallback_subdir = resume_subdir[:-5] + "/latest"
                print(f"[resume] {resume_subdir} missing, falling back to {fallback_subdir}", flush=True)
                resume_subdir = fallback_subdir
                pull_checkpoint_from_hf(hf_repo, resume_subdir, ckpt_local, hf_token)
        if is_distributed:
            dist.barrier()
        if not (ckpt_local / resume_subdir / "model.safetensors").exists() and resume_subdir.endswith("/best"):
            resume_subdir = resume_subdir[:-5] + "/latest"
        restored = load_full_checkpoint(
            ckpt_local / resume_subdir,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=not args.weights_only_resume,
            weights_only_init=args.weights_only_resume,
        )
        if not args.weights_only_resume:
            start_step = int(restored.get("step", 0))
            tokens_seen = int(restored.get("tokens_seen", 0))
            raw_bvl = restored.get("best_val_loss")
            best_val_loss = float(raw_bvl) if raw_bvl is not None else float("inf")
    elif args.resume_local:
        restored = load_full_checkpoint(
            Path(args.resume_local),
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=not args.weights_only_resume,
            weights_only_init=args.weights_only_resume,
        )
        if not args.weights_only_resume:
            start_step = int(restored.get("step", 0))
            tokens_seen = int(restored.get("tokens_seen", 0))
            raw_bvl = restored.get("best_val_loss")
            best_val_loss = float(raw_bvl) if raw_bvl is not None else float("inf")

    writer = SummaryWriter(log_dir=str(out_dir / "runs")) if is_main else None
    metrics_path = out_dir / "metrics.jsonl"

    save_every = int(cfg.get("save_every_steps", 500))
    eval_every = int(cfg.get("eval_every_steps", 250))
    eval_batches = int(cfg.get("eval_batches", 32))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    patience = int(cfg.get("early_stopping_patience", 0))
    min_epochs = int(cfg.get("min_epochs", 0))

    low_scale_streak = 0
    diverge_eval_streak = 0
    no_improve_evals = 0
    status = "completed_clean"
    last_val_ppl = float("nan")
    throughput_window_start: float | None = None
    throughput_window_tokens = 0
    avg_tok_s = 0.0
    step50_tok_s: float | None = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    step = start_step
    epoch = 0
    data_iter = iter(train_loader)

    def _next_batch() -> dict[str, torch.Tensor]:
        nonlocal data_iter, epoch
        try:
            return next(data_iter)
        except StopIteration:
            epoch += 1
            if isinstance(sampler, (DistributedSampler, DistributedWeightedSampler)):
                sampler.set_epoch(epoch)
            data_iter = iter(train_loader)
            return next(data_iter)

    try:
        while step < total_steps:
            # Guardrail 2: Wall-Clock Safety Exit (rank-synchronized in DDP)
            wall_hit = 0
            if is_main and args.max_wall_minutes > 0:
                elapsed_min = (time.time() - t_wall_start) / 60.0
                if elapsed_min >= args.max_wall_minutes:
                    wall_hit = 1
            if _broadcast_int(wall_hit, device, is_distributed) == 1:
                status = "wall_clock_clean_exit"
                break

            local_step_before = step - start_step
            if local_step_before == 10 and throughput_window_start is None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                throughput_window_start = time.perf_counter()
                throughput_window_tokens = 0

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_valid_tokens = 0

            for micro_idx in range(grad_accum):
                batch = _next_batch()
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(device, non_blocking=True)
                step_valid_tokens += int(attn_mask.sum().item())
                attn_arg = None if bool(attn_mask.all()) else attn_mask

                sync_ctx = model.no_sync() if (is_distributed and micro_idx < grad_accum - 1) else nullcontext()
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(input_ids=input_ids, attention_mask=attn_arg, use_cache=False)
                        raw_loss = compute_fp32_causal_loss(out.logits, input_ids)
                        scaled_loss = raw_loss / float(grad_accum)

                    if not torch.isfinite(raw_loss):
                        status = "aborted_nan_loss"
                        raise RuntimeError(f"Guardrail 3 NaN/Inf Kill-Switch triggered at step {step + 1}")

                    scaler.scale(scaled_loss).backward()
                accum_loss += float(raw_loss.item()) / float(grad_accum)

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1
            local_step = step - start_step
            global_step_tokens = step_valid_tokens * world_size
            tokens_seen += global_step_tokens
            if throughput_window_start is not None:
                throughput_window_tokens += global_step_tokens

            # Guardrail 3: GradScaler < 1.0 for 5 consecutive steps
            if use_amp and scaler.get_scale() < 1.0:
                low_scale_streak += 1
                if low_scale_streak >= 5:
                    status = "aborted_gradscaler_underflow"
                    raise RuntimeError(f"Guardrail 3 GradScaler < 1.0 for 5 consecutive steps at step {step}")
            else:
                low_scale_streak = 0

            # Guardrail 4: Steady-state Throughput Kill-Switch at local step 50
            if local_step == 50 and device.type == "cuda" and throughput_window_start is not None:
                torch.cuda.synchronize(device)
                dt = max(1e-6, time.perf_counter() - throughput_window_start)
                avg_tok_s = throughput_window_tokens / dt
                step50_tok_s = avg_tok_s
                min_tok_s = 15_000.0 if world_size >= 2 else 8_000.0
                if is_main:
                    print(f"[guardrail4] Step {step} steady-state throughput={avg_tok_s:.1f} tok/s (min={min_tok_s:.0f})", flush=True)
                if avg_tok_s < min_tok_s:
                    status = "aborted_low_throughput"
                    raise RuntimeError(f"Guardrail 4 Throughput Kill-Switch: {avg_tok_s:.1f} < {min_tok_s:.0f} tok/s")

            # Log metrics (TensorBoard + metrics.jsonl)
            if is_main:
                cur_lr = scheduler.get_last_lr()[0]
                if writer is not None:
                    writer.add_scalar("train/loss", accum_loss, step)
                    writer.add_scalar("train/lr", cur_lr, step)
                    writer.add_scalar("train/tokens_seen", tokens_seen, step)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {"step": step, "tokens_seen": tokens_seen, "train_loss": round(accum_loss, 5), "lr": cur_lr}
                        )
                        + "\n"
                    )

            # Periodic validation + Divergence Kill-Switch + Early Stopping (rank-synchronized exit)
            if eval_every > 0 and step % eval_every == 0:
                val_loss, val_ppl = evaluate_validation(model, val_loader, device, use_amp, max_batches=eval_batches)
                last_val_ppl = val_ppl
                stop_early = 0
                if is_main:
                    if writer is not None:
                        writer.add_scalar("val/loss", val_loss, step)
                        writer.add_scalar("val/ppl", val_ppl, step)
                    with open(metrics_path, "a", encoding="utf-8") as mf:
                        mf.write(
                            json.dumps({"step": step, "val_loss": round(val_loss, 5), "val_ppl": round(val_ppl, 4)})
                            + "\n"
                        )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    diverge_eval_streak = 0
                    no_improve_evals = 0
                    if is_main:
                        save_full_checkpoint(
                            out_dir / "best_ckpt",
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            {
                                "step": step,
                                "epoch": epoch,
                                "tokens_seen": tokens_seen,
                                "best_val_loss": best_val_loss,
                                "val_ppl": val_ppl,
                                "run_name": run_name,
                            },
                            run_dir=out_dir,
                        )
                else:
                    no_improve_evals += 1
                    if patience > 0 and epoch >= min_epochs and no_improve_evals >= patience:
                        stop_early = 1
                    else:
                        diverge_ratio = 1.25 if patience > 0 else 1.10
                        if best_val_loss < float("inf") and val_loss > best_val_loss * diverge_ratio:
                            diverge_eval_streak += 1
                            if diverge_eval_streak >= 3:
                                status = "aborted_val_divergence"
                                raise RuntimeError(
                                    f"Guardrail 3 val_loss >{int((diverge_ratio - 1.0) * 100)}% above best for 3 evals at step {step}"
                                )
                        else:
                            diverge_eval_streak = 0
                if _broadcast_int(stop_early, device, is_distributed) == 1:
                    status = "early_stopped_clean"
                    break

            # Periodic resumable checkpoint push every save_every steps
            if save_every > 0 and step % save_every == 0:
                if is_main:
                    ckpt_dir = out_dir / "latest_ckpt"
                    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    save_full_checkpoint(
                        ckpt_dir,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        {
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                            "run_name": run_name,
                            "peak_vram_gb_per_gpu": round(peak_vram, 3),
                        },
                        run_dir=out_dir,
                    )
                    if not args.no_hf_push:
                        push_checkpoint_to_hf(ckpt_dir, hf_repo, f"{run_name}/latest", hf_token)
                    _update_pipeline_state_file(
                        args.pipeline_state_file,
                        args.pipeline_stage_key,
                        {
                            "status": "running",
                            "step": step,
                            "total_steps": total_steps,
                            "tokens_seen": tokens_seen,
                            "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
                        },
                        hf_repo,
                        hf_token,
                        args.no_hf_push,
                    )
                if is_distributed:
                    dist.barrier()

        # Final validation check if completed cleanly off eval boundary
        if status == "completed_clean" and (eval_every <= 0 or step % eval_every != 0):
            val_loss, val_ppl = evaluate_validation(model, val_loader, device, use_amp, max_batches=eval_batches)
            last_val_ppl = val_ppl
            if is_main:
                if writer is not None:
                    writer.add_scalar("val/loss", val_loss, step)
                    writer.add_scalar("val/ppl", val_ppl, step)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "val_loss": round(val_loss, 5), "val_ppl": round(val_ppl, 4)}) + "\n")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_full_checkpoint(
                        out_dir / "best_ckpt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        {
                            "step": step,
                            "epoch": epoch,
                            "tokens_seen": tokens_seen,
                            "best_val_loss": best_val_loss,
                            "val_ppl": val_ppl,
                            "run_name": run_name,
                        },
                        run_dir=out_dir,
                    )

    finally:
        if is_main:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_min = round((time.time() - t_wall_start) / 60.0, 2)
            peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
            if throughput_window_start is not None and throughput_window_tokens > 0:
                steady_dt = max(1e-6, time.perf_counter() - throughput_window_start)
                avg_tok_s = throughput_window_tokens / steady_dt
            elif avg_tok_s == 0.0 and elapsed_min > 0:
                avg_tok_s = tokens_seen / max(1e-6, elapsed_min * 60.0)

            ckpt_dir = out_dir / "latest_ckpt"
            save_full_checkpoint(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                    "status": status,
                    "run_name": run_name,
                    "peak_vram_gb_per_gpu": peak_vram,
                },
                run_dir=out_dir,
            )

            # Guardrail 5: Render 10 evaluation WAV samples on clean exit
            audio_samples_glob = "audit_out/samples/*.wav"
            if status in ("completed_clean", "wall_clock_clean_exit", "early_stopped_clean") and not args.skip_audio_audit:
                render_eval_samples(
                    model=unwrap_model(model),
                    model_type="harmonia" if "harmonia" in model_name else "groove",
                    shards_dir=shards_dir,
                    out_dir=out_dir / "audit_out" / "samples",
                    device=device,
                    num_samples=10,
                    max_new_tokens=256,
                )

            single_gpu_plat = "kaggle_t4" if Path("/kaggle/working").exists() else "colab_t4"
            audit_report = {
                "operation": str(cfg.get("operation", run_name)),
                "git_commit": get_git_commit(),
                "platform": "kaggle_t4x2_ddp" if world_size >= 2 else (single_gpu_plat if device.type == "cuda" else "local_cpu"),
                "gpu_count_detected": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "status": status,
                "step": step,
                "total_steps": total_steps,
                "compute_used_minutes": elapsed_min,
                "tokens_seen": tokens_seen,
                "avg_tokens_per_sec": round(avg_tok_s, 1),
                "step50_tokens_per_sec": round(step50_tok_s, 1) if step50_tok_s is not None else None,
                "peak_vram_gb_per_gpu": peak_vram,
                "sdpa_backend": sdpa_info["active_backend"],
                "sdpa_details": sdpa_info,
                "adamw_fused": adamw_fused,
                "dataloader_workers": resolved_workers,
                "metrics": {
                    "val_ppl": round(last_val_ppl, 4) if math.isfinite(last_val_ppl) else None,
                    "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
                    "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 4) if math.isfinite(best_val_loss) else None,
                },
                "audio_samples": audio_samples_glob,
                "gate_passed": status in ("completed_clean", "wall_clock_clean_exit", "early_stopped_clean"),
            }
            (out_dir / "audit_report.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

            if not args.no_hf_push and status in ("completed_clean", "wall_clock_clean_exit", "early_stopped_clean"):
                push_checkpoint_to_hf(ckpt_dir, hf_repo, f"{run_name}/latest", hf_token)
                best_dir = out_dir / "best_ckpt"
                if best_dir.exists():
                    push_checkpoint_to_hf(best_dir, hf_repo, f"{run_name}/best", hf_token)

            _update_pipeline_state_file(
                args.pipeline_state_file,
                args.pipeline_stage_key,
                {
                    "status": "done" if status in ("completed_clean", "early_stopped_clean") else status,
                    "step": step,
                    "total_steps": total_steps,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
                    "val_ppl": round(last_val_ppl, 4) if math.isfinite(last_val_ppl) else None,
                },
                hf_repo,
                hf_token,
                args.no_hf_push,
            )

            if writer is not None:
                writer.close()

        if is_distributed:
            dist.barrier()
            dist.destroy_process_group()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ChordaCraft v1 Training & Sanity Check Engine")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="train_out")
    p.add_argument("--per_device_batch", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_wall_minutes", type=float, default=675.0)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hf_checkpoint_repo", type=str, default=None)
    p.add_argument("--resume_from_hf", type=str, default=None)
    p.add_argument("--resume_local", type=str, default=None)
    p.add_argument("--weights_only_resume", action="store_true")
    p.add_argument("--no_hf_push", action="store_true")
    p.add_argument("--skip_audio_audit", action="store_true")
    p.add_argument("--pipeline_state_file", type=str, default=None)
    p.add_argument("--pipeline_stage_key", type=str, default=None)
    p.add_argument("--sanity_check", action="store_true")
    p.add_argument("--sanity_max_steps", type=int, default=160)
    p.add_argument("--model_override", type=str, default=None)
    p.add_argument("--seq_len_override", type=int, default=None)
    return p


if __name__ == "__main__":
    raise SystemExit(train_main(build_arg_parser().parse_args()))
