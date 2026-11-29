"""Hardware-aware training launcher maintaining locked Effective Batch = 64 across Kaggle T4x2 & Colab T4."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml


def build_launch_command(
    config_path: str | Path,
    gpu_count: int,
    extra_args: list[str] | None = None,
    python_exe: str = sys.executable,
) -> tuple[list[str], dict[str, Any]]:
    """Computes exact DDP/single-GPU command keeping Effective Batch = 64 (Bab 5.3 & 6.1)."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_name = str(cfg.get("model", "harmonia")).lower()
    extra = list(extra_args or [])

    if model_name == "groove":
        per_device_batch = int(cfg.get("per_device_batch", 32))
        grad_accum = int(cfg.get("grad_accum", 2))
        max_wall = 675 if gpu_count >= 2 else 210
        cmd = [
            python_exe,
            "-m",
            "ml.train.train",
            "--config",
            str(config_path),
            "--per_device_batch",
            str(per_device_batch),
            "--grad_accum",
            str(grad_accum),
        ]
        if "--max_wall_minutes" not in extra:
            cmd.extend(["--max_wall_minutes", str(max_wall)])
        cmd.extend(extra)
        meta = {
            "launcher": "single_process",
            "world_size": 1,
            "per_device_batch": per_device_batch,
            "grad_accum": grad_accum,
            "effective_batch": per_device_batch * grad_accum,
            "max_wall_minutes": max_wall,
        }
        return cmd, meta

    # Harmonia: Effective Batch ALWAYS = 64 sequences
    per_device_batch = int(cfg.get("per_device_batch", 16))
    if gpu_count >= 2:
        world_size = 2
        grad_accum = 2  # 2 * 16 * 2 = 64
        max_wall = 675  # 11h 15m Kaggle T4x2 safety exit
        cmd = [
            python_exe,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            "--standalone",
            "-m",
            "ml.train.train",
            "--config",
            str(config_path),
            "--per_device_batch",
            str(per_device_batch),
            "--grad_accum",
            str(grad_accum),
        ]
        if "--max_wall_minutes" not in extra:
            cmd.extend(["--max_wall_minutes", str(max_wall)])
        cmd.extend(extra)
        launcher = "torchrun_ddp_2gpu"
    else:
        world_size = 1
        grad_accum = 4  # 1 * 16 * 4 = 64
        max_wall = 210  # 3h 30m Colab T4 safety exit
        cmd = [
            python_exe,
            "-m",
            "ml.train.train",
            "--config",
            str(config_path),
            "--per_device_batch",
            str(per_device_batch),
            "--grad_accum",
            str(grad_accum),
        ]
        if "--max_wall_minutes" not in extra:
            cmd.extend(["--max_wall_minutes", str(max_wall)])
        cmd.extend(extra)
        launcher = "single_gpu_colab"

    meta = {
        "launcher": launcher,
        "world_size": world_size,
        "per_device_batch": per_device_batch,
        "grad_accum": grad_accum,
        "effective_batch": world_size * per_device_batch * grad_accum,
        "max_wall_minutes": max_wall,
    }
    return cmd, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="ChordaCraft Auto Launcher (Kaggle T4x2 <-> Colab T4)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config")
    parser.add_argument("--dry_run", action="store_true", help="Print launch command without executing")
    args, unknown = parser.parse_known_args()

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # Sanity check always runs single-GPU (1 batch overfit + HF save/resume verification)
    effective_gpus = 1 if "--sanity_check" in unknown else gpu_count
    cmd, meta = build_launch_command(args.config, gpu_count=effective_gpus, extra_args=unknown)

    print(f"[auto_launcher] Detected GPUs={gpu_count} | Plan={meta}", flush=True)
    print(f"[auto_launcher] Command: {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return 0
    env = os.environ.copy()
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
