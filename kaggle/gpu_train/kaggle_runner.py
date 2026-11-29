"""ChordaCraft v1 — Stage O2 Task 1 GPU T4x2 Probe Kernel (kaggle/gpu_train).

Permanent slug: johndoee32/chordacraft-gpu-trainer
Machine shape: NvidiaTeslaT4 (required to avoid 1x P100 fallback)
Responsibilities in Stage O1:
1. Detect GPU count (expect 2x Tesla T4, sm_75, ~15-16 GB VRAM each).
2. Run a tiny FP16 autocast + GradScaler + FP32 loss + F.scaled_dot_product_attention smoke test.
3. Check HF_TOKEN availability WITHOUT printing secret values.
   (Gracefully exits 0 on first push before Secret is bound in Kaggle Web UI.)
4. Check Zenodo PDMX record reachability and training/TensorBoard/export packages; write probe_gpu_report.json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

ZENODO_PDMX_API = "https://zenodo.org/api/records/14648209"
EXPECTED_HF_USER = "Jamaludinnnnm"


def get_secret(name: str) -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        val = UserSecretsClient().get_secret(name)
        if val and val.strip():
            return val.strip()
    except Exception:
        pass
    env_val = os.environ.get(name, "").strip()
    return env_val or None


def verify_hf_token(token: str | None) -> dict:
    if not token:
        return {"bound": False, "verified": False, "detail": "Not bound yet in Kaggle Secrets"}
    req = urllib.request.Request(
        "https://huggingface.co/api/whoami-v2",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "ChordaCraft-Probe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "bound": True,
                "verified": True,
                "username": data.get("name"),
                "expected_username": EXPECTED_HF_USER,
            }
    except Exception as exc:
        return {"bound": True, "verified": False, "error": str(exc)}


def probe_gpu_and_sdpa() -> dict:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:
        return {"torch_available": False, "error": str(exc)}

    cuda_ok = torch.cuda.is_available()
    count = torch.cuda.device_count() if cuda_ok else 0
    gpus = []
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {
                "index": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "is_turing_t4": ("T4" in props.name) and (props.major == 7 and props.minor == 5),
            }
        )

    smoke_test = {"ran": False}
    if cuda_ok and count > 0:
        try:
            device = torch.device("cuda:0")
            q = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float16, requires_grad=True)
            k = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float16, requires_grad=True)
            v = torch.randn(2, 4, 64, 64, device=device, dtype=torch.float16, requires_grad=True)
            scaler = torch.amp.GradScaler("cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                loss = attn.float().pow(2).mean()
            scaler.scale(loss).backward()
            smoke_test = {
                "ran": True,
                "passed": True,
                "fp16_autocast_sdpa_fp32_loss": True,
                "grad_scaler_scale": float(scaler.get_scale()),
            }
        except Exception as exc:
            smoke_test = {"ran": True, "passed": False, "error": str(exc)}

    is_t4x2 = count == 2 and all(g["is_turing_t4"] for g in gpus)
    return {
        "torch_available": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_ok,
        "nccl_available": torch.distributed.is_nccl_available() if hasattr(torch, "distributed") else False,
        "gpu_count": count,
        "is_expected_t4x2": is_t4x2,
        "fallback_warning": None if is_t4x2 else "Expected 2x Nvidia Tesla T4; check machine_shape!",
        "gpus": gpus,
        "smoke_test": smoke_test,
    }


def probe_zenodo_head() -> dict:
    req = urllib.request.Request(
        ZENODO_PDMX_API,
        headers={"Accept": "application/json", "User-Agent": "ChordaCraft-Probe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {"ok": True, "record_id": data.get("id"), "file_count": len(data.get("files", []))}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    disk = shutil.disk_usage(work_dir)

    packages = [
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "tensorboard",
        "huggingface_hub",
        "fluidsynth",
        "onnx",
        "onnxruntime",
    ]
    pkg_status = {p: importlib.util.find_spec(p) is not None for p in packages}

    hf_token = get_secret("HF_TOKEN")

    report = {
        "stage": "O1_probe_gpu",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpu_probe": probe_gpu_and_sdpa(),
        "secrets": {
            "HF_TOKEN": verify_hf_token(hf_token),
        },
        "zenodo_pdmx_reachable": probe_zenodo_head(),
        "packages": pkg_status,
        "binaries": {"fluidsynth_cli": shutil.which("fluidsynth") is not None},
    }

    out_path = work_dir / "probe_gpu_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
