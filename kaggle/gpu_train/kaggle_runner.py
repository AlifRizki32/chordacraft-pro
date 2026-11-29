"""ChordaCraft v1 — Stage 04A–04D Kaggle GPU Trainer (johndoee32/chordacraft-gpu-trainer).

Permanent slug: johndoee32/chordacraft-gpu-trainer
Machine shape:  NvidiaTeslaT4 (2x Tesla T4, sm_75, 14.56 GB VRAM each)
Datasets linked:
  - johndoee32/chordacraft-pdmx-shards   (locked uint16 shards + index.parquet + train_4bar_hashes.bin)
  - johndoee32/chordacraft-code-bundle   (latest repo source bundle)

Supported STAGE_MODE values (switchable per Stage 04 sub-phase):
  - "04a_groove"      : Markov 4-gram baselines (Harmonia+Groove) + Groove v1 training + locked audit + 10 WAVs
  - "04b_harmonia_s1" : Harmonia Stage S1 Pretrain (500M tokens, 100% TASK_CONT, 2xT4 DDP)
  - "04c_harmonia_s2" : Harmonia Stage S2 FIM (250M tokens, 70% CONT + 30% FIM, 2xT4 DDP)
  - "04d_harmonia_s3" : Harmonia Stage S3 Polish (max 50M tokens, top-20% + early stopping, 2xT4 DDP)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# === Stage Switch (Edit per Stage 04A -> 04B -> 04C -> 04D) ===
STAGE_MODE = os.environ.get("CHORDACRAFT_STAGE_MODE", "04a_groove")
HF_CHECKPOINT_REPO = "Jamaludinnnnm/chordacraft-checkpoints"
RESUME_FROM_HF = os.environ.get("CHORDACRAFT_RESUME_FROM_HF", "").strip() or None
WEIGHTS_ONLY_RESUME = os.environ.get("CHORDACRAFT_WEIGHTS_ONLY", "0").strip() == "1"


def run_cmd(
    cmd: list[str],
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    check: bool = True,
) -> int:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=cwd)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def try_get_hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        val = UserSecretsClient().get_secret("HF_TOKEN")
        if val and val.strip():
            req = urllib.request.Request(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {val.strip()}", "User-Agent": "ChordaCraft-Stage04/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                print(f"[secrets] HF_TOKEN verified for user: {data.get('name')}", flush=True)
            return val.strip()
    except Exception as exc:
        print(
            f"[secrets] HF_TOKEN unavailable in CLI push ({type(exc).__name__}); "
            "will run with --no_hf_push and save all checkpoints/baselines to /kaggle/working/",
            flush=True,
        )
    env_val = os.environ.get("HF_TOKEN", "").strip()
    return env_val or None


def locate_input_dataset(keyword: str) -> Path:
    input_root = Path("/kaggle/input")
    candidates = [
        input_root / keyword,
        input_root / "datasets" / "johndoee32" / keyword,
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in input_root.rglob("*"):
        if p.is_dir() and keyword in p.name:
            return p
    raise FileNotFoundError(f"Kaggle dataset '{keyword}' not found under /kaggle/input")


def unpack_code_bundle(bundle_root: Path, dest_dir: Path) -> Path:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    bundles = sorted(bundle_root.rglob("*.bundle"))
    if not bundles:
        raise FileNotFoundError(f"No .bundle archive found under {bundle_root}")
    bundle_path = bundles[0]
    print(f"[code] Unpacking {bundle_path} -> {dest_dir}", flush=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(dest_dir)
    return dest_dir


def locate_shards_dir(shards_root: Path) -> Path:
    if (shards_root / "harmonia_train.bin").exists():
        return shards_root
    for p in shards_root.rglob("harmonia_train.bin"):
        return p.parent
    raise FileNotFoundError(f"harmonia_train.bin not found under {shards_root}")


def ensure_rust_toolchain(env: dict[str, str]) -> None:
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.exists():
        env["PATH"] = f"{cargo_bin}:{env['PATH']}"
    if shutil.which("rustc", path=env["PATH"]) and shutil.which("cargo", path=env["PATH"]):
        print("[rust] rustc & cargo already present", flush=True)
        return
    print("[rust] Installing minimal Rust toolchain...", flush=True)
    run_cmd(
        [
            "bash",
            "-lc",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        ],
        env=env,
    )
    env["PATH"] = f"{cargo_bin}:{env['PATH']}"


def ensure_deps_and_build_pyo3(repo_dir: Path, env: dict[str, str]) -> None:
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "maturin",
            "mido",
            "safetensors",
            "transformers",
            "tensorboard",
            "pyarrow",
            "huggingface_hub",
        ],
        env=env,
    )
    subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fluidsynth fluid-soundfont-gm",
        ],
        env=env,
        check=False,
    )
    ensure_rust_toolchain(env)

    wheel_dir = Path("/tmp/wheels")
    wheel_dir.mkdir(parents=True, exist_ok=True)
    build_env = dict(env)
    build_env["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
    run_cmd(
        [
            "maturin",
            "build",
            "--release",
            "--manifest-path",
            str(repo_dir / "crates" / "chordacraft-core" / "Cargo.toml"),
            "--interpreter",
            sys.executable,
            "--out",
            str(wheel_dir),
        ],
        env=build_env,
    )
    whl = sorted(wheel_dir.glob("*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)[0]
    run_cmd([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(whl)], env=env)

    # Verify locked vocab sizes
    run_cmd(
        [
            sys.executable,
            "-c",
            "import chordacraft_core as c; assert c.harmonia_vocab_size()==383 and c.groove_vocab_size()==196; "
            "print('[rust] chordacraft_core PyO3 OK (Harmonia=383, Groove=196)')",
        ],
        env=env,
    )


def zip_dir(src_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(src_dir)))


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage04] Starting STAGE_MODE={STAGE_MODE}", flush=True)
    hf_token = try_get_hf_token()

    bundle_root = locate_input_dataset("chordacraft-code-bundle")
    shards_root = locate_input_dataset("chordacraft-pdmx-shards")
    repo_dir = unpack_code_bundle(bundle_root, Path("/tmp/chordacraft_repo"))
    shards_dir = locate_shards_dir(shards_root)
    print(f"[data] shards_dir={shards_dir}", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["PYTHONUNBUFFERED"] = "1"
    if hf_token:
        env["HF_TOKEN"] = hf_token

    ensure_deps_and_build_pyo3(repo_dir, env)

    no_hf_flag = [] if hf_token else ["--no_hf_push"]

    if STAGE_MODE == "04a_groove":
        out_dir = work_dir / "groove_out"
        # 1. Train Groove v1 via auto_launcher (single GPU T4: 32 x 2 = 64 Effective Batch)
        run_cmd(
            [
                sys.executable,
                "-u",
                "-m",
                "ml.train.auto_launcher",
                "--config",
                "ml/train/configs/groove.yaml",
                "--shards_dir",
                str(shards_dir),
                "--out_dir",
                str(out_dir),
                "--hf_checkpoint_repo",
                HF_CHECKPOINT_REPO,
                "--skip_audio_audit",
                *no_hf_flag,
            ],
            env=env,
            cwd=repo_dir,
        )
        # 2. Compute Markov 4-gram baselines (Harmonia + Groove) + Locked Groove Audit + 10 FluidSynth WAVs
        run_cmd(
            [
                sys.executable,
                "-u",
                "-m",
                "ml.eval.run_stage04a",
                "--shards_dir",
                str(shards_dir),
                "--train_out_dir",
                str(out_dir),
                "--hf_checkpoint_repo",
                HF_CHECKPOINT_REPO,
                *no_hf_flag,
            ],
            env=env,
            cwd=repo_dir,
        )
        # 3. Export clean top-level summary artifacts to /kaggle/working for easy `kaggle kernels output`
        shutil.copy2(out_dir / "audit_report.json", work_dir / "audit_report.json")
        shutil.copy2(out_dir / "baselines" / "markov_4gram_baselines.json", work_dir / "markov_4gram_baselines.json")
        if (out_dir / "metrics.jsonl").exists():
            shutil.copy2(out_dir / "metrics.jsonl", work_dir / "groove_metrics.jsonl")
        samples_dir = out_dir / "audit_out" / "groove_samples"
        if samples_dir.exists():
            zip_dir(samples_dir, work_dir / "groove_samples_10.zip")
        # Also bundle best_ckpt + runs/ for local HF fallback upload if HF_TOKEN wasn't attached
        best_dir = out_dir / "best_ckpt"
        if best_dir.exists():
            zip_dir(best_dir, work_dir / "groove_best_ckpt.zip")
        print("[stage04a] COMPLETE — audit_report.json, markov_4gram_baselines.json, groove_samples_10.zip ready", flush=True)
        return 0

    stage_cfg_map = {
        "04b_harmonia_s1": ("ml/train/configs/harmonia_s1.yaml", "harmonia_s1_out", None, False),
        "04c_harmonia_s2": ("ml/train/configs/harmonia_s2_fim.yaml", "harmonia_s2_out", "harmonia_s1", True),
        "04d_harmonia_s3": ("ml/train/configs/harmonia_s3_polish.yaml", "harmonia_s3_out", "harmonia_s2_fim", True),
    }
    if STAGE_MODE not in stage_cfg_map:
        raise ValueError(f"Unsupported STAGE_MODE: {STAGE_MODE}")

    cfg_rel, out_name, default_resume, default_weights_only = stage_cfg_map[STAGE_MODE]
    out_dir = work_dir / out_name
    resume_src = RESUME_FROM_HF or default_resume
    weights_only = WEIGHTS_ONLY_RESUME or (RESUME_FROM_HF is None and default_weights_only)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "ml.train.auto_launcher",
        "--config",
        cfg_rel,
        "--shards_dir",
        str(shards_dir),
        "--out_dir",
        str(out_dir),
        "--hf_checkpoint_repo",
        HF_CHECKPOINT_REPO,
        *no_hf_flag,
    ]
    if resume_src and hf_token:
        cmd.extend(["--resume_from_hf", resume_src])
        if weights_only:
            cmd.append("--weights_only_resume")

    run_cmd(cmd, env=env, cwd=repo_dir)
    if (out_dir / "audit_report.json").exists():
        shutil.copy2(out_dir / "audit_report.json", work_dir / "audit_report.json")
    samples_dir = out_dir / "audit_out" / "samples"
    if samples_dir.exists():
        zip_dir(samples_dir, work_dir / f"{STAGE_MODE}_samples_10.zip")
    print(f"[stage04] {STAGE_MODE} COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
