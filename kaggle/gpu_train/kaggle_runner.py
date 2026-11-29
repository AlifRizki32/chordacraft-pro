"""ChordaCraft v1 — Thin Kaggle GPU Bootstrapper (johndoee32/chordacraft-gpu-trainer).

Delegates stage execution to `ml.train.kaggle_dispatch` inside `johndoee32/chordacraft-code-bundle`
so future stage switches only require updating the code bundle dataset (preserving Web UI HF_TOKEN).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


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
        print(f"[secrets] HF_TOKEN unavailable ({type(exc).__name__}); local /kaggle/working fallback active", flush=True)
    return os.environ.get("HF_TOKEN", "").strip() or None


def locate_input_dataset(keyword: str) -> Path:
    input_root = Path("/kaggle/input")
    for c in (input_root / keyword, input_root / "datasets" / "johndoee32" / keyword):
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
    print(f"[code] Unpacking {bundles[0]} -> {dest_dir}", flush=True)
    with tarfile.open(bundles[0], "r:gz") as tf:
        tf.extractall(dest_dir)
    return dest_dir


def locate_shards_dir(shards_root: Path) -> Path:
    if (shards_root / "harmonia_train.bin").exists():
        return shards_root
    for p in shards_root.rglob("harmonia_train.bin"):
        return p.parent
    raise FileNotFoundError(f"harmonia_train.bin not found under {shards_root}")


def ensure_deps_and_build_pyo3(repo_dir: Path, env: dict[str, str]) -> None:
    run_cmd(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "maturin", "mido", "safetensors", "transformers", "tensorboard", "pyarrow", "huggingface_hub",
        ],
        env=env,
    )
    # FluidSynth is strictly non-fatal on Kaggle (timeout=45s so apt mirrors never stall training)
    try:
        subprocess.run(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fluidsynth fluid-soundfont-gm"],
            env=env, timeout=45, check=False,
        )
    except Exception as exc:
        print(f"[audio] FluidSynth optional install skipped ({type(exc).__name__}); will export .mid", flush=True)

    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.exists():
        env["PATH"] = f"{cargo_bin}:{env['PATH']}"
    if not (shutil.which("rustc", path=env["PATH"]) and shutil.which("cargo", path=env["PATH"])):
        run_cmd(["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"], env=env)
        env["PATH"] = f"{cargo_bin}:{env['PATH']}"

    wheel_dir = Path("/tmp/wheels")
    wheel_dir.mkdir(parents=True, exist_ok=True)
    build_env = dict(env, PYO3_USE_ABI3_FORWARD_COMPATIBILITY="1")
    run_cmd(
        ["maturin", "build", "--release", "--manifest-path", str(repo_dir / "crates/chordacraft-core/Cargo.toml"), "--interpreter", sys.executable, "--out", str(wheel_dir)],
        env=build_env,
    )
    whl = sorted(wheel_dir.glob("*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)[0]
    run_cmd([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(whl)], env=env)
    run_cmd([sys.executable, "-c", "import chordacraft_core as c; assert c.harmonia_vocab_size()==383 and c.groove_vocab_size()==196; print('[rust] PyO3 OK')"], env=env)


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = try_get_hf_token()
    repo_dir = unpack_code_bundle(locate_input_dataset("chordacraft-code-bundle"), Path("/tmp/chordacraft_repo"))
    shards_dir = locate_shards_dir(locate_input_dataset("chordacraft-pdmx-shards"))

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    if hf_token:
        env["HF_TOKEN"] = hf_token

    ensure_deps_and_build_pyo3(repo_dir, env)
    run_cmd([sys.executable, "-u", "-m", "ml.train.kaggle_dispatch", "--shards_dir", str(shards_dir), "--work_dir", str(work_dir)], env=env, cwd=repo_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
