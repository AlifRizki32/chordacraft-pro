"""ChordaCraft v1 — Stage O2 CPU Data Prep Runner (johndoee32/chordacraft-cpu-data-prep).

Executes on Kaggle CPU (4 cores, ~31 GB RAM, 2.5 TB /tmp):
1. Checks HF_TOKEN gracefully (uses it if Web UI attached it; otherwise runs --skip-hf-upload
   and persists all shards + chord_audit_50.zip to /kaggle/working/ for local HF upload).
2. Unpacks stage02_src.bundle from Private Kaggle Dataset johndoee32/chordacraft-code-bundle.
3. Ensures rustc/cargo, maturin, mido, and FluidSynth + GM SoundFont are installed.
4. Compiles & installs crates/chordacraft-core PyO3 release wheel (PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1).
5. Runs `python -m ml.data.run_stage02`, zips 50 chord audit files into chord_audit_50.zip.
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

HF_AUDIT_REPO = "Jamaludinnnnm/chordacraft-checkpoints"
HF_DATASET_REPO = "Jamaludinnnnm/chordacraft-pdmx-shards"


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
                headers={"Authorization": f"Bearer {val.strip()}", "User-Agent": "ChordaCraft-Stage02/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                print(f"[secrets] HF_TOKEN verified for user: {data.get('name')}", flush=True)
            return val.strip()
    except Exception as exc:
        print(
            f"[secrets] HF_TOKEN unavailable in CLI push ({type(exc).__name__}); "
            "will skip in-kernel HF upload and save all artifacts to /kaggle/working/",
            flush=True,
        )
    env_val = os.environ.get("HF_TOKEN", "").strip()
    return env_val or None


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


def ensure_python_and_audio_deps(env: dict[str, str]) -> None:
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "maturin", "mido"], env=env)
    rc = subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fluidsynth fluid-soundfont-gm",
        ],
        env=env,
    ).returncode
    if rc != 0:
        print("[warn] apt-get fluidsynth install returned non-zero; WAV audit may be skipped", flush=True)


def locate_source_bundle() -> Path:
    input_root = Path("/kaggle/input")
    matches = list(input_root.rglob("stage02_src.bundle"))
    if not matches:
        raise FileNotFoundError(f"stage02_src.bundle not found under {input_root}")
    return matches[0]


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    os.chdir(work_dir)

    hf_token = try_get_hf_token()
    env = os.environ.copy()
    if hf_token:
        env["HF_TOKEN"] = hf_token
    env["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"

    # Unpack Stage 02 source bundle from Private Kaggle Dataset
    bundle_path = locate_source_bundle()
    print(f"[bundle] Found {bundle_path}", flush=True)
    src_root = Path("/tmp/chordacraft_src")
    if src_root.exists():
        shutil.rmtree(src_root)
    src_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(src_root)

    # Install Rust + Python + FluidSynth deps
    ensure_rust_toolchain(env)
    ensure_python_and_audio_deps(env)

    # Compile & install Rust PyO3 release wheel
    wheel_dir = Path("/tmp/wheels")
    wheel_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "maturin",
            "build",
            "--release",
            "--manifest-path",
            str(src_root / "crates" / "chordacraft-core" / "Cargo.toml"),
            "--interpreter",
            sys.executable,
            "--out",
            str(wheel_dir),
        ],
        env=env,
        cwd=src_root,
    )
    wheels = sorted(wheel_dir.glob("*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wheels:
        raise RuntimeError("No wheel produced by maturin build")
    run_cmd(
        [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheels[0])],
        env=env,
    )
    run_cmd(
        [
            sys.executable,
            "-c",
            "import chordacraft_core; assert chordacraft_core.harmonia_vocab_size() == 383; assert chordacraft_core.groove_vocab_size() == 196; print('RUST_PYO3_READY')",
        ],
        env=env,
    )

    # Run Stage 02 pipeline (raw downloads strictly in /tmp/stage02_work)
    env["PYTHONPATH"] = str(src_root)
    out_dir = work_dir / "stage02_out"
    audit_tmp_dir = Path("/tmp/audit_out_chord")
    cmd = [
        sys.executable,
        "-m",
        "ml.data.run_stage02",
        "--work-dir",
        "/tmp/stage02_work",
        "--out-dir",
        str(out_dir),
        "--audit-dir",
        str(audit_tmp_dir),
        "--hf-dataset-repo",
        HF_DATASET_REPO,
        "--hf-audit-repo",
        HF_AUDIT_REPO,
    ]
    if not hf_token:
        cmd.append("--skip-hf-upload")
    run_cmd(cmd, env=env, cwd=src_root)

    # Bundle 50 chord audit files into 1 zip + mirror summary to root for fast output pull
    zip_path = work_dir / "chord_audit_50.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(audit_tmp_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(audit_tmp_dir).as_posix())
    shutil.copy2(out_dir / "stage02_summary.json", work_dir / "stage02_summary.json")
    print(f"[stage02] Packed {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
