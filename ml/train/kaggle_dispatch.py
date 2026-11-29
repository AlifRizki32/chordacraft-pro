"""Stage Dispatcher invoked by thin Kaggle bootstrapper (reads kaggle_stage_mode.txt)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HF_CHECKPOINT_REPO = "Jamaludinnnnm/chordacraft-checkpoints"
DEFAULT_STAGE_FILE = Path(__file__).resolve().parents[2] / "kaggle" / "gpu_train" / "kaggle_stage_mode.txt"


def _read_stage_mode(stage_override: str | None) -> str:
    env_mode = os.environ.get("CHORDACRAFT_STAGE_MODE", "").strip()
    if stage_override and stage_override.strip():
        return stage_override.strip()
    if env_mode:
        return env_mode
    if DEFAULT_STAGE_FILE.exists():
        txt = DEFAULT_STAGE_FILE.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return "04_harmonia_chained"


def _zip_dir(src_dir: Path, zip_path: Path) -> None:
    if not src_dir.exists():
        return
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(src_dir)))


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"[dispatch] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    p = argparse.ArgumentParser(description="ChordaCraft Stage 04 Kaggle Dispatcher")
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--work_dir", type=str, default="/kaggle/working")
    p.add_argument("--stage_mode", type=str, default=None)
    p.add_argument("--max_wall_minutes", type=float, default=675.0)
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[2]
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = Path(args.shards_dir)

    mode = _read_stage_mode(args.stage_mode)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    no_hf_flag = [] if hf_token else ["--no_hf_push"]
    print(f"[dispatch] STAGE_MODE={mode} | HF_TOKEN={'present' if hf_token else 'absent'}", flush=True)

    if mode == "04_harmonia_chained":
        _run_cmd(
            [
                sys.executable,
                "-u",
                "-m",
                "ml.train.run_harmonia_chained",
                "--shards_dir",
                str(shards_dir),
                "--work_dir",
                str(work_dir),
                "--hf_checkpoint_repo",
                HF_CHECKPOINT_REPO,
                "--max_wall_minutes",
                str(args.max_wall_minutes),
                *no_hf_flag,
            ],
            cwd=repo_dir,
        )
        return 0

    if mode == "04_5_harmonia_reeval":
        out_dir = work_dir / "ablation_out"
        _run_cmd(
            [
                sys.executable,
                "-u",
                "-m",
                "ml.eval.run_harmonia_eval",
                "--mode",
                "ablation",
                "--shards_dir",
                str(shards_dir),
                "--out_dir",
                str(out_dir),
                "--hf_checkpoint_repo",
                HF_CHECKPOINT_REPO,
                "--hf_subdir",
                "harmonia_s3_polish/best",
                *no_hf_flag,
            ],
            cwd=repo_dir,
        )
        shutil.copy2(out_dir / "harmonia_ablation_decoding.json", work_dir / "harmonia_ablation_decoding.json")
        _zip_dir(out_dir / "ablation_samples_mode_b", work_dir / "stage04_5_ablation_samples.zip")
        return 0

    if mode == "04a_groove":
        out_dir = work_dir / "groove_out"
        _run_cmd(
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
            cwd=repo_dir,
        )
        _run_cmd(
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
            cwd=repo_dir,
        )
        shutil.copy2(out_dir / "audit_report.json", work_dir / "audit_report.json")
        shutil.copy2(out_dir / "baselines" / "markov_4gram_baselines.json", work_dir / "markov_4gram_baselines.json")
        _zip_dir(out_dir / "audit_out" / "groove_samples", work_dir / "groove_samples_10.zip")
        return 0

    stage_cfg_map = {
        "04b_harmonia_s1": ("ml/train/configs/harmonia_s1.yaml", "harmonia_s1_out", None, False),
        "04c_harmonia_s2": ("ml/train/configs/harmonia_s2_fim.yaml", "harmonia_s2_out", "harmonia_s1/best", True),
        "04d_harmonia_s3": ("ml/train/configs/harmonia_s3_polish.yaml", "harmonia_s3_out", "harmonia_s2_fim/best", True),
    }
    if mode not in stage_cfg_map:
        raise ValueError(f"Unsupported STAGE_MODE: {mode}")

    cfg_rel, out_name, default_resume, weights_only = stage_cfg_map[mode]
    out_dir = work_dir / out_name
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
        "--max_wall_minutes",
        str(args.max_wall_minutes),
        *no_hf_flag,
    ]
    if default_resume and hf_token:
        cmd.extend(["--resume_from_hf", default_resume])
        if weights_only:
            cmd.append("--weights_only_resume")
    _run_cmd(cmd, cwd=repo_dir)
    if (out_dir / "audit_report.json").exists():
        shutil.copy2(out_dir / "audit_report.json", work_dir / "audit_report.json")
    _zip_dir(out_dir / "audit_out" / "samples", work_dir / f"{mode}_samples_10.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
