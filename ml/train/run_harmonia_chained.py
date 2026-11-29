"""Chained Harmonia Pipeline Orchestrator: S1 -> S2 FIM -> S3 Polish -> Locked Quality Gate.

Supports shared wall-clock budget (--max_wall_minutes 675), 500-step HF State Bus sync,
and idempotent cross-session auto-resume via harmonia_pipeline_state.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download

from ml.eval.run_harmonia_eval import evaluate_harmonia_final, render_quick_midi_snapshots

STAGES: list[dict[str, Any]] = [
    {
        "key": "s1",
        "config": "ml/train/configs/harmonia_s1.yaml",
        "run_name": "harmonia_s1",
        "out_subdir": "harmonia_s1_out",
        "init_from_stage": None,
        "init_from_hf": None,
        "snapshot_hf_subdir": "harmonia_s1/snapshots",
    },
    {
        "key": "s2",
        "config": "ml/train/configs/harmonia_s2_fim.yaml",
        "run_name": "harmonia_s2_fim",
        "out_subdir": "harmonia_s2_out",
        "init_from_stage": "s1",
        "init_from_hf": "harmonia_s1/best",
        "snapshot_hf_subdir": "harmonia_s2_fim/snapshots",
    },
    {
        "key": "s3",
        "config": "ml/train/configs/harmonia_s3_polish.yaml",
        "run_name": "harmonia_s3_polish",
        "out_subdir": "harmonia_s3_out",
        "init_from_stage": "s2",
        "init_from_hf": "harmonia_s2_fim/best",
        "snapshot_hf_subdir": None,
    },
]


def _default_pipeline_state() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "stages": {
            "s1": {"status": "pending"},
            "s2": {"status": "pending"},
            "s3": {"status": "pending"},
            "eval": {"status": "pending"},
        },
    }


def _load_or_pull_state(
    state_path: Path,
    hf_repo: str,
    hf_token: str | None,
    no_hf_push: bool,
) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    if not no_hf_push and hf_token:
        try:
            dl = hf_hub_download(
                repo_id=hf_repo,
                filename="harmonia_pipeline_state.json",
                repo_type="model",
                token=hf_token,
                force_download=True,
            )
            data = json.loads(Path(dl).read_text(encoding="utf-8"))
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print("[chained] Restored harmonia_pipeline_state.json from HF Hub", flush=True)
            return data
        except Exception:
            pass
    return _default_pipeline_state()


def _save_and_push_state(
    state: dict[str, Any],
    state_path: Path,
    hf_repo: str,
    hf_token: str | None,
    no_hf_push: bool,
    commit_msg: str,
) -> None:
    state["updated_at_epoch"] = round(time.time(), 1)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(state_path)
    if not no_hf_push and hf_token:
        try:
            HfApi(token=hf_token).upload_file(
                path_or_fileobj=str(state_path),
                path_in_repo="harmonia_pipeline_state.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message=commit_msg,
            )
        except Exception as exc:
            print(f"[chained] Non-fatal HF state push warning: {exc}", flush=True)


def _zip_dir(src_dir: Path, zip_path: Path) -> None:
    if not src_dir.exists():
        return
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(src_dir)))


def _pick_local_ckpt(stage_out: Path) -> Path | None:
    for sub in ("best_ckpt", "latest_ckpt"):
        cand = stage_out / sub
        if (cand / "model.safetensors").exists():
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ChordaCraft Chained Harmonia Pipeline (S1 -> S2 -> S3 -> Locked Eval)")
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--work_dir", type=str, default="harmonia_chained_work")
    p.add_argument("--hf_checkpoint_repo", type=str, default="Jamaludinnnnm/chordacraft-checkpoints")
    p.add_argument("--max_wall_minutes", type=float, default=675.0)
    p.add_argument("--stages", type=str, default="s1,s2,s3,eval")
    p.add_argument("--no_hf_push", action="store_true")
    p.add_argument("--max_steps_override", type=int, default=None)
    p.add_argument("--model_override", type=str, default=None)
    p.add_argument("--seq_len_override", type=int, default=None)
    args = p.parse_args(argv)

    t_session_start = time.time()
    shards_dir = Path(args.shards_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_repo = args.hf_checkpoint_repo
    hf_token = None if args.no_hf_push else (os.environ.get("HF_TOKEN", "").strip() or None)
    state_path = work_dir / "harmonia_pipeline_state.json"

    enabled = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    state = _load_or_pull_state(state_path, hf_repo, hf_token, args.no_hf_push)

    stage_outs: dict[str, Path] = {s["key"]: work_dir / s["out_subdir"] for s in STAGES}
    no_hf_flag = ["--no_hf_push"] if args.no_hf_push else []
    eval_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for st in STAGES:
        key = st["key"]
        if key not in enabled:
            continue
        cur_status = state.get("stages", {}).get(key, {}).get("status", "pending")
        if cur_status == "done":
            print(f"[chained] Stage {key} already DONE — skipping.", flush=True)
            continue

        elapsed_min = (time.time() - t_session_start) / 60.0
        remaining_min = args.max_wall_minutes - elapsed_min
        # Reserve margin for long runs; exit 0 cleanly so next Kaggle session resumes seamlessly
        if args.max_wall_minutes >= 20.0 and remaining_min < 15.0:
            print(f"[chained] Wall-clock reserve reached before {key} (remaining={remaining_min:.1f}m); exiting 0 cleanly.", flush=True)
            _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Wall-clock reserve pause before {key}")
            return 0

        stage_budget = max(1.0, remaining_min - 8.0) if args.max_wall_minutes >= 20.0 else remaining_min
        stage_out = stage_outs[key]
        stage_out.mkdir(parents=True, exist_ok=True)

        resume_args: list[str] = []
        if cur_status in ("running", "wall_clock_clean_exit"):
            local_latest = stage_out / "latest_ckpt"
            if args.no_hf_push and (local_latest / "model.safetensors").exists():
                resume_args = ["--resume_local", str(local_latest)]
            elif not args.no_hf_push and hf_token:
                resume_args = ["--resume_from_hf", f"{st['run_name']}/latest"]
            elif (local_latest / "model.safetensors").exists():
                resume_args = ["--resume_local", str(local_latest)]
        elif st["init_from_stage"]:
            prev_local = _pick_local_ckpt(stage_outs[st["init_from_stage"]])
            if prev_local is not None:
                resume_args = ["--resume_local", str(prev_local), "--weights_only_resume"]
            elif not args.no_hf_push and hf_token and st["init_from_hf"]:
                resume_args = ["--resume_from_hf", st["init_from_hf"], "--weights_only_resume"]

        state.setdefault("stages", {})[key] = {**state.get("stages", {}).get(key, {}), "status": "running"}
        _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Start stage {key}")

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "ml.train.auto_launcher",
            "--config",
            st["config"],
            "--shards_dir",
            str(shards_dir),
            "--out_dir",
            str(stage_out),
            "--hf_checkpoint_repo",
            hf_repo,
            "--max_wall_minutes",
            f"{stage_budget:.2f}",
            "--skip_audio_audit",
            "--pipeline_state_file",
            str(state_path),
            "--pipeline_stage_key",
            key,
            *no_hf_flag,
            *resume_args,
        ]
        if args.max_steps_override is not None:
            cmd.extend(["--max_steps", str(args.max_steps_override)])
        if args.model_override:
            cmd.extend(["--model_override", args.model_override])
        if args.seq_len_override is not None:
            cmd.extend(["--seq_len_override", str(args.seq_len_override)])

        print(f"[chained] Launching {key}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            state["stages"][key]["status"] = "failed"
            _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Stage {key} failed (rc={rc})")
            return rc

        rep_path = stage_out / "audit_report.json"
        if not rep_path.exists():
            raise RuntimeError(f"Missing audit_report.json after stage {key} in {stage_out}")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        st_status = rep.get("status", "unknown")

        if st_status == "wall_clock_clean_exit":
            state["stages"][key].update(
                {
                    "status": "wall_clock_clean_exit",
                    "step": rep.get("step"),
                    "total_steps": rep.get("total_steps"),
                    "tokens_seen": rep.get("tokens_seen"),
                    "best_val_loss": rep.get("metrics", {}).get("best_val_loss"),
                    "compute_used_minutes": rep.get("compute_used_minutes"),
                }
            )
            _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Wall-clock pause during {key}")
            shutil.copy2(rep_path, work_dir / f"{key}_partial_audit_report.json")
            print(f"[chained] Stage {key} paused cleanly at wall-clock limit; re-run will auto-resume.", flush=True)
            return 0

        if st_status not in ("completed_clean", "early_stopped_clean"):
            state["stages"][key]["status"] = st_status
            _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Stage {key} aborted ({st_status})")
            raise RuntimeError(f"Stage {key} terminated cleanly/non-cleanly with status={st_status}")

        # Quick 3-sample MIDI (+ optional WAV) snapshot for S1 / S2
        snap_info = None
        if st["snapshot_hf_subdir"]:
            ckpt_for_snap = _pick_local_ckpt(stage_out)
            if ckpt_for_snap is not None:
                snap_dir = stage_out / "audit_out" / "snapshots_3"
                snap_info = render_quick_midi_snapshots(
                    ckpt_dir=ckpt_for_snap,
                    shards_dir=shards_dir,
                    out_dir=snap_dir,
                    device=eval_device,
                    num_samples=3,
                    hf_repo=hf_repo if not args.no_hf_push else None,
                    hf_subdir=st["snapshot_hf_subdir"],
                    hf_token=hf_token,
                    model_override=args.model_override,
                )
                _zip_dir(snap_dir, work_dir / f"{key}_snapshots_3.zip")

        if (stage_out / "metrics.jsonl").exists():
            shutil.copy2(stage_out / "metrics.jsonl", work_dir / f"{key}_metrics.jsonl")
        shutil.copy2(rep_path, work_dir / f"{key}_audit_report.json")

        state["stages"][key].update(
            {
                "status": "done",
                "exit_reason": st_status,
                "step": rep.get("step"),
                "total_steps": rep.get("total_steps"),
                "tokens_seen": rep.get("tokens_seen"),
                "avg_tokens_per_sec": rep.get("avg_tokens_per_sec"),
                "step50_tokens_per_sec": rep.get("step50_tokens_per_sec"),
                "peak_vram_gb_per_gpu": rep.get("peak_vram_gb_per_gpu"),
                "sdpa_backend": rep.get("sdpa_backend"),
                "best_val_loss": rep.get("metrics", {}).get("best_val_loss"),
                "val_ppl": rep.get("metrics", {}).get("val_ppl"),
                "compute_used_minutes": rep.get("compute_used_minutes"),
                "snapshots": snap_info,
            }
        )
        _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, f"Stage {key} DONE")

    if "eval" in enabled and state.get("stages", {}).get("eval", {}).get("status") != "done":
        s3_ckpt = _pick_local_ckpt(stage_outs["s3"])
        s1_st = state["stages"].get("s1", {})
        s2_st = state["stages"].get("s2", {})
        s3_st = state["stages"].get("s3", {})

        total_mins = sum(float(x.get("compute_used_minutes") or 0.0) for x in (s1_st, s2_st, s3_st))
        total_toks = sum(int(x.get("tokens_seen") or 0) for x in (s1_st, s2_st, s3_st))
        throughputs = [float(x.get("avg_tokens_per_sec")) for x in (s1_st, s2_st, s3_st) if x.get("avg_tokens_per_sec")]
        mean_tps = sum(throughputs) / len(throughputs) if throughputs else 0.0
        peak_vram = max([float(x.get("peak_vram_gb_per_gpu") or 0.0) for x in (s1_st, s2_st, s3_st)], default=0.0)

        eval_out = work_dir / "eval_out"
        final_rep = evaluate_harmonia_final(
            shards_dir=shards_dir,
            ckpt_dir=s3_ckpt,
            out_dir=eval_out,
            hf_repo=hf_repo if not args.no_hf_push else None,
            hf_subdir_fallback="harmonia_s3_polish/best",
            hf_token=hf_token,
            device=eval_device,
            total_compute_minutes=round(total_mins, 2),
            total_tokens_seen=total_toks,
            avg_tokens_per_sec=round(mean_tps, 1),
            peak_vram_gb_per_gpu=peak_vram,
            model_override=args.model_override,
            no_hf_push=args.no_hf_push,
        )
        shutil.copy2(eval_out / "audit_report.json", work_dir / "audit_report.json")
        _zip_dir(eval_out / "audit_out" / "harmonia_samples", work_dir / "harmonia_samples_10.zip")

        state["stages"]["eval"] = {
            "status": "done",
            "gate_passed": final_rep.get("gate_passed"),
            "metrics": final_rep.get("metrics"),
            "gate_checks": final_rep.get("gate_checks"),
            "fim_continuity": final_rep.get("fim_continuity"),
        }
        _save_and_push_state(state, state_path, hf_repo, hf_token, args.no_hf_push, "Harmonia S1->S2->S3 & Locked Eval DONE")
        print("[chained] FULL HARMONIA PIPELINE COMPLETE:", json.dumps(final_rep, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
