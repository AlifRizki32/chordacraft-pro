"""End-to-end Stage 02 orchestrator for Kaggle CPU (PDMX + GMD -> Rust PyO3 shards + HF Hub)."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

from ml.data.filter_pdmx import select_pdmx_candidates, stream_and_filter_pdmx
from ml.data.groove_map import GMD_URL, process_gmd_dataset
from ml.data.split_and_shard import finalize_splits_and_shards

ZENODO_PDMX_API = "https://zenodo.org/api/records/14648209"


def download_file(url: str, dest: Path, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[download] Using cached {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            print(f"[download] Fetching {dest.name} (attempt {attempt}/{retries})...")
            req = urllib.request.Request(url, headers={"User-Agent": "ChordaCraft-Stage02/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dest, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_dest.replace(dest)
            print(f"[download] Done {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MB)")
            return dest
        except Exception as exc:
            print(f"[download] Attempt {attempt} failed for {dest.name}: {exc}")
            if attempt == retries:
                raise
            time.sleep(3 * attempt)
    return dest


def fetch_zenodo_urls() -> dict[str, str]:
    req = urllib.request.Request(
        ZENODO_PDMX_API,
        headers={"Accept": "application/json", "User-Agent": "ChordaCraft-Stage02/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))
    return {f["key"]: f["links"]["self"] for f in record.get("files", [])}


def upload_artifacts_to_hf(
    out_dir: Path,
    audit_dir: Path,
    hf_dataset_repo: str,
    hf_audit_repo: str,
    hf_token: str,
) -> None:
    api = HfApi(token=hf_token)
    print(f"[hf] Uploading shards folder {out_dir} -> dataset:{hf_dataset_repo}")
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=hf_dataset_repo,
        repo_type="dataset",
        commit_message="Stage 02: PDMX + Groove uint16 shards, split_manifest, golden_vectors",
    )
    print(f"[hf] Uploading 50 chord audit samples {audit_dir} -> model:{hf_audit_repo}/stage02_chord_audit")
    api.upload_folder(
        folder_path=str(audit_dir),
        path_in_repo="stage02_chord_audit",
        repo_id=hf_audit_repo,
        repo_type="model",
        commit_message="Stage 02: 50 random Chord Annotator audit samples (.mid/.wav/summary)",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="ChordaCraft v1 Stage 02 Data Pipeline")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/stage02_work"))
    parser.add_argument("--out-dir", type=Path, default=Path("stage02_out"))
    parser.add_argument("--audit-dir", type=Path, default=Path("audit_out/chord_audit"))
    parser.add_argument("--hf-dataset-repo", type=str, default="Jamaludinnnnm/chordacraft-pdmx-shards")
    parser.add_argument("--hf-audit-repo", type=str, default="Jamaludinnnnm/chordacraft-checkpoints")
    parser.add_argument("--skip-hf-upload", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch Zenodo URLs & download PDMX.csv, subset_paths.tar.gz, data.tar.gz (skip pdf.tar.gz 9.6 GB)
    urls = fetch_zenodo_urls()
    pdmx_csv = download_file(urls["PDMX.csv"], args.work_dir / "PDMX.csv")
    subset_tar = download_file(urls["subset_paths.tar.gz"], args.work_dir / "subset_paths.tar.gz")
    data_tar = download_file(urls["data.tar.gz"], args.work_dir / "data.tar.gz")
    gmd_zip = download_file(GMD_URL, args.work_dir / "groove-v1.0.0-midionly.zip")

    # 2. CSV candidate pre-filter (Stages 1-2 + loose Stage 3)
    candidates, csv_funnel = select_pdmx_candidates(pdmx_csv, subset_tar)
    print(f"[pdmx] CSV funnel: {json.dumps(csv_funnel)}")

    # 3. Stream data.tar.gz & process candidates in parallel via Rust PyO3
    pdmx_records, stream_stats = stream_and_filter_pdmx(data_tar, candidates)
    print(f"[pdmx] Stream stats: {json.dumps(stream_stats)}")

    # 4. Process GMD official 897/124/129 split
    gmd_result = process_gmd_dataset(gmd_zip)
    print(f"[groove] Stats: {json.dumps({k: v for k, v in gmd_result['stats'].items() if k != 'sample_items'})}")

    # 5. Split anti-leakage, patch Density_1..4, write uint16 shards, render 50 audit WAVs, build 200 golden vectors
    summary = finalize_splits_and_shards(pdmx_records, gmd_result, args.out_dir, args.audit_dir)
    summary["pdmx_csv_funnel"] = csv_funnel
    summary["pdmx_stream_stats"] = stream_stats
    summary["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)

    (args.out_dir / "stage02_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[stage02] Summary:\n{json.dumps(summary, indent=2)}")

    # 6. Upload to HF Hub
    if not args.skip_hf_upload:
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            raise RuntimeError("HF_TOKEN environment variable missing for HF Hub upload")
        upload_artifacts_to_hf(
            args.out_dir,
            args.audit_dir,
            args.hf_dataset_repo,
            args.hf_audit_repo,
            hf_token,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
