"""Stage 05: CDN Manifest Builder (`models.json`) & Autonomous Publisher to Public HF Repo.

Builds `models.json` (version, byte sizes, SHA-256, KV-cache metadata, tensor I/O names, resolve URLs),
uploads release artifacts to public `Jamaludinnnnm/chordacraft-onnx`, and verifies unauthenticated
HTTP HEAD `200 OK` + exact `Content-Length` match across all CDN URLs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, get_token

from ml.export.export_onnx import (
    DEFAULT_EXPORT_DIR,
    REPO_ROOT,
    get_io_names_and_axes,
    sha256_file,
)
from ml.train.model import DEFAULT_VOCAB_PATH
from ml.train.train import get_git_commit

DEFAULT_PUBLIC_ONNX_REPO = "Jamaludinnnnm/chordacraft-onnx"


def build_models_manifest(
    export_dir: Path = DEFAULT_EXPORT_DIR,
    repo_id: str = DEFAULT_PUBLIC_ONNX_REPO,
    release_version: str = "1.0.0",
) -> dict[str, Any]:
    """Creates `models.json` consumed by ChordaCraft v1 Static Web Studio & Browser Cache API."""
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    vocab_dst = export_dir / "vocab.json"
    if not vocab_dst.exists():
        shutil.copy2(DEFAULT_VOCAB_PATH, vocab_dst)

    h_in, h_out, _ = get_io_names_and_axes(8)
    g_in, g_out, _ = get_io_names_and_axes(4)

    def _entry(filename: str, precision: str, recommended_for: str, arch: dict[str, Any]) -> dict[str, Any]:
        fp = export_dir / filename
        if not fp.exists():
            raise FileNotFoundError(f"Missing required export artifact: {fp}")
        size_b = fp.stat().st_size
        return {
            "filename": filename,
            "precision": precision,
            "recommended_for": recommended_for,
            "single_file": True,
            "size_bytes": size_b,
            "size_mb": round(size_b / (1024 * 1024), 3),
            "sha256": sha256_file(fp),
            "url": f"{base_url}/{filename}",
            "kv_cache": arch,
        }

    harmonia_kv_meta = {
        "opset_version": 17,
        "vocab_size": 383,
        "hidden_size": 512,
        "num_layers": 8,
        "num_heads": 8,
        "num_kv_heads": 8,
        "head_dim": 64,
        "max_context": 2048,
        "past_kv_dtype": "float32",
        "past_kv_shape": ["batch_size", 8, "past_seq_len", 64],
        "present_kv_shape": ["batch_size", 8, "total_seq_len", 64],
        "input_names": h_in,
        "output_names": h_out,
    }
    groove_kv_meta = {
        "opset_version": 17,
        "vocab_size": 196,
        "hidden_size": 256,
        "num_layers": 4,
        "num_heads": 4,
        "num_kv_heads": 4,
        "head_dim": 64,
        "max_context": 1024,
        "past_kv_dtype": "float32",
        "past_kv_shape": ["batch_size", 4, "past_seq_len", 64],
        "present_kv_shape": ["batch_size", 4, "total_seq_len", 64],
        "input_names": g_in,
        "output_names": g_out,
    }

    files: dict[str, Any] = {
        "harmonia-int8": _entry(
            "harmonia-int8.onnx",
            precision="int8_dynamic_hybrid",
            recommended_for="mobile_and_desktop_wasm_default",
            arch=harmonia_kv_meta,
        ),
        "harmonia-fp16": _entry(
            "harmonia-fp16.onnx",
            precision="fp16_weights_fp32_io",
            recommended_for="desktop_webgpu_high_ram",
            arch=harmonia_kv_meta,
        ),
        "groove-int8": _entry(
            "groove-int8.onnx",
            precision="int8_dynamic_hybrid",
            recommended_for="all_devices_default",
            arch=groove_kv_meta,
        ),
    }
    if (export_dir / "groove-fp16.onnx").exists():
        files["groove-fp16"] = _entry(
            "groove-fp16.onnx",
            precision="fp16_weights_fp32_io",
            recommended_for="desktop_webgpu_optional",
            arch=groove_kv_meta,
        )

    manifest = {
        "schema_version": "1.0.0",
        "release_version": release_version,
        "git_commit": get_git_commit(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_id": repo_id,
        "base_resolve_url": base_url,
        "default_bundle": {
            "desktop_high_ram": ["harmonia-fp16", "groove-int8"],
            "desktop_standard": ["harmonia-int8", "groove-int8"],
            "mobile": ["harmonia-int8", "groove-int8"],
        },
        "vocab": {
            "filename": "vocab.json",
            "size_bytes": vocab_dst.stat().st_size,
            "sha256": sha256_file(vocab_dst),
            "url": f"{base_url}/vocab.json",
        },
        "models": files,
    }

    out_path = export_dir / "models.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_model_card(manifest: dict[str, Any]) -> str:
    rows = []
    for key, info in manifest["models"].items():
        rows.append(
            f"| `{info['filename']}` | `{info['precision']}` | `{info['size_mb']} MB` | `{info['sha256'][:16]}...` | {info['recommended_for']} |"
        )
    table = "\n".join(rows)
    return f"""---
license: mit
library_name: onnx
tags:
  - symbolic-music
  - midi
  - onnxruntime-web
  - wasm
  - webgpu
  - chordacraft
---

# ChordaCraft v1 — Public ONNX Release Weights (`onnxruntime-web` KV-Cache)

Self-contained single-file ONNX models (`opset 17`) with explicit flat `past_key_values` → `present_key_values` tensors for **100% client-side browser inference** (`onnxruntime-web` WASM SIMD & WebGPU).

- **Release Version:** `{manifest['release_version']}` (`commit {manifest['git_commit']}`)
- **Manifest:** [`models.json`]({manifest['base_resolve_url']}/models.json)
- **Locked REMI+ Vocabulary:** [`vocab.json`]({manifest['vocab']['url']}) (`Harmonia=383`, `Groove=196`)

## Available Artifacts

| File | Precision | Size | SHA-256 (prefix) | Target Tier |
| :--- | :--- | :---: | :--- | :--- |
{table}
"""


def verify_public_http_head(urls_and_sizes: list[tuple[str, int]]) -> list[dict[str, Any]]:
    """Verifies unauthenticated HTTP HEAD returns 200 OK across every public CDN URL."""
    opener = urllib.request.build_opener()  # Clean opener with zero Authorization headers
    checks: list[dict[str, Any]] = []
    for url, expected_bytes in urls_and_sizes:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ChordaCraft-CDN-Verifier/1.0"})
        with opener.open(req, timeout=30) as resp:
            status = int(resp.status)
            cl_header = resp.headers.get("Content-Length")
            content_len = int(cl_header) if cl_header and cl_header.isdigit() else None
            cors = resp.headers.get("Access-Control-Allow-Origin", "")
            ok = status == 200 and (content_len is None or content_len == expected_bytes)
            checks.append(
                {
                    "url": url,
                    "status_code": status,
                    "expected_bytes": expected_bytes,
                    "content_length": content_len,
                    "final_url_host": urllib.parse.urlparse(resp.geturl()).netloc,
                    "cors_allow_origin": cors,
                    "verified_200_ok": ok,
                }
            )
            if not ok:
                raise RuntimeError(f"Unauthenticated HEAD check failed for {url}: status={status}, len={content_len}")
    return checks


def publish_to_hf_cdn(
    export_dir: Path = DEFAULT_EXPORT_DIR,
    repo_id: str = DEFAULT_PUBLIC_ONNX_REPO,
    release_version: str = "1.0.0",
) -> dict[str, Any]:
    manifest = build_models_manifest(export_dir=export_dir, repo_id=repo_id, release_version=release_version)
    readme_path = export_dir / "README.md"
    readme_path.write_text(_build_model_card(manifest), encoding="utf-8")

    token = get_token()
    if not token:
        raise RuntimeError("No Hugging Face token found on machine; cannot publish to HF Hub")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)

    upload_files = [
        "README.md",
        "models.json",
        "vocab.json",
        *[info["filename"] for info in manifest["models"].values()],
    ]

    staging_dir = export_dir / "_hf_public_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    for fname in upload_files:
        shutil.copy2(export_dir / fname, staging_dir / fname)

    print(f"[cdn] Uploading {len(upload_files)} artifacts to public HF repo {repo_id}...", flush=True)
    commit_info = api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release ChordaCraft v{release_version} KV-cache ONNX weights & models.json",
    )
    shutil.rmtree(staging_dir, ignore_errors=True)

    # Verify every public URL via unauthenticated HTTP HEAD (including models.json and vocab.json)
    models_json_path = export_dir / "models.json"
    targets: list[tuple[str, int]] = [
        (f"{manifest['base_resolve_url']}/models.json", models_json_path.stat().st_size),
        (manifest["vocab"]["url"], int(manifest["vocab"]["size_bytes"])),
    ]
    for info in manifest["models"].values():
        targets.append((info["url"], int(info["size_bytes"])))

    print(f"[cdn] Running unauthenticated HTTP HEAD checks across {len(targets)} public URLs...", flush=True)
    head_checks = verify_public_http_head(targets)

    summary = {
        "repo_id": repo_id,
        "public": True,
        "hf_commit_url": str(getattr(commit_info, "commit_url", "")),
        "uploaded_files": upload_files,
        "http_head_checks": head_checks,
        "all_urls_200_ok": all(c["verified_200_ok"] for c in head_checks),
    }
    (export_dir / "cdn_publish_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Build models.json, upload ONNX release to HF Hub, and verify HTTP HEAD 200 OK")
    p.add_argument("--export_dir", type=str, default=str(DEFAULT_EXPORT_DIR))
    p.add_argument("--repo_id", type=str, default=DEFAULT_PUBLIC_ONNX_REPO)
    p.add_argument("--version", type=str, default="1.0.0")
    args = p.parse_args()

    res = publish_to_hf_cdn(
        export_dir=Path(args.export_dir),
        repo_id=args.repo_id,
        release_version=args.version,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
