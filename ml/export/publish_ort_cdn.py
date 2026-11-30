"""Stage 06B: Autonomous Upload of Exact Installed ONNX Runtime Web WASM Binaries to HF Public CDN.

Solves Cloudflare Pages' 25 MiB per-file limit by hosting `ort-wasm-simd-threaded.jsep.wasm` (29.5 MB)
and `ort-wasm-simd-threaded.wasm` (14.8 MB) on `Jamaludinnnnm/chordacraft-onnx/resolve/main/ort/`,
verifying unauthenticated HTTP HEAD `200 OK` + `Access-Control-Allow-Origin: *`, and recording
`ort_runtime` SHA-256 + byte metadata inside `models.json`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, get_token

from ml.export.export_onnx import REPO_ROOT, sha256_file
from ml.export.publish_hf_cdn import DEFAULT_PUBLIC_ONNX_REPO, verify_public_http_head

ORT_DIST_DIR = REPO_ROOT / "web" / "node_modules" / "onnxruntime-web" / "dist"
ORT_FILES = [
    "ort-wasm-simd-threaded.jsep.wasm",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.wasm",
    "ort-wasm-simd-threaded.mjs",
]


def publish_ort_runtime_to_hf(repo_id: str = DEFAULT_PUBLIC_ONNX_REPO) -> dict[str, Any]:
    token = get_token()
    if not token:
        raise RuntimeError("No HF token found on local machine")

    ort_pkg_json = json.loads(
        (REPO_ROOT / "web" / "node_modules" / "onnxruntime-web" / "package.json").read_text(encoding="utf-8")
    )
    ort_version = str(ort_pkg_json.get("version", "1.31.1"))
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"

    web_models_path = REPO_ROOT / "web" / "public" / "models.json"
    paper_models_path = REPO_ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "models.json"
    manifest = json.loads(web_models_path.read_text(encoding="utf-8"))

    jsep_wasm = ORT_DIST_DIR / "ort-wasm-simd-threaded.jsep.wasm"
    std_wasm = ORT_DIST_DIR / "ort-wasm-simd-threaded.wasm"
    if not jsep_wasm.exists() or not std_wasm.exists():
        raise FileNotFoundError(f"Missing ORT runtime wasm files in {ORT_DIST_DIR}")

    manifest["ort_runtime"] = {
        "version": ort_version,
        "jsep_wasm": {
            "filename": jsep_wasm.name,
            "size_bytes": jsep_wasm.stat().st_size,
            "size_mb": round(jsep_wasm.stat().st_size / (1024 * 1024), 3),
            "sha256": sha256_file(jsep_wasm),
            "url": f"{base_url}/ort/{jsep_wasm.name}",
        },
        "wasm": {
            "filename": std_wasm.name,
            "size_bytes": std_wasm.stat().st_size,
            "size_mb": round(std_wasm.stat().st_size / (1024 * 1024), 3),
            "sha256": sha256_file(std_wasm),
            "url": f"{base_url}/ort/{std_wasm.name}",
        },
    }

    web_models_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paper_models_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    api = HfApi(token=token)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp)
        ort_out = stage / "ort"
        ort_out.mkdir(parents=True, exist_ok=True)
        for fname in ORT_FILES:
            src = ORT_DIST_DIR / fname
            if not src.exists():
                raise FileNotFoundError(f"Missing {src}")
            shutil.copy2(src, ort_out / fname)
        shutil.copy2(web_models_path, stage / "models.json")

        print(f"[ort-cdn] Uploading {len(ORT_FILES)} ORT v{ort_version} runtime files + models.json to {repo_id}...", flush=True)
        commit_info = api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Stage 06B: add onnxruntime-web v{ort_version} WASM runtime under ort/ & update models.json",
        )

    targets = [(f"{base_url}/models.json", web_models_path.stat().st_size)]
    for fname in ORT_FILES:
        fp = ORT_DIST_DIR / fname
        targets.append((f"{base_url}/ort/{fname}", fp.stat().st_size))

    print("[ort-cdn] Verifying unauthenticated HTTP HEAD 200 OK on all ort/ URLs...", flush=True)
    checks = verify_public_http_head(targets)

    # Specifically confirm CORS: * on the large .wasm binaries hosted via HF CDN
    for chk in checks:
        if chk["url"].endswith(".wasm") and chk["cors_allow_origin"] != "*":
            raise RuntimeError(f"Expected CORS '*' on {chk['url']}, got {chk['cors_allow_origin']!r}")

    report = {
        "repo_id": repo_id,
        "ort_version": ort_version,
        "hf_commit_url": str(getattr(commit_info, "commit_url", "")),
        "http_head_checks": checks,
        "all_200_ok_and_wasm_cors_wildcard": True,
    }
    out_rep = REPO_ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "ort_cdn_publish_report.json"
    out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    rep = publish_ort_runtime_to_hf()
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
