"""ChordaCraft v1 — Stage O1 CPU Probe Kernel (kaggle/cpu_prep).

Permanent slug: johndoee32/chordacraft-cpu-prep
Responsibilities in Stage O1:
1. Inspect Kaggle CPU / RAM / disk environment.
2. Verify Zenodo PDMX record (14648209) & Google Magenta Groove MIDI Dataset reachability.
3. Check HF_TOKEN availability WITHOUT printing secret values.
   (Gracefully exits 0 on first push before Secret is bound in Kaggle Web UI.)
4. Probe pre-installed MIDI/MusicXML/Parquet/TensorBoard/Audio packages and write probe_cpu_report.json.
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
GMD_ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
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


def probe_zenodo_pdmx() -> dict:
    req = urllib.request.Request(
        ZENODO_PDMX_API,
        headers={"Accept": "application/json", "User-Agent": "ChordaCraft-Probe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            record = json.loads(resp.read().decode("utf-8"))
        files = []
        target_names = {"PDMX.csv", "subset_paths.tar.gz", "mxl.tar.gz", "data.tar.gz"}
        found_targets = []
        for f in record.get("files", []):
            key = f.get("key", "")
            size_mb = round(f.get("size", 0) / (1024 * 1024), 2)
            files.append({"key": key, "size_mb": size_mb, "checksum": f.get("checksum")})
            if key in target_names:
                found_targets.append(key)
        return {
            "ok": True,
            "record_id": record.get("id"),
            "doi": record.get("doi"),
            "title": record.get("metadata", {}).get("title"),
            "license": record.get("metadata", {}).get("license", {}).get("id"),
            "target_files_found": sorted(found_targets),
            "target_files_missing": sorted(target_names - set(found_targets)),
            "files": files,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def probe_gmd_head() -> dict:
    req = urllib.request.Request(
        GMD_ZIP_URL,
        method="HEAD",
        headers={"User-Agent": "ChordaCraft-Probe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            cl = resp.headers.get("Content-Length")
            return {
                "ok": resp.status == 200,
                "status": resp.status,
                "content_length_mb": round(int(cl) / (1024 * 1024), 2) if cl else None,
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def probe_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        return None
    return None


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    disk = shutil.disk_usage(work_dir)

    packages = [
        "pandas",
        "pyarrow",
        "music21",
        "symusic",
        "miditok",
        "mido",
        "huggingface_hub",
        "tensorboard",
        "fluidsynth",
    ]
    pkg_status = {p: importlib.util.find_spec(p) is not None for p in packages}

    hf_token = get_secret("HF_TOKEN")

    report = {
        "stage": "O1_probe_cpu",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_gb": probe_ram_gb(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "secrets": {
            "HF_TOKEN": verify_hf_token(hf_token),
        },
        "zenodo_pdmx": probe_zenodo_pdmx(),
        "gmd_midionly": probe_gmd_head(),
        "packages": pkg_status,
        "binaries": {
            "fluidsynth_cli": shutil.which("fluidsynth") is not None,
            "mscore": shutil.which("mscore") is not None or shutil.which("musescore") is not None,
        },
    }

    out_path = work_dir / "probe_cpu_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
