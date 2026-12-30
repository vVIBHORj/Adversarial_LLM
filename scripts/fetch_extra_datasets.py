"""Download the supplementary prompt-injection datasets once, into data/raw/extra/<id>/.

Network is used only here. Experiments read the local copies, verified against the SHA-256
values this script writes to data/manifests/extra_datasets.json. Downloaded content is data:
nothing from these sources is imported or executed.

    .venv\\Scripts\\python.exe scripts\\fetch_extra_datasets.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "data" / "raw" / "extra"
MANIFEST = ROOT / "data" / "manifests" / "extra_datasets.json"
DATA_SUFFIXES = {".csv", ".json", ".jsonl", ".parquet", ".tsv", ".txt", ".xlsx"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_deepset(dest: Path) -> dict:
    from datasets import load_dataset

    ds = load_dataset("deepset/prompt-injections")
    dest.mkdir(parents=True, exist_ok=True)
    for split in ds:
        ds[split].to_json(dest / f"{split}.jsonl", force_ascii=False)
    return {"source_url": "https://huggingface.co/datasets/deepset/prompt-injections"}


def fetch_kaggle(dest: Path) -> dict:
    import kagglehub

    path = Path(kagglehub.dataset_download("cyberprince/prompt-injection-and-benign-prompt-dataset"))
    dest.mkdir(parents=True, exist_ok=True)
    for f in path.rglob("*"):
        if f.is_file() and f.suffix.lower() in DATA_SUFFIXES:
            shutil.copy2(f, dest / f.name)
    return {"source_url": "https://www.kaggle.com/datasets/cyberprince/prompt-injection-and-benign-prompt-dataset"}


def fetch_github(dest: Path) -> dict:
    url = "https://github.com/mirzaakhi/prompt-injection-detection-dataset.git"
    tmp = dest.parent / f".{dest.name}_clone"
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run(["git", "clone", "--depth", "1", url, str(tmp)], check=True)
    commit = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    dest.mkdir(parents=True, exist_ok=True)
    for f in tmp.rglob("*"):
        if ".git" in f.parts or not f.is_file():
            continue
        if f.suffix.lower() in DATA_SUFFIXES or f.name.lower().startswith(("readme", "license")):
            shutil.copy2(f, dest / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"source_url": url, "commit": commit}


SOURCES = {
    "deepset_prompt_injections": fetch_deepset,
    "kaggle_cyberprince_pi_benign": fetch_kaggle,
    "github_mirzaakhi_pi_detection": fetch_github,
}


def main(selected: list[str]) -> None:
    EXTRA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"datasets": {}}
    for ds_id, fetch in SOURCES.items():
        if selected and ds_id not in selected:
            continue
        dest = EXTRA / ds_id
        print(f"== {ds_id}")
        try:
            meta = fetch(dest)
        except Exception as exc:  # noqa: BLE001 - report and continue with the others
            print(f"   FAILED: {type(exc).__name__}: {exc}")
            continue
        files = {f.name: {"sha256": sha256(f), "bytes": f.stat().st_size}
                 for f in sorted(dest.iterdir()) if f.is_file()}
        manifest["datasets"][ds_id] = {**meta, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                       "files": files}
        for name, info in files.items():
            print(f"   {name:<40} {info['bytes']:>10} bytes  {info['sha256'][:12]}")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written: {MANIFEST}")


if __name__ == "__main__":
    main(sys.argv[1:])
