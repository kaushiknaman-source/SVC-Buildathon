"""Assemble the Hugging Face Space folder: committed source + trained models + the locked split indices.

    python deploy/build_space.py build/space

Raw and processed data are NOT included; the Space downloads the public dataset at build time and checks
its SHA-256. Only the artefacts the read-only demo needs are copied:
  - models/hillstrom/visit (champion, bootstrap ensemble, control model, held-out predictions)
  - models/criteo/visit/champion.json (the Criteo view in the Model lab reads the saved reports)
  - data/splits/hillstrom_split.json (locked test indices + hash, so the demo uses the same held-out customers)
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTEFACTS = [
    "models/hillstrom/visit/champion.json",
    "models/hillstrom/visit/control_response.joblib",
    "models/hillstrom/visit/champion_ensemble.joblib",
    "models/hillstrom/visit/test_predictions.parquet",
    "models/criteo/visit/champion.json",
    "data/splits/hillstrom_split.json",
]


def main(out: str) -> None:
    dest = Path(out).resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    # 1. committed source only (git archive ignores .env, data, node_modules, local databases)
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest, filter="data")
    # 2. trained artefacts
    import json
    champion = json.loads((ROOT / "models/hillstrom/visit/champion.json").read_text())["champion"]
    for rel in ARTEFACTS + [f"models/hillstrom/visit/{champion}.joblib"]:
        src = ROOT / rel
        if not src.exists():
            sys.exit(f"missing {rel}: train the models first (python -m ml.cli all --dataset hillstrom)")
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
    # 3. Space config at the root
    shutil.copy2(ROOT / "deploy/huggingface/Dockerfile", dest / "Dockerfile")
    shutil.copy2(ROOT / "deploy/huggingface/README.md", dest / "README.md")
    (dest / ".dockerignore").write_text("**/node_modules\n**/.venv\n**/__pycache__\nfrontend/dist\ndata/raw\ndata/processed\n*.db\n.env\n")
    for leftover in ("docs/submission", "docs/screenshots"):  # not needed in the running app
        shutil.rmtree(dest / leftover, ignore_errors=True)
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"Space folder ready: {dest} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/space")
