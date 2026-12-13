"""Copy what the public demo needs from the local training run into deploy/artifacts/ (committed).

    python deploy/export_artifacts.py

Included: the Hillstrom champion model, its 20-member bootstrap ensemble, the no-contact response model,
the held-out predictions WITHOUT the dataset's outcome columns, the locked split indices, and the Criteo
champion name (its Model lab view reads the saved reports). No raw or processed data is included: the server
downloads the public dataset at build time and deploy/prepare.py rejoins the outcomes from it.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "artifacts"
DATA_COLUMNS = ("arm", "visit", "conversion", "spend")  # restored from the downloaded data at build time


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    src = ROOT / "models" / "hillstrom" / "visit"
    champion = json.loads((src / "champion.json").read_text())["champion"]
    dst = OUT / "models" / "hillstrom" / "visit"
    dst.mkdir(parents=True)
    for name in ("champion.json", f"{champion}.joblib", "champion_ensemble.joblib", "control_response.joblib"):
        shutil.copy2(src / name, dst / name)
    preds = pd.read_parquet(src / "test_predictions.parquet")
    preds.drop(columns=[c for c in DATA_COLUMNS if c in preds.columns]).to_parquet(dst / "test_scores.parquet", index=False)
    (OUT / "models" / "criteo" / "visit").mkdir(parents=True)
    shutil.copy2(ROOT / "models" / "criteo" / "visit" / "champion.json", OUT / "models" / "criteo" / "visit" / "champion.json")
    (OUT / "data" / "splits").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "splits" / "hillstrom_split.json", OUT / "data" / "splits" / "hillstrom_split.json")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"artefacts written to {OUT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
