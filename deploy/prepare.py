"""Build-time preparation of the public demo (run inside the container, see deploy/Dockerfile).

1. Download the public Hillstrom data from its publisher and check its SHA-256 against the file the
   models were trained on.
2. Process it exactly as in training and verify the locked split (indices + hash).
3. Install the committed model artefacts and rejoin the held-out outcomes to the saved predictions.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAINED_SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"


def main() -> None:
    import pandas as pd

    from ml.config import SPECS
    from ml.data import build_processed, download
    from ml.split import load_split

    spec = SPECS["hillstrom"]
    raw = download(spec)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    if digest != TRAINED_SHA256:
        sys.exit(f"downloaded data differs from the training data (sha256 {digest})")
    print("data checksum matches the training data")

    art = ROOT / "deploy" / "artifacts"
    shutil.copytree(art / "models", ROOT / "models", dirs_exist_ok=True)
    shutil.copytree(art / "data", ROOT / "data", dirs_exist_ok=True)

    df = build_processed("hillstrom")
    split = load_split("hillstrom", df)  # raises if the hash or row count differ
    print("locked split verified")

    d = ROOT / "models" / "hillstrom" / "visit"
    scores = pd.read_parquet(d / "test_scores.parquet")
    holdout = df.iloc[split["test_idx"]][["customer_ref", "arm", *spec.outcomes]]
    preds = scores.merge(holdout, on="customer_ref", how="left", validate="one_to_one")
    if preds["arm"].isna().any() or len(preds) != len(holdout):
        sys.exit("held-out predictions do not match the locked test set")
    preds.to_parquet(d / "test_predictions.parquet", index=False)
    (d / "test_scores.parquet").unlink()
    print(f"held-out predictions restored for {len(preds):,} customers")


if __name__ == "__main__":
    main()
