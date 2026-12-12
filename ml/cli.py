"""Command-line entry point.

    python -m ml.cli download --dataset hillstrom
    python -m ml.cli train    --dataset hillstrom [--outcome visit]
    python -m ml.cli all      --dataset hillstrom
"""
from __future__ import annotations

import argparse
import time

from .config import SPECS
from .data import build_processed, download, sha256_file
from .split import make_split
from .train import cv_policy_report, evaluate_on_test, fit_ensemble, run_cv


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ml.cli")
    ap.add_argument("command", choices=["download", "process", "cv", "test", "ensemble", "cvpolicy", "train", "all"])
    ap.add_argument("--dataset", default="hillstrom", choices=sorted(SPECS))
    ap.add_argument("--outcome", default=None)
    ap.add_argument("--allow-reeval", action="store_true", help="re-run the locked test evaluation (recorded)")
    a = ap.parse_args(argv)
    spec = SPECS[a.dataset]
    t0 = time.time()
    if a.command in ("download", "all"):
        path = download(spec)
        print(f"downloaded {path} sha256={sha256_file(path)}")
    if a.command in ("process", "all"):
        df = build_processed(a.dataset)
        rec = make_split(df, a.dataset)
        print(f"processed {len(df)} rows; locked split dev={len(rec['dev_idx'])} test={len(rec['test_idx'])}")
    if a.command in ("cv", "train", "all"):
        print("cross-validation (dev set only):")
        r = run_cv(a.dataset, a.outcome)
        print(f"selected strategy by CV: {r['selected_strategy']}; uplift champion: {r['champion_uplift_learner']}")
    if a.command in ("test", "train", "all"):
        print("locked test evaluation:")
        evaluate_on_test(a.dataset, a.outcome, allow_reeval=a.allow_reeval)
    if a.command in ("ensemble", "train", "all"):
        fit_ensemble(a.dataset, a.outcome)
    if a.command in ("cvpolicy", "train", "all"):
        print("out-of-fold policy evaluation (dev set, secondary evidence):")
        cv_policy_report(a.dataset, a.outcome)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
