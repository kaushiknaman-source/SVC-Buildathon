"""Locked train/test split.

The test split is created once, saved to disk with a hash, and only read by the final
evaluation. Stratified by arm x primary outcome so every arm keeps its outcome rate.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_SPLITS, SEED, SPECS, TEST_FRACTION


def _split_path(name: str):
    return DATA_SPLITS / f"{name}_split.json"


def make_split(df: pd.DataFrame, name: str, force: bool = False) -> dict:
    path = _split_path(name)
    if path.exists() and not force:
        return load_split(name, df)
    spec = SPECS[name]
    strat = df["arm"].astype(str) + "_" + df[spec.primary_outcome].astype(str)
    idx = np.arange(len(df))
    dev, test = train_test_split(idx, test_size=TEST_FRACTION, random_state=SEED, stratify=strat)
    dev, test = np.sort(dev), np.sort(test)
    record = {
        "dataset": name,
        "n_rows": int(len(df)),
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "test_hash": hashlib.sha256(test.tobytes()).hexdigest(),
        "dev_idx": dev.tolist(),
        "test_idx": test.tolist(),
    }
    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


def load_split(name: str, df: pd.DataFrame | None = None) -> dict:
    record = json.loads(_split_path(name).read_text())
    test = np.asarray(record["test_idx"], dtype=np.int64)
    if hashlib.sha256(test.tobytes()).hexdigest() != record["test_hash"]:
        raise RuntimeError("Locked test split hash mismatch - split file was modified")
    if df is not None and len(df) != record["n_rows"]:
        raise RuntimeError("Dataset row count changed since the split was locked")
    return record
