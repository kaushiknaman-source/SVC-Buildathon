"""Dataset acquisition, validation and processing.

Processed frame layout (one row per customer):
    customer_ref | <feature columns> | arm (int, 0 = control) | <outcome columns>
"""
from __future__ import annotations

import gzip
import hashlib
import io
import urllib.request

import numpy as np
import pandas as pd

from .config import CRITEO_SAMPLE_FRACTION, DATA_PROCESSED, DATA_RAW, SEED, SPECS, DatasetSpec


class DataValidationError(ValueError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(spec: DatasetSpec, force: bool = False):
    """Download the raw dataset. Criteo is streamed and randomly sampled (the file is sorted by
    treatment, so taking the first rows would give a treated-only sample)."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / spec.raw_file
    if out.exists() and not force:
        return out
    if spec.name == "criteo":
        rng = np.random.default_rng(SEED)
        chunks = []
        with urllib.request.urlopen(spec.url) as resp, gzip.GzipFile(fileobj=resp) as gz:
            reader = pd.read_csv(io.TextIOWrapper(gz), chunksize=1_000_000)
            for chunk in reader:
                chunks.append(chunk[rng.random(len(chunk)) < CRITEO_SAMPLE_FRACTION])
        df = pd.concat(chunks, ignore_index=True)
        df.to_parquet(out, index=False)
    else:
        urllib.request.urlretrieve(spec.url, out)
    return out


def load_raw(spec: DatasetSpec) -> pd.DataFrame:
    path = DATA_RAW / spec.raw_file
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m ml.cli download --dataset {spec.name}")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def validate(df: pd.DataFrame, spec: DatasetSpec) -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    problems = []
    required = set(spec.features) | {spec.treatment_col} | set(spec.outcomes)
    missing = sorted(required - set(df.columns))
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems
    unknown_arms = set(df[spec.treatment_col].unique()) - set(spec.arm_map)
    if unknown_arms:
        problems.append(f"unknown treatment values: {sorted(map(str, unknown_arms))}")
    for col in list(spec.features) + list(spec.outcomes):
        n = int(df[col].isna().sum())
        if n:
            problems.append(f"column '{col}' has {n} missing values")
    for col in spec.outcomes:
        if col != "spend" and not set(df[col].dropna().unique()) <= {0, 1}:
            problems.append(f"outcome '{col}' must be binary 0/1")
    for col in spec.numeric:
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"column '{col}' must be numeric")
    return problems


def process(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    problems = validate(df, spec)
    if problems:
        raise DataValidationError("; ".join(problems))
    out = df[list(spec.features)].copy()
    out.insert(0, "customer_ref", [f"C{i:07d}" for i in range(len(df))])
    out["arm"] = df[spec.treatment_col].map(spec.arm_map).astype(int).values
    for col in spec.outcomes:
        out[col] = df[col].astype(float if col == "spend" else int).values
    return out.reset_index(drop=True)


def processed_path(spec: DatasetSpec):
    return DATA_PROCESSED / f"{spec.name}.parquet"


def build_processed(name: str) -> pd.DataFrame:
    spec = SPECS[name]
    df = process(load_raw(spec), spec)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path(spec), index=False)
    return df


def load_processed(name: str) -> pd.DataFrame:
    spec = SPECS[name]
    path = processed_path(spec)
    if not path.exists():
        return build_processed(name)
    return pd.read_parquet(path)
