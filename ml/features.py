"""Feature preprocessing. Always fitted inside a training fold (wrapped in sklearn Pipelines)."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import DatasetSpec

# Skewed, non-negative monetary columns get log1p.
LOG_COLUMNS = {"history"}


def assert_no_leakage(feature_cols, spec: DatasetSpec) -> None:
    """Hard guard: outcome / post-treatment / treatment columns can never be features."""
    bad = sorted(set(feature_cols) & (set(spec.excluded) | set(spec.outcomes) | {spec.treatment_col, "arm"}))
    if bad:
        raise ValueError(f"Leakage guard: forbidden columns used as features: {bad}")


def build_preprocessor(spec: DatasetSpec, scale: bool) -> ColumnTransformer:
    assert_no_leakage(spec.features, spec)
    log_cols = [c for c in spec.numeric if c in LOG_COLUMNS]
    plain_cols = [c for c in spec.numeric if c not in LOG_COLUMNS]
    num_steps = [("scale", StandardScaler())] if scale else []
    transformers = []
    if log_cols:
        transformers.append(("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] + num_steps), log_cols))
    if plain_cols:
        transformers.append(("num", Pipeline(num_steps) if num_steps else "passthrough", plain_cols))
    if spec.categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(spec.categorical)))
    if spec.binary:
        transformers.append(("bin", "passthrough", list(spec.binary)))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
