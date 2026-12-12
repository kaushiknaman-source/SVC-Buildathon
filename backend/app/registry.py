"""Loads trained artefacts once and keeps them in memory (single-process app)."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml.config import MODELS_DIR, REPORTS_DIR, SPECS
from ml.data import load_processed
from ml.explain import UpliftExplainer
from ml.planner import ensemble_intervals
from ml.split import load_split


class ModelNotTrained(RuntimeError):
    pass


class Bundle:
    """Everything the API needs for one (dataset, outcome)."""

    def __init__(self, dataset: str, outcome: str):
        self.spec = SPECS[dataset]
        self.dataset, self.outcome = dataset, outcome
        d = MODELS_DIR / dataset / outcome
        if not (d / "champion.json").exists():
            raise ModelNotTrained(f"No trained model for {dataset}/{outcome}. Run: python -m ml.cli all --dataset {dataset}")
        self.champion_info = json.loads((d / "champion.json").read_text())
        self.champion_name = self.champion_info["champion"]
        self.champion = joblib.load(d / f"{self.champion_name}.joblib")
        self.control_model = joblib.load(d / "control_response.joblib")
        ens_path = d / "champion_ensemble.joblib"
        self.ensemble = joblib.load(ens_path) if ens_path.exists() else None
        self.test_report = json.loads((REPORTS_DIR / f"{dataset}_{outcome}_test.json").read_text())
        self.cv_report = json.loads((REPORTS_DIR / f"{dataset}_{outcome}_cv.json").read_text())
        self.holdout_preds = pd.read_parquet(d / "test_predictions.parquet")
        self.arm_probs = np.asarray(self.test_report["arm_probabilities"])

        df = load_processed(dataset)
        split = load_split(dataset, df)
        self.dev = df.iloc[split["dev_idx"]].reset_index(drop=True)
        self.holdout = df.iloc[split["test_idx"]].reset_index(drop=True)
        self.holdout_scored = self.score(self.holdout)
        self.explainer = None

    @property
    def features(self) -> list[str]:
        return list(self.spec.features)

    def score(self, customers: pd.DataFrame) -> dict:
        X = customers[self.features]
        tau = self.champion.predict(X)
        lo = hi = None
        if self.ensemble:
            _, lo, hi = ensemble_intervals(self.ensemble, X)
        return {"tau": tau, "lo": lo, "hi": hi, "p_control": self.control_model.predict_proba(X)[:, 1]}

    def get_explainer(self) -> UpliftExplainer:
        if self.explainer is None:
            Xd, Xh = self.dev[self.features], self.holdout[self.features]
            self.explainer = UpliftExplainer(self.spec).fit(Xd, self.champion.predict(Xd), Xh, self.holdout_scored["tau"])
        return self.explainer


@lru_cache(maxsize=8)
def get_bundle(dataset: str, outcome: str) -> Bundle:
    if dataset not in SPECS:
        raise KeyError(dataset)
    return Bundle(dataset, outcome)


def trained_outcomes(dataset: str) -> list[str]:
    d = MODELS_DIR / dataset
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "champion.json").exists())
