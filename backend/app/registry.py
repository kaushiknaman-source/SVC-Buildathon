"""Loads trained artefacts once and keeps them in memory (single-process app)."""
from __future__ import annotations

import json
import threading
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml import metrics as M
from ml.config import MODELS_DIR, REPORTS_DIR, SPECS
from ml.data import load_processed
from ml.explain import UpliftExplainer
from ml.planner import compare_strategies_on_holdout, customer_groups
from ml.split import load_split


class ModelNotTrained(RuntimeError):
    pass


def model_dir(dataset: str, outcome: str):
    return MODELS_DIR / dataset / outcome


def load_reports(dataset: str, outcome: str) -> dict:
    """Saved evaluation reports only (no data or models): enough for the Model lab."""
    d = model_dir(dataset, outcome)
    if not (d / "champion.json").exists():
        raise ModelNotTrained(f"No trained model for {dataset}/{outcome}. Run: python -m ml.cli all --dataset {dataset}")
    pol = REPORTS_DIR / f"{dataset}_{outcome}_cv_policy.json"
    return {
        "champion": json.loads((d / "champion.json").read_text())["champion"],
        "test": json.loads((REPORTS_DIR / f"{dataset}_{outcome}_test.json").read_text()),
        "cv": json.loads((REPORTS_DIR / f"{dataset}_{outcome}_cv.json").read_text()),
        "cv_policy": json.loads(pol.read_text()) if pol.exists() else None,
    }


class Bundle:
    """Everything the API needs to score customers for one (dataset, outcome)."""

    # strategies shown in the app's comparison (the champion is added per bundle)
    COMPARED = ("random", "blanket", "propensity")

    def __init__(self, dataset: str, outcome: str):
        self.spec = SPECS[dataset]
        self.dataset, self.outcome = dataset, outcome
        d = model_dir(dataset, outcome)
        reports = load_reports(dataset, outcome)
        self.champion_name = reports["champion"]
        self.test_report, self.cv_report = reports["test"], reports["cv"]
        self.champion = joblib.load(d / f"{self.champion_name}.joblib")
        self.control_model = joblib.load(d / "control_response.joblib")
        ens_path = d / "champion_ensemble.joblib"
        self.ensemble = joblib.load(ens_path) if ens_path.exists() else None
        self.holdout_preds = pd.read_parquet(d / "test_predictions.parquet")
        self.arm_probs = np.asarray(self.test_report["arm_probabilities"])

        df = load_processed(dataset)
        split = load_split(dataset, df)
        self.dev = df.iloc[split["dev_idx"]].reset_index(drop=True)
        self.holdout = df.iloc[split["test_idx"]].reset_index(drop=True)
        self.holdout_members = self._member_predictions(self.holdout)
        self.holdout_scored = self.score(self.holdout, members=self.holdout_members)
        self.holdout_index = {ref: i for i, ref in enumerate(self.holdout["customer_ref"])}
        self.explainer = None
        self._lock = threading.Lock()
        self._comparisons: dict[float, list[dict]] = {}

    @property
    def features(self) -> list[str]:
        return list(self.spec.features)

    def _member_predictions(self, customers: pd.DataFrame):
        if not self.ensemble:
            return None
        X = customers[self.features]
        return np.stack([m.predict(X) for m in self.ensemble])  # (members, n, arms-1)

    def score(self, customers: pd.DataFrame, members=None) -> dict:
        """Uplift per e-mail (tau), its refit range (lo, hi), and response chances without and with each e-mail."""
        X = customers[self.features]
        tau = self.champion.predict(X)
        if members is None:
            members = self._member_predictions(customers)
        lo = hi = None
        if members is not None:
            lo, hi = np.quantile(members, 0.05, axis=0), np.quantile(members, 0.95, axis=0)
        p0 = self.control_model.predict_proba(X)[:, 1]
        # chance of responding if sent e-mail k, implied by the same models (no-contact chance + uplift)
        return {"tau": tau, "lo": lo, "hi": hi, "members": members, "p_control": p0,
                "p_response": np.clip(p0[:, None] + tau, 0.0, 1.0)}

    def groups(self, scored: dict, breakeven: float = 0.0) -> np.ndarray:
        return customer_groups(scored["tau"], scored["lo"], scored["hi"], scored["p_control"], breakeven=breakeven)

    def get_explainer(self) -> UpliftExplainer:
        with self._lock:
            if self.explainer is None:
                Xd, Xh = self.dev[self.features], self.holdout[self.features]
                self.explainer = UpliftExplainer(self.spec).fit(Xd, self.champion.predict(Xd), Xh, self.holdout_scored["tau"])
        return self.explainer

    def strategy_comparison(self, budget_frac: float) -> list[dict]:
        """Measured extra responses on the held-out customers for each strategy at this budget (cached)."""
        key = round(float(budget_frac), 4)
        if key not in self._comparisons:
            learners = [l for l in (*self.COMPARED, self.champion_name) if f"{l}__a1" in self.holdout_preds.columns]
            comp = compare_strategies_on_holdout(self.holdout_preds, self.arm_probs, self.spec.n_arms, key, self.outcome, learners)
            arm, y = self.holdout_preds["arm"].to_numpy(), self.holdout_preds[self.outcome].to_numpy()
            everyone = M.budget_policy(self.holdout_preds[[f"blanket__a{k}" for k in range(1, self.spec.n_arms)]].to_numpy(), 1.0)
            p, lo, hi = M.bootstrap_ci(lambda i: M.incremental_responses(everyone[i], arm[i], y[i], self.arm_probs), len(y), 300, seed=0)
            comp.insert(0, {"strategy": "contact_everyone", "incremental_responses": p, "ci": [lo, hi],
                            "contacts": len(y), "n_customers": len(y)})
            self._comparisons[key] = comp
        return self._comparisons[key]


_bundle_lock = threading.Lock()


@lru_cache(maxsize=8)
def _load(dataset: str, outcome: str) -> Bundle:
    return Bundle(dataset, outcome)


def get_bundle(dataset: str, outcome: str) -> Bundle:
    if dataset not in SPECS:
        raise KeyError(dataset)
    with _bundle_lock:  # one load at a time, so concurrent first requests do not load twice
        return _load(dataset, outcome)


def trained_outcomes(dataset: str) -> list[str]:
    d = MODELS_DIR / dataset
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "champion.json").exists())
