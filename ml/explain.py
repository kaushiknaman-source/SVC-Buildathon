"""Explanations for uplift predictions.

- Segment rules: a shallow decision tree fitted to the model's predicted uplift (per arm). Each leaf is
  a readable rule; we also report the OBSERVED uplift in that segment on held-out data, so a rule is
  never shown without its real-data check.
- Per-customer drivers: SHAP values of a LightGBM surrogate fitted to the champion's uplift. The
  surrogate's fidelity (R^2 vs the champion on held-out rows) is reported alongside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from .config import SEED, DatasetSpec
from .features import build_preprocessor

READABLE = {
    "recency": "months since last purchase", "history": "past spend ($)", "mens": "bought men's items",
    "womens": "bought women's items", "newbie": "new customer (last 12 months)",
    "zip_code_Rural": "rural area", "zip_code_Surburban": "suburban area", "zip_code_Urban": "urban area",
    "channel_Phone": "bought by phone", "channel_Web": "bought on the web", "channel_Multichannel": "multichannel buyer",
}


def readable(feature: str) -> str:
    return READABLE.get(feature, feature)


class UpliftExplainer:
    def __init__(self, spec: DatasetSpec):
        self.spec = spec

    def fit(self, X: pd.DataFrame, uplift: np.ndarray, X_check: pd.DataFrame, uplift_check: np.ndarray):
        self.prep_ = build_preprocessor(self.spec, scale=False).fit(X)
        self.names_ = list(self.prep_.get_feature_names_out())
        Z, Zc = self.prep_.transform(X), self.prep_.transform(X_check)
        self.surrogates_, self.trees_, self.fidelity_, self.shap_ = [], [], [], []
        for k in range(uplift.shape[1]):
            sur = LGBMRegressor(n_estimators=200, num_leaves=15, min_child_samples=50, random_state=SEED, verbose=-1).fit(Z, uplift[:, k])
            self.surrogates_.append(sur)
            self.fidelity_.append(float(r2_score(uplift_check[:, k], sur.predict(Zc))))
            self.shap_.append(shap.TreeExplainer(sur))
            self.trees_.append(DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=SEED).fit(Z, uplift[:, k]))
        return self

    def customer_drivers(self, x_row: pd.DataFrame, arm_k: int, top: int = 5) -> list[dict]:
        z = self.prep_.transform(x_row)
        vals = self.shap_[arm_k - 1].shap_values(z)[0]
        order = np.argsort(-np.abs(vals))[:top]
        return [{"feature": self.names_[j], "label": readable(self.names_[j]), "value": float(np.expm1(z[0, j]) if self.names_[j] == "history" else z[0, j]),
                 "contribution": float(vals[j])} for j in order]

    def segment_rules(self, arm_k: int, X_eval: pd.DataFrame, arm_eval: np.ndarray, y_eval: np.ndarray) -> list[dict]:
        """Leaves of the depth-3 tree for arm k, with predicted and OBSERVED (held-out) uplift."""
        tree = self.trees_[arm_k - 1]
        t = tree.tree_
        rules = {}

        def walk(node, conds):
            if t.children_left[node] == -1:
                rules[node] = conds
                return
            f, thr = self.names_[t.feature[node]], t.threshold[node]
            walk(t.children_left[node], conds + [_cond(f, thr, left=True)])
            walk(t.children_right[node], conds + [_cond(f, thr, left=False)])

        walk(0, [])
        leaf = tree.apply(self.prep_.transform(X_eval))
        out = []
        for node, conds in rules.items():
            m = leaf == node
            a, y = arm_eval[m], y_eval[m]
            obs = float(y[a == arm_k].mean() - y[a == 0].mean()) if (a == arm_k).any() and (a == 0).any() else float("nan")
            out.append({"rule": " AND ".join(conds) or "all customers", "predicted_uplift": float(t.value[node][0][0]),
                        "observed_uplift_holdout": obs, "n_holdout": int(m.sum())})
        return sorted(out, key=lambda r: -r["predicted_uplift"])


def _cond(feature: str, thr: float, left: bool) -> str:
    name = readable(feature)
    if feature in ("mens", "womens", "newbie") or feature.startswith(("zip_code_", "channel_")):
        return f"not {name}" if left else name
    if feature == "history":  # preprocessor works on log1p(history); show dollars
        thr = float(np.expm1(thr))
        return f"{name} <= {thr:.0f}" if left else f"{name} > {thr:.0f}"
    return f"{name} <= {thr:.2f}" if left else f"{name} > {thr:.2f}"
