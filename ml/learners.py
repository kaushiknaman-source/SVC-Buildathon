"""Baselines and uplift learners.

Every model exposes:
    fit(X: DataFrame, arm: int array, y: array) -> self
    predict(X) -> ndarray of shape (n, K-1): one score per treated arm (arms 1..K-1 vs control 0)

For uplift learners the score is the estimated effect tau_k(x) = E[Y|arm=k,x] - E[Y|arm=0,x].
For the propensity baseline it is the response probability P(Y=1|arm=k,x) (what CRMs rank by),
flagged with is_uplift = False.

All learners are written here on top of scikit-learn / LightGBM so each one is short, inspectable
and explainable. Treatment propensities are known exactly (randomised trial): we use the empirical
arm shares of the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import SEED, DatasetSpec
from .features import build_preprocessor


# ---------------------------------------------------------------- base estimators
def make_classifier(spec: DatasetSpec, base: str, params: dict) -> Pipeline:
    if base == "lgbm":
        est = LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1, **params)
        return Pipeline([("prep", build_preprocessor(spec, scale=False)), ("est", est)])
    if base == "logit":
        est = LogisticRegression(max_iter=2000, **params)
        return Pipeline([("prep", build_preprocessor(spec, scale=True)), ("est", est)])
    if base == "logit2":  # logistic regression with all pairwise feature interactions
        est = LogisticRegression(max_iter=3000, **params)
        return Pipeline([("prep", build_preprocessor(spec, scale=True)), ("poly", _interactions()), ("scale", StandardScaler()), ("est", est)])
    raise ValueError(base)


def make_regressor(spec: DatasetSpec, base: str, params: dict) -> Pipeline:
    if base == "lgbm":
        est = LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1, **params)
        return Pipeline([("prep", build_preprocessor(spec, scale=False)), ("est", est)])
    if base == "ridge":
        return Pipeline([("prep", build_preprocessor(spec, scale=True)), ("est", Ridge(**params))])
    if base == "ridge2":  # ridge with all pairwise feature interactions
        return Pipeline([("prep", build_preprocessor(spec, scale=True)), ("poly", _interactions()), ("scale", StandardScaler()), ("est", Ridge(**params))])
    raise ValueError(base)


def _interactions():
    return PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)


def _proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _check_binary(y) -> None:
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("Classifier-based learners need a binary outcome")


# ---------------------------------------------------------------- learner base class
class Learner:
    name = "base"
    is_uplift = True

    def __init__(self, spec: DatasetSpec, base: str = "lgbm", params: dict | None = None):
        self.spec, self.base, self.params = spec, base, dict(params or {})
        self.n_arms = spec.n_arms

    def describe(self) -> dict:
        return {"learner": self.name, "base": self.base, "params": self.params, "is_uplift": self.is_uplift}

    def fit(self, X, arm, y):
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError


class RandomBaseline(Learner):
    """B0: random ranking (floor)."""
    name, is_uplift = "random", False

    def fit(self, X, arm, y):
        return self

    def predict(self, X):
        rng = np.random.default_rng(SEED + len(X))
        return rng.random((len(X), self.n_arms - 1))


class BlanketBaseline(Learner):
    """B1: what an owner does without a model - send everyone the arm with the best average effect.
    Scores are the (constant) average effects; ties are broken randomly."""
    name = "blanket"

    def fit(self, X, arm, y):
        arm, y = np.asarray(arm), np.asarray(y, dtype=float)
        base = y[arm == 0].mean()
        self.ate_ = np.array([y[arm == k].mean() - base for k in range(1, self.n_arms)])
        return self

    def predict(self, X):
        rng = np.random.default_rng(SEED + len(X))
        return self.ate_[None, :] + rng.random((len(X), 1)) * 1e-9


class PropensityBaseline(Learner):
    """B2: CRM-style response model, one per treated arm: P(Y=1 | arm=k, x)."""
    name, is_uplift = "propensity", False

    def fit(self, X, arm, y):
        _check_binary(y)
        arm, y = np.asarray(arm), np.asarray(y)
        self.models_ = [make_classifier(self.spec, self.base, self.params).fit(X[arm == k], y[arm == k])
                        for k in range(1, self.n_arms)]
        return self

    def predict(self, X):
        return np.column_stack([_proba(m, X) for m in self.models_])


class SLearner(Learner):
    """U1: one model with the arm as an input feature; effect = p(x, arm=k) - p(x, arm=0)."""
    name = "s_learner"

    def _with_arm(self, X, k):
        Xa = X.copy()
        for j in range(1, self.n_arms):
            Xa[f"__arm_{j}"] = int(k == j)
        return Xa

    def fit(self, X, arm, y):
        _check_binary(y)
        arm = np.asarray(arm)
        Xa = X.copy()
        for j in range(1, self.n_arms):
            Xa[f"__arm_{j}"] = (arm == j).astype(int)
        # extend the preprocessor's binary passthrough with the arm indicators
        arm_cols = tuple(f"__arm_{j}" for j in range(1, self.n_arms))
        from dataclasses import replace
        spec_a = replace(self.spec, binary=self.spec.binary + arm_cols)
        self.model_ = make_classifier(spec_a, self.base, self.params).fit(Xa, np.asarray(y))
        return self

    def predict(self, X):
        p0 = _proba(self.model_, self._with_arm(X, 0))
        return np.column_stack([_proba(self.model_, self._with_arm(X, k)) - p0 for k in range(1, self.n_arms)])


class TLearner(Learner):
    """U2: separate response model per arm; effect = p_k(x) - p_0(x)."""
    name = "t_learner"

    def fit(self, X, arm, y):
        _check_binary(y)
        arm, y = np.asarray(arm), np.asarray(y)
        self.models_ = [make_classifier(self.spec, self.base, self.params).fit(X[arm == k], y[arm == k])
                        for k in range(self.n_arms)]
        return self

    def predict(self, X):
        p0 = _proba(self.models_[0], X)
        return np.column_stack([_proba(self.models_[k], X) - p0 for k in range(1, self.n_arms)])


class TransformedOutcome(Learner):
    """U3: regress the IPW-transformed outcome z = y * (t/p - (1-t)/(1-p)); E[z | x] = tau(x)
    when p (the treatment probability) is known, which it is in a randomised trial."""
    name = "transformed_outcome"

    def fit(self, X, arm, y):
        arm, y = np.asarray(arm), np.asarray(y, dtype=float)
        self.models_ = []
        for k in range(1, self.n_arms):
            m = (arm == 0) | (arm == k)
            t = (arm[m] == k).astype(float)
            p = t.mean()
            z = y[m] * (t / p - (1 - t) / (1 - p))
            self.models_.append(make_regressor(self.spec, self.base, self.params).fit(X[m], z))
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models_])


class XLearner(Learner):
    """U4: Kuenzel et al. (2019). Impute individual effects with the other group's response model,
    regress them, and combine the two estimates weighted by the known propensity."""
    name = "x_learner"

    def __init__(self, spec, base="lgbm", params=None, reg_base=None, reg_params=None):
        super().__init__(spec, base, params)
        self.reg_base = reg_base or {"lgbm": "lgbm", "logit2": "ridge2"}.get(base, "ridge")
        self.reg_params = dict(reg_params if reg_params is not None else (self.params if self.reg_base == "lgbm" else {"alpha": 1.0}))

    def describe(self):
        d = super().describe()
        d.update(reg_base=self.reg_base, reg_params=self.reg_params)
        return d

    def fit(self, X, arm, y):
        _check_binary(y)
        arm, y = np.asarray(arm), np.asarray(y, dtype=float)
        self.parts_ = []
        c = arm == 0
        m0 = make_classifier(self.spec, self.base, self.params).fit(X[c], y[c])
        for k in range(1, self.n_arms):
            tr = arm == k
            mk = make_classifier(self.spec, self.base, self.params).fit(X[tr], y[tr])
            d1 = y[tr] - _proba(m0, X[tr])          # treated: observed - predicted control
            d0 = _proba(mk, X[c]) - y[c]            # control: predicted treated - observed
            tau1 = make_regressor(self.spec, self.reg_base, self.reg_params).fit(X[tr], d1)
            tau0 = make_regressor(self.spec, self.reg_base, self.reg_params).fit(X[c], d0)
            g = tr.sum() / (tr.sum() + c.sum())     # known propensity within {0, k}
            self.parts_.append((tau0, tau1, g))
        return self

    def predict(self, X):
        return np.column_stack([g * t0.predict(X) + (1 - g) * t1.predict(X) for t0, t1, g in self.parts_])


class DRLearner(Learner):
    """U5: doubly-robust learner (Kennedy, 2023). Cross-fitted outcome models give the pseudo-outcome
    mu_k - mu_0 + t(y - mu_k)/p - (1-t)(y - mu_0)/(1-p), which is regressed on x. Lower variance
    than U3 and still unbiased with the known propensity p."""
    name = "dr_learner"

    def __init__(self, spec, base="lgbm", params=None, reg_base=None, reg_params=None, n_folds=2):
        super().__init__(spec, base, params)
        self.reg_base = reg_base or {"lgbm": "lgbm", "logit2": "ridge2"}.get(base, "ridge")
        self.reg_params = dict(reg_params if reg_params is not None else (self.params if self.reg_base == "lgbm" else {"alpha": 1.0}))
        self.n_folds = n_folds

    def describe(self):
        d = super().describe()
        d.update(reg_base=self.reg_base, reg_params=self.reg_params)
        return d

    def fit(self, X, arm, y):
        _check_binary(y)
        arm, y = np.asarray(arm), np.asarray(y, dtype=float)
        rng = np.random.default_rng(SEED)
        self.models_ = []
        for k in range(1, self.n_arms):
            m = np.flatnonzero((arm == 0) | (arm == k))
            Xm, ym, t = X.iloc[m], y[m], (arm[m] == k).astype(float)
            p = t.mean()
            folds = rng.integers(0, self.n_folds, len(m))
            mu0, mu1 = np.zeros(len(m)), np.zeros(len(m))
            for f in range(self.n_folds):
                tr, te = folds != f, folds == f
                c0 = make_classifier(self.spec, self.base, self.params).fit(Xm[tr & (t == 0)], ym[tr & (t == 0)])
                c1 = make_classifier(self.spec, self.base, self.params).fit(Xm[tr & (t == 1)], ym[tr & (t == 1)])
                mu0[te], mu1[te] = _proba(c0, Xm[te]), _proba(c1, Xm[te])
            pseudo = mu1 - mu0 + t * (ym - mu1) / p - (1 - t) * (ym - mu0) / (1 - p)
            self.models_.append(make_regressor(self.spec, self.reg_base, self.reg_params).fit(Xm, pseudo))
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models_])


LEARNERS = {cls.name: cls for cls in (RandomBaseline, BlanketBaseline, PropensityBaseline,
                                       SLearner, TLearner, TransformedOutcome, XLearner, DRLearner)}
BASELINES = ("random", "blanket", "propensity")
UPLIFT_LEARNERS = ("s_learner", "t_learner", "transformed_outcome", "x_learner", "dr_learner")


def build(spec: DatasetSpec, config: dict) -> Learner:
    cfg = dict(config)
    cls = LEARNERS[cfg.pop("learner")]
    cfg.pop("is_uplift", None)
    return cls(spec, **cfg)
