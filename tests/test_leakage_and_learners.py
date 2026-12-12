"""Leakage guards and learner sanity checks.

The learner tests use a SMALL SYNTHETIC dataset with a known, planted effect. It is test-only data
used to check that the code recovers a known answer - it is never used as evidence of real-world
performance.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml import metrics as M
from ml.config import CRITEO, HILLSTROM, DatasetSpec
from ml.features import assert_no_leakage, build_preprocessor
from ml.learners import LEARNERS, UPLIFT_LEARNERS, build


def test_specs_have_no_leaky_features():
    for spec in (HILLSTROM, CRITEO):
        assert_no_leakage(spec.features, spec)
        assert not set(spec.features) & set(spec.outcomes)
    assert "exposure" not in CRITEO.features
    assert "history_segment" not in HILLSTROM.features


@pytest.mark.parametrize("bad", ["visit", "conversion", "spend", "segment", "arm"])
def test_leakage_guard_rejects_outcome_columns(bad):
    with pytest.raises(ValueError, match="Leakage guard"):
        assert_no_leakage(list(HILLSTROM.features) + [bad], HILLSTROM)


def test_preprocessor_rejects_leaky_spec():
    leaky = replace(HILLSTROM, numeric=HILLSTROM.numeric + ("spend",))
    with pytest.raises(ValueError, match="Leakage guard"):
        build_preprocessor(leaky, scale=True)


SYN = DatasetSpec(
    name="synthetic_test", url="", raw_file="", licence="test", citation="test",
    numeric=("a", "b"), categorical=(), binary=("g",), treatment_col="arm",
    arm_map={0: 0, 1: 1, 2: 2}, arm_names=("none", "one", "two"),
    outcomes=("y",), primary_outcome="y", excluded=("y",),
)


def _synthetic(n=12000, seed=0):
    """Arm 1 helps only when g=1; arm 2 helps only when g=0; baseline depends on a (not on effect)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "g": rng.integers(0, 2, n)})
    arm = rng.integers(0, 3, n)
    base = 0.10 + 0.05 * (X.a > 0)
    eff = np.where(arm == 1, 0.15 * X.g, 0) + np.where(arm == 2, 0.15 * (1 - X.g), 0)
    y = (rng.random(n) < base + eff).astype(int)
    return X, arm, y


# The S-learner with a linear base cannot represent arm x feature interactions (it only adds a
# constant per arm), so it is expected to miss heterogeneity - a known limitation we report.
CASES = [(n, b) for n in UPLIFT_LEARNERS for b in ("lgbm", "logit") if not (n == "s_learner" and b == "logit")]


@pytest.mark.parametrize("name,base", CASES)
def test_uplift_learners_recover_planted_effect(name, base):
    X, arm, y = _synthetic()
    Xte, arm_te, y_te = _synthetic(seed=1)
    params = {"n_estimators": 100, "num_leaves": 7, "min_child_samples": 100, "learning_rate": 0.05} if base == "lgbm" else {"alpha": 1.0}
    cfg = {"learner": name, "base": base, "params": params}
    if name in ("transformed_outcome",) and base == "logit":
        cfg["base"], cfg["params"] = "ridge", {"alpha": 1.0}
    if name in ("x_learner", "dr_learner") and base == "logit":
        cfg["reg_base"], cfg["reg_params"] = "ridge", {"alpha": 1.0}
    pred = build(SYN, cfg).fit(X, arm, y).predict(Xte)
    assert pred.shape == (len(Xte), 2)
    g = Xte.g.values
    # arm 1 should look better where g=1, arm 2 where g=0
    assert pred[g == 1, 0].mean() > pred[g == 0, 0].mean()
    assert pred[g == 0, 1].mean() > pred[g == 1, 1].mean()
    # the learned policy should beat sending nobody and sending everyone a random arm
    probs = M.arm_probabilities(arm_te, 3)
    actions = pred.argmax(1) + 1
    assert M.policy_value(actions, arm_te, y_te, probs) > M.policy_value(np.ones(len(y_te), int), arm_te, y_te, probs)


def test_placebo_shuffled_treatment_gives_no_signal():
    """Train on real labels vs on shuffled treatment labels; only the real model should find the
    planted heterogeneity on fresh data."""
    X, arm, y = _synthetic(n=30000, seed=3)
    Xte, arm_te, y_te = _synthetic(n=30000, seed=4)
    m = (arm_te == 0) | (arm_te == 1)

    def qini(train_arm):
        model = build(SYN, {"learner": "transformed_outcome", "base": "ridge", "params": {"alpha": 1.0}})
        pred = model.fit(X, train_arm, y).predict(Xte)
        return M.qini_area(pred[m, 0], y_te[m], (arm_te[m] == 1).astype(int))

    real = qini(arm)
    placebo = [qini(np.random.default_rng(s).permutation(arm)) for s in range(5)]
    assert real > 0
    assert np.mean(placebo) < real / 2


def test_all_learners_registered():
    assert set(LEARNERS) == {"random", "blanket", "propensity", *UPLIFT_LEARNERS}
