import numpy as np
import pytest

from ml import metrics as M


def test_qini_curve_hand_computed():
    score = [3, 2, 1, 0]
    y = [1, 0, 1, 0]
    t = [1, 1, 0, 0]
    k, q = M.qini_curve(score, y, t)
    assert k.tolist() == [0, 1, 2, 3, 4]
    assert q.tolist() == [0.0, 1.0, 1.0, -1.0, 0.0]
    # random line is 0 (q[-1] = 0); trapezoid area = 1.0; / n^2 = 1/16
    assert M.qini_area(score, y, t) == pytest.approx(1 / 16)


def test_qini_area_zero_for_constant_effect_random_order():
    rng = np.random.default_rng(0)
    n = 20000
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.1 + 0.05 * t).astype(int)  # same effect for everyone
    assert abs(M.qini_area(rng.random(n), y, t)) < 0.003


def test_perfect_ranking_beats_reversed():
    rng = np.random.default_rng(1)
    n = 20000
    x = rng.random(n)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.1 + 0.2 * x * t).astype(int)  # effect grows with x
    assert M.qini_area(x, y, t) > 0 > M.qini_area(-x, y, t)


def test_uplift_at_k():
    score = [4, 3, 2, 1]
    y = [1, 0, 0, 0]
    t = [1, 0, 1, 0]
    assert M.uplift_at_k(score, y, t, 0.5) == pytest.approx(1.0)   # top 2: treated 1, control 0
    assert M.uplift_at_k(score, y, t, 1.0) == pytest.approx(0.5)


def test_policy_value_ipw_hand_computed():
    arm = np.array([0, 1, 0, 1])
    y = np.array([0, 1, 1, 0])
    probs = M.arm_probabilities(arm, 2)
    assert M.policy_value(np.ones(4, int), arm, y, probs) == pytest.approx(0.5)   # treated mean
    assert M.policy_value(np.zeros(4, int), arm, y, probs) == pytest.approx(0.5)  # control mean
    assert M.incremental_responses(np.ones(4, int), arm, y, probs) == pytest.approx(0.0)


def test_budget_policy_respects_budget_and_picks_best_arm():
    scores = np.array([[0.1, 0.3], [0.5, 0.2], [0.0, 0.01], [0.2, 0.25]])
    actions = M.budget_policy(scores, 0.5)
    assert (actions > 0).sum() == 2
    assert actions.tolist() == [2, 1, 0, 0]


def test_bootstrap_ci_contains_point():
    x = np.random.default_rng(2).normal(size=500)
    p, lo, hi = M.bootstrap_ci(lambda i: x[i].mean(), len(x), n_boot=300)
    assert lo < p < hi
