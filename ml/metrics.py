"""Uplift and policy evaluation metrics (valid because treatment was randomised).

Conventions
- Binary comparison metrics (qini, uplift@k, calibration) use rows of control (t=0) and one treated
  arm (t=1).
- `qini_area` = area between the model's Qini curve and the random-targeting line, divided by the
  number of customers. Unit: incremental responses per customer, averaged over all targeting depths.
  We report it x1000 ("per 1,000 customers"). 0 = no better than random.
- Policy value uses inverse-propensity weighting with the known assignment probabilities:
  V(pi) = mean( y * 1[arm == pi(x)] / P(arm) ). Unbiased in a randomised trial.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- binary (one arm vs control)
def qini_curve(score, y, t):
    """Return (n_targeted, incremental_responses) for targeting customers in descending score order.
    Q(k) = R_t(k) - R_c(k) * N_t(k) / N_c(k)  (Radcliffe, 2007)."""
    score, y, t = np.asarray(score, float), np.asarray(y, float), np.asarray(t, int)
    order = np.argsort(-score, kind="mergesort")
    y, t = y[order], t[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    rt, rc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    q = rt - np.divide(rc * nt, nc, out=np.zeros(len(y)), where=nc > 0)
    k = np.arange(1, len(y) + 1)
    return np.concatenate([[0], k]), np.concatenate([[0.0], q])


def qini_area(score, y, t) -> float:
    k, q = qini_curve(score, y, t)
    n = len(k) - 1
    random_line = q[-1] * k / n
    return float(np.trapezoid(q - random_line, k) / n / n)


def uplift_at_k(score, y, t, frac: float) -> float:
    """Observed treated-minus-control response rate among the top `frac` customers by score."""
    score, y, t = np.asarray(score, float), np.asarray(y, float), np.asarray(t, int)
    top = np.argsort(-score, kind="mergesort")[: max(1, int(round(len(score) * frac)))]
    yt, tt = y[top], t[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yt[tt == 1].mean() - yt[tt == 0].mean())


def uplift_calibration(pred_uplift, y, t, n_bins: int = 10) -> list[dict]:
    """Predicted vs observed uplift per quantile bin of predicted uplift."""
    pred_uplift, y, t = np.asarray(pred_uplift, float), np.asarray(y, float), np.asarray(t, int)
    order = np.argsort(pred_uplift, kind="mergesort")
    out = []
    for i, idx in enumerate(np.array_split(order, n_bins)):
        yy, tt = y[idx], t[idx]
        obs = yy[tt == 1].mean() - yy[tt == 0].mean() if tt.any() and (1 - tt).any() else float("nan")
        out.append({"bin": i, "n": int(len(idx)), "predicted": float(pred_uplift[idx].mean()), "observed": float(obs)})
    return out


# ---------------------------------------------------------------- multi-arm policies
def arm_probabilities(arm, n_arms: int) -> np.ndarray:
    arm = np.asarray(arm)
    return np.array([(arm == k).mean() for k in range(n_arms)])


def policy_value(actions, arm, y, probs) -> float:
    """IPW estimate of the mean outcome per customer if every customer received `actions`."""
    actions, arm, y = np.asarray(actions), np.asarray(arm), np.asarray(y, float)
    return float(np.mean(y * (arm == actions) / probs[arm]))


def budget_policy(scores, budget_frac: float, rank_by=None, rng_seed: int = 0) -> np.ndarray:
    """Turn per-arm scores (n, K-1) into actions under a contact budget.
    Each customer's candidate arm = argmax score; the top `budget_frac` customers (ranked by
    `rank_by`, default the max score) get it, everyone else gets 0 (no contact)."""
    scores = np.asarray(scores, float)
    best_arm = scores.argmax(axis=1) + 1
    rank = scores.max(axis=1) if rank_by is None else np.asarray(rank_by, float)
    n_contact = int(round(len(scores) * budget_frac))
    actions = np.zeros(len(scores), dtype=int)
    if n_contact > 0:
        top = np.argsort(-rank, kind="mergesort")[:n_contact]
        actions[top] = best_arm[top]
    return actions


def incremental_responses(actions, arm, y, probs) -> float:
    """IPW estimate of extra responses (vs contacting nobody), as a total over these customers."""
    control_value = float(np.asarray(y, float)[np.asarray(arm) == 0].mean())
    return (policy_value(actions, arm, y, probs) - control_value) * len(actions)


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(stat_fn, n: int, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    """stat_fn(idx) -> float. Returns (point_estimate, low, high) with percentile CI."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n))
    boots = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(n_boot)])
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if len(boots) else (np.nan, np.nan)
    return float(point), float(lo), float(hi)
