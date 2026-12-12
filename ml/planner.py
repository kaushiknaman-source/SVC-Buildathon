"""Campaign planning: turn uplift estimates into a budget-constrained, value-aware contact plan.

Decision rule per customer i and treated arm k:
    expected_profit_ik = tau_ik * value_per_response - cost_per_contact
Each customer's candidate action is the arm with the highest expected profit. Customers are ranked by
that profit; the top ones (up to the contact budget) with positive expected profit are contacted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import metrics as M

GROUP_PERSUADABLE = "persuadable"
GROUP_SURE_THING = "sure_thing"
GROUP_LOST_CAUSE = "lost_cause"
GROUP_SLEEPING_DOG = "sleeping_dog"


@dataclass
class PlanInputs:
    budget_contacts: int
    cost_per_contact: float = 0.0
    value_per_response: float = 1.0


def plan_actions(uplift: np.ndarray, inp: PlanInputs) -> tuple[np.ndarray, np.ndarray]:
    """Return (actions, expected_profit_of_chosen_arm). actions: 0 = no contact, k = arm k."""
    profit = uplift * inp.value_per_response - inp.cost_per_contact
    best = profit.argmax(axis=1)
    best_profit = profit[np.arange(len(profit)), best]
    order = np.argsort(-best_profit, kind="mergesort")
    actions = np.zeros(len(uplift), dtype=int)
    chosen = [i for i in order[: max(0, inp.budget_contacts)] if best_profit[i] > 0]
    actions[chosen] = best[chosen] + 1
    return actions, best_profit


def customer_groups(uplift: np.ndarray, uplift_lo: np.ndarray | None, uplift_hi: np.ndarray | None,
                    p_control: np.ndarray, breakeven: float = 0.0, sure_quantile: float = 0.7) -> np.ndarray:
    """Four classic uplift groups, using the best arm's uplift and its uncertainty interval.
    `breakeven` = the smallest effect worth paying for (cost per contact / value per response).
    - sleeping dog: the interval is entirely below 0 (contact is estimated to hurt)
    - persuadable: the interval is entirely above the break-even effect (worth contacting)
    - otherwise not worth it: sure thing if the no-contact response probability is high, else lost cause
    Without intervals (no ensemble), the point estimate and a small tolerance are used."""
    best = uplift.max(axis=1)
    k = uplift.argmax(axis=1)
    if uplift_lo is None:
        tol = 0.25 * np.std(best)
        lo, hi = best - tol, best + tol
    else:
        idx = np.arange(len(best))
        lo, hi = uplift_lo[idx, k], uplift_hi[idx, k]
    sure_cut = np.quantile(p_control, sure_quantile)
    groups = np.where(p_control >= sure_cut, GROUP_SURE_THING, GROUP_LOST_CAUSE).astype(object)
    groups[lo > breakeven] = GROUP_PERSUADABLE
    groups[hi < 0] = GROUP_SLEEPING_DOG
    return groups


def ensemble_intervals(members, X, alpha: float = 0.1):
    """Percentile interval of uplift across bootstrap refits -> (mean, lo, hi), each (n, K-1)."""
    stack = np.stack([m.predict(X) for m in members])
    return stack.mean(0), np.quantile(stack, alpha / 2, axis=0), np.quantile(stack, 1 - alpha / 2, axis=0)


def compare_strategies_on_holdout(pred_df, arm_probs, n_arms: int, budget_frac: float, outcome: str,
                                  learners: list[str], n_boot: int = 300, seed: int = 0) -> list[dict]:
    """Measured (IPW) extra responses on the held-out randomised data for each strategy at a budget.
    `pred_df` holds held-out customers with their real arm and outcome plus each learner's scores."""
    arm = pred_df["arm"].to_numpy()
    y = pred_df[outcome].to_numpy()
    out = []
    for lrn in learners:
        scores = pred_df[[f"{lrn}__a{k}" for k in range(1, n_arms)]].to_numpy()
        actions = M.budget_policy(scores, budget_frac)
        p, lo, hi = M.bootstrap_ci(
            lambda i: M.incremental_responses(actions[i], arm[i], y[i], arm_probs), len(y), n_boot, seed=seed)
        out.append({"strategy": lrn, "incremental_responses": p, "ci": [lo, hi],
                    "contacts": int((actions > 0).sum()), "n_customers": int(len(y))})
    return out
