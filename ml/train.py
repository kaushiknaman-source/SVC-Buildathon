"""Training, model selection and the one-time locked test evaluation.

Protocol (see design/DESIGN.md section 2.5):
1. Locked split: 80 % dev / 20 % test (ml.split).
2. On dev: K-fold CV, out-of-fold predictions for every candidate config of every learner.
   Selection objective = mean Qini area over treated arms (out-of-fold). The test set is not touched.
3. Best config per learner is refit on the whole dev set.
4. Test set evaluated ONCE: metrics + bootstrap CIs; paired bootstrap vs baselines.
5. Artefacts: models/<dataset>/..., reports/<dataset>_cv.json, reports/<dataset>_test.json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, ParameterGrid

from . import metrics as M
from .config import MODELS_DIR, REPORTS_DIR, SEED, SPECS
from .data import load_processed
from .learners import BASELINES, UPLIFT_LEARNERS, build
from .split import make_split

BUDGETS = (0.1, 0.2, 0.3, 0.5, 1.0)

TRAIN_SETTINGS = {
    "hillstrom": {"cv_folds": 5, "n_boot": 500, "max_lgbm_configs": 4, "ensemble": 20,
                  "lgbm_grid": {"num_leaves": [7, 15, 31], "min_child_samples": [100, 400],
                                "n_estimators": [100, 300], "learning_rate": [0.05]},
                  "linear_alphas": [0.1, 1.0, 10.0]},
    "criteo": {"cv_folds": 3, "n_boot": 100, "max_lgbm_configs": 2, "ensemble": 0,
               "lgbm_grid": {"num_leaves": [15, 31], "min_child_samples": [1000, 5000],
                             "n_estimators": [200], "learning_rate": [0.1]},
               "linear_alphas": [1.0]},
}


def candidate_configs(name: str) -> list[dict]:
    s = TRAIN_SETTINGS[name]
    rng = np.random.default_rng(SEED)
    grid = list(ParameterGrid(s["lgbm_grid"]))
    lgbm = [grid[i] for i in rng.choice(len(grid), min(s["max_lgbm_configs"], len(grid)), replace=False)]
    alphas = s["linear_alphas"]
    cands = [{"learner": "random", "base": "none", "params": {}},
             {"learner": "blanket", "base": "none", "params": {}}]
    cands += [{"learner": "propensity", "base": "lgbm", "params": p} for p in lgbm]
    cands += [{"learner": "s_learner", "base": "lgbm", "params": p} for p in lgbm]
    for lrn in ("t_learner",):
        cands += [{"learner": lrn, "base": "lgbm", "params": p} for p in lgbm]
        cands += [{"learner": lrn, "base": "logit", "params": {"alpha": a}} for a in alphas]
    cands += [{"learner": "transformed_outcome", "base": "lgbm", "params": p} for p in lgbm]
    cands += [{"learner": "transformed_outcome", "base": "ridge", "params": {"alpha": a}} for a in alphas]
    for lrn in ("x_learner", "dr_learner"):
        cands += [{"learner": lrn, "base": "lgbm", "params": p} for p in lgbm]
        cands += [{"learner": lrn, "base": "logit", "params": {"alpha": a},
                   "reg_base": "ridge", "reg_params": {"alpha": a}} for a in alphas]
    return cands


def mean_qini(scores: np.ndarray, arm: np.ndarray, y: np.ndarray) -> float:
    vals = []
    for k in range(1, scores.shape[1] + 1):
        m = (arm == 0) | (arm == k)
        vals.append(M.qini_area(scores[m, k - 1], y[m], (arm[m] == k).astype(int)))
    return float(np.mean(vals))


def oof_predictions(spec, cfg, X, arm, y, folds) -> np.ndarray:
    oof = np.zeros((len(X), spec.n_arms - 1))
    for tr, va in folds:
        model = build(spec, cfg).fit(X.iloc[tr], arm[tr], y[tr])
        oof[va] = model.predict(X.iloc[va])
    return oof


def cfg_key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


def run_cv(name: str, outcome: str | None = None, log=print) -> dict:
    spec = SPECS[name]
    outcome = outcome or spec.primary_outcome
    df = load_processed(name)
    split = make_split(df, name)
    dev = df.iloc[split["dev_idx"]].reset_index(drop=True)
    X, arm, y = dev[list(spec.features)], dev["arm"].to_numpy(), dev[outcome].to_numpy()
    s = TRAIN_SETTINGS[name]
    strat = arm * 2 + y
    folds = list(StratifiedKFold(s["cv_folds"], shuffle=True, random_state=SEED).split(X, strat))
    results = []
    for cfg in candidate_configs(name):
        t0 = time.time()
        oof = oof_predictions(spec, cfg, X, arm, y, folds)
        score = mean_qini(oof, arm, y)
        results.append({"config": cfg, "cv_qini_x1000": score * 1000, "seconds": round(time.time() - t0, 1)})
        log(f"  {cfg['learner']:20s} {cfg['base']:6s} {json.dumps(cfg['params']):80s} qini x1000 = {score*1000:8.3f} ({results[-1]['seconds']}s)")
    best = {}
    for r in results:
        lrn = r["config"]["learner"]
        if lrn not in best or r["cv_qini_x1000"] > best[lrn]["cv_qini_x1000"]:
            best[lrn] = r
    eligible = {k: v for k, v in best.items() if k != "random"}
    selected = max(eligible.values(), key=lambda r: r["cv_qini_x1000"])
    champion_uplift = max((best[k] for k in UPLIFT_LEARNERS), key=lambda r: r["cv_qini_x1000"])
    report = {
        "dataset": name, "outcome": outcome, "created_at": datetime.now(timezone.utc).isoformat(),
        "n_dev": int(len(dev)), "cv_folds": s["cv_folds"], "objective": "mean Qini area over treated arms (x1000), out-of-fold",
        "all_configs": results, "best_per_learner": best,
        "selected_strategy": selected["config"]["learner"], "champion_uplift_learner": champion_uplift["config"]["learner"],
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{name}_{outcome}_cv.json").write_text(json.dumps(report, indent=2))
    return report


def evaluate_on_test(name: str, outcome: str | None = None, allow_reeval: bool = False, log=print) -> dict:
    spec = SPECS[name]
    outcome = outcome or spec.primary_outcome
    cv = json.loads((REPORTS_DIR / f"{name}_{outcome}_cv.json").read_text())
    test_report_path = REPORTS_DIR / f"{name}_{outcome}_test.json"
    n_prior = 0
    if test_report_path.exists():
        n_prior = json.loads(test_report_path.read_text()).get("n_test_evaluations", 1)
        if not allow_reeval:
            raise RuntimeError("Test set already evaluated. Re-evaluating needs --allow-reeval and is recorded in the report.")
    df = load_processed(name)
    split = make_split(df, name)
    dev = df.iloc[split["dev_idx"]].reset_index(drop=True)
    test = df.iloc[split["test_idx"]].reset_index(drop=True)
    Xd, ad, yd = dev[list(spec.features)], dev["arm"].to_numpy(), dev[outcome].to_numpy()
    Xt, at, yt = test[list(spec.features)], test["arm"].to_numpy(), test[outcome].to_numpy()
    probs = M.arm_probabilities(at, spec.n_arms)
    s = TRAIN_SETTINGS[name]
    out_dir = MODELS_DIR / name / outcome
    out_dir.mkdir(parents=True, exist_ok=True)

    preds, learners_out = {}, {}
    for lrn, r in cv["best_per_learner"].items():
        model = build(spec, r["config"]).fit(Xd, ad, yd)
        joblib.dump(model, out_dir / f"{lrn}.joblib")
        preds[lrn] = model.predict(Xt)
        log(f"  refit + predict: {lrn}")

    # control-response model (baseline probability of responding without contact), used for customer groups
    from .learners import make_classifier
    ctrl_cfg = cv["best_per_learner"]["propensity"]["config"]["params"]
    ctrl = make_classifier(spec, "lgbm", ctrl_cfg).fit(Xd[ad == 0], yd[ad == 0])
    joblib.dump(ctrl, out_dir / "control_response.joblib")

    n = len(test)
    nb = s["n_boot"]
    for lrn, sc in preds.items():
        res = {"config": cv["best_per_learner"][lrn]["config"], "cv_qini_x1000": cv["best_per_learner"][lrn]["cv_qini_x1000"], "arms": {}, "policy": {}}
        for k in range(1, spec.n_arms):
            m = np.flatnonzero((at == 0) | (at == k))
            sk, yk, tk = sc[m, k - 1], yt[m], (at[m] == k).astype(int)
            arm_res = {}
            p, lo, hi = M.bootstrap_ci(lambda i: M.qini_area(sk[i], yk[i], tk[i]) * 1000, len(m), nb, seed=k)
            arm_res["qini_x1000"] = {"value": p, "ci": [lo, hi]}
            for f in (0.1, 0.2, 0.3):
                p, lo, hi = M.bootstrap_ci(lambda i, f=f: M.uplift_at_k(sk[i], yk[i], tk[i], f), len(m), nb, seed=k)
                arm_res[f"uplift_at_{int(f*100)}"] = {"value": p, "ci": [lo, hi]}
            if res["config"].get("learner") in UPLIFT_LEARNERS or lrn == "blanket":
                arm_res["calibration"] = M.uplift_calibration(sk, yk, tk)
            k_curve, q_curve = M.qini_curve(sk, yk, tk)
            step = max(1, len(k_curve) // 100)
            arm_res["qini_curve"] = {"frac": (k_curve[::step] / len(m)).tolist(), "incremental": q_curve[::step].tolist()}
            res["arms"][spec.arm_names[k]] = arm_res
        for b in BUDGETS:
            actions = M.budget_policy(sc, b)
            p, lo, hi = M.bootstrap_ci(lambda i, a=actions: M.incremental_responses(a[i], at[i], yt[i], probs) / len(i) * 1000, n, nb, seed=7)
            res["policy"][str(b)] = {"incremental_per_1000": {"value": p, "ci": [lo, hi]},
                                     "share_by_arm": [float((actions == k).mean()) for k in range(spec.n_arms)]}
        learners_out[lrn] = res
        log(f"  evaluated: {lrn}")

    # paired comparisons: selected uplift champion vs each baseline
    champ = cv["champion_uplift_learner"]
    paired = {}
    for base in ("propensity", "blanket", "random"):
        for b in (0.2, 0.3):
            a1, a2 = M.budget_policy(preds[champ], b), M.budget_policy(preds[base], b)
            p, lo, hi = M.bootstrap_ci(
                lambda i: (M.incremental_responses(a1[i], at[i], yt[i], probs) - M.incremental_responses(a2[i], at[i], yt[i], probs)) / len(i) * 1000,
                n, nb, seed=11)
            paired[f"{champ}_minus_{base}@{b}"] = {"value": p, "ci": [lo, hi]}

    # save held-out predictions so the app can compare strategies at any budget without refitting
    pred_df = test[["customer_ref", "arm"] + list(spec.outcomes)].copy()
    for lrn, sc in preds.items():
        for k in range(1, spec.n_arms):
            pred_df[f"{lrn}__a{k}"] = sc[:, k - 1]
    pred_df["p_control"] = ctrl.predict_proba(Xt)[:, 1]
    pred_df.to_parquet(out_dir / "test_predictions.parquet", index=False)

    report = {
        "dataset": name, "outcome": outcome, "created_at": datetime.now(timezone.utc).isoformat(),
        "n_test": int(n), "n_test_evaluations": n_prior + 1, "test_hash": split["test_hash"],
        "arm_probabilities": probs.tolist(), "arm_names": list(spec.arm_names),
        "observed_ate": {spec.arm_names[k]: float(yt[at == k].mean() - yt[at == 0].mean()) for k in range(1, spec.n_arms)},
        "selected_strategy_by_cv": cv["selected_strategy"], "champion_uplift_learner": champ,
        "learners": learners_out, "paired_differences_per_1000": paired, "bootstrap_samples": nb,
    }
    test_report_path.write_text(json.dumps(report, indent=2))
    (out_dir / "champion.json").write_text(json.dumps({"champion": champ, "selected_strategy": cv["selected_strategy"],
                                                       "config": cv["best_per_learner"][champ]["config"]}, indent=2))
    return report


def fit_ensemble(name: str, outcome: str | None = None, log=print) -> None:
    """Bootstrap refits of the champion on dev -> per-customer uncertainty intervals."""
    spec = SPECS[name]
    outcome = outcome or spec.primary_outcome
    s = TRAIN_SETTINGS[name]
    if not s["ensemble"]:
        return
    out_dir = MODELS_DIR / name / outcome
    champ = json.loads((out_dir / "champion.json").read_text())
    df = load_processed(name)
    dev = df.iloc[make_split(df, name)["dev_idx"]].reset_index(drop=True)
    X, arm, y = dev[list(spec.features)], dev["arm"].to_numpy(), dev[outcome].to_numpy()
    rng = np.random.default_rng(SEED)
    members = []
    for b in range(s["ensemble"]):
        idx = rng.integers(0, len(dev), len(dev))
        members.append(build(spec, champ["config"]).fit(X.iloc[idx].reset_index(drop=True), arm[idx], y[idx]))
    joblib.dump(members, out_dir / "champion_ensemble.joblib")
    log(f"  ensemble of {len(members)} bootstrap refits saved")


def cv_policy_report(name: str, outcome: str | None = None, n_boot: int = 300, log=print) -> dict:
    """Out-of-fold (dev only) policy evaluation for each learner's selected config.
    More statistical power than the 20 % test set; slightly optimistic for tuned learners because
    configs were selected on the same folds. Reported as secondary evidence, clearly labelled."""
    spec = SPECS[name]
    outcome = outcome or spec.primary_outcome
    cv = json.loads((REPORTS_DIR / f"{name}_{outcome}_cv.json").read_text())
    df = load_processed(name)
    dev = df.iloc[make_split(df, name)["dev_idx"]].reset_index(drop=True)
    X, arm, y = dev[list(spec.features)], dev["arm"].to_numpy(), dev[outcome].to_numpy()
    folds = list(StratifiedKFold(TRAIN_SETTINGS[name]["cv_folds"], shuffle=True, random_state=SEED).split(X, arm * 2 + y))
    probs = M.arm_probabilities(arm, spec.n_arms)
    out = {}
    for lrn, r in cv["best_per_learner"].items():
        oof = oof_predictions(spec, r["config"], X, arm, y, folds)
        res = {}
        for b in BUDGETS:
            a = M.budget_policy(oof, b)
            p, lo, hi = M.bootstrap_ci(lambda i, a=a: M.incremental_responses(a[i], arm[i], y[i], probs) / len(i) * 1000,
                                       len(y), n_boot, seed=5)
            res[str(b)] = {"value": p, "ci": [lo, hi]}
        out[lrn] = res
        log(f"  {lrn:20s} " + " ".join(f"{b}:{v['value']:.1f}" for b, v in res.items()))
    report = {"dataset": name, "outcome": outcome, "n_dev": int(len(dev)), "metric": "incremental responses per 1,000 customers (IPW, out-of-fold)",
              "caveat": "Secondary evidence: out-of-fold on the dev set; configs were selected on these folds.", "policy": out}
    (REPORTS_DIR / f"{name}_{outcome}_cv_policy.json").write_text(json.dumps(report, indent=2))
    return report
