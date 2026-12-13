"""Overnight experiment queue. Every experiment uses the DEVELOPMENT set only (cross-validation),
except E07, which runs the pre-registered, one-time locked-test evaluation for the *conversion* outcome.
The locked test result for the *visit* outcome is never recomputed here.

    python -m ml.experiments            # run the whole queue
    python -m ml.experiments E04 E05    # run selected experiments

Progress and results are appended, with timestamps, to docs/TRAINING_LOG.md.
Raw results: reports/experiments/<id>.json
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime

import numpy as np
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from . import metrics as M
from .config import REPORTS_DIR, ROOT, SEED, SPECS
from .data import load_processed
from .learners import build
from .split import make_split
from .train import cv_policy_report, evaluate_on_test, fit_ensemble, mean_qini, oof_predictions, run_cv

LOG = ROOT / "docs" / "TRAINING_LOG.md"
EXP_DIR = REPORTS_DIR / "experiments"
NAME = "hillstrom"
OUTCOME = "visit"


# ------------------------------------------------------------------ logging
def now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def log(text: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n\n")
    print(text.encode("ascii", "replace").decode(), flush=True)


def save(exp_id: str, payload: dict) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"experiment": exp_id, "finished_at": now(), **payload}
    (EXP_DIR / f"{exp_id}.json").write_text(json.dumps(payload, indent=2, default=float))


# ------------------------------------------------------------------ shared helpers
def dev_data(outcome: str = OUTCOME, name: str = NAME):
    spec = SPECS[name]
    df = load_processed(name)
    dev = df.iloc[make_split(df, name)["dev_idx"]].reset_index(drop=True)
    return spec, dev[list(spec.features)], dev["arm"].to_numpy(), dev[outcome].to_numpy()


def folds_for(arm, y, seed: int, k: int = 5):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), arm * 2 + y))


def policy_per_1000(scores, arm, y, budget):
    probs = M.arm_probabilities(arm, scores.shape[1] + 1)
    a = M.budget_policy(scores, budget)
    return M.incremental_responses(a, arm, y, probs) / len(y) * 1000


def cv_eval(spec, cfg, X, arm, y, seeds=(SEED,), k=5) -> dict:
    """Out-of-fold Qini and policy values, averaged over repeated CV seeds."""
    q, p = [], {b: [] for b in (0.1, 0.2, 0.3)}
    for s in seeds:
        oof = oof_predictions(spec, cfg, X, arm, y, folds_for(arm, y, s, k))
        q.append(mean_qini(oof, arm, y) * 1000)
        for b in p:
            p[b].append(policy_per_1000(oof, arm, y, b))
    return {"qini_x1000_mean": float(np.mean(q)), "qini_x1000_sd": float(np.std(q)),
            **{f"policy@{b}_mean": float(np.mean(v)) for b, v in p.items()},
            **{f"policy@{b}_sd": float(np.std(v)) for b, v in p.items()}}


def cfg_str(cfg: dict) -> str:
    extra = {k: v for k, v in cfg.items() if k not in ("learner", "base", "params")}
    return f"{cfg['base']} {json.dumps(cfg['params'], sort_keys=True)}" + (f" {json.dumps(extra)}" if extra else "")


def best_configs(outcome=OUTCOME) -> dict:
    cv = json.loads((REPORTS_DIR / f"{NAME}_{outcome}_cv.json").read_text())
    return {k: v["config"] for k, v in cv["best_per_learner"].items()}


def table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "---|" * len(cols)
    body = "\n".join("| " + " | ".join(_fmt(r.get(c[0])) for c in cols) + " |" for r in rows)
    return head + "\n" + body


def _fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


# ------------------------------------------------------------------ experiments
def e01_repeated_cv():
    """Stability: the selected config of each learner under 5 different CV shuffles (5x5 = 25 fits each)."""
    spec, X, arm, y = dev_data()
    rows = []
    for lrn, cfg in best_configs().items():
        r = cv_eval(spec, cfg, X, arm, y, seeds=(1, 2, 3, 4, 5))
        rows.append({"learner": lrn, "config": cfg_str(cfg), **r})
        log(f"- {now()} · E01 · {lrn}: Qini ×1000 {r['qini_x1000_mean']:.2f} ± {r['qini_x1000_sd']:.2f}; "
            f"extra visits/1000 at 20% budget {r['policy@0.2_mean']:.1f} ± {r['policy@0.2_sd']:.1f}")
    rows.sort(key=lambda r: -r["qini_x1000_mean"])
    save("E01", {"rows": rows})
    return table(rows, [("learner", "Learner"), ("qini_x1000_mean", "Qini ×1000 (mean)"), ("qini_x1000_sd", "sd"),
                        ("policy@0.1_mean", "Visits/1000 @10%"), ("policy@0.2_mean", "@20%"), ("policy@0.3_mean", "@30%"),
                        ("policy@0.2_sd", "sd @20%")])


LGBM_SPACE = {"num_leaves": [3, 7, 15, 31], "min_child_samples": [50, 100, 200, 400, 800, 1600],
              "n_estimators": [50, 100, 200, 400], "learning_rate": [0.02, 0.05, 0.1],
              "reg_lambda": [0.0, 1.0, 10.0], "colsample_bytree": [0.7, 1.0], "subsample": [0.7, 1.0], "subsample_freq": [1]}


def e02_extended_search():
    """Wider hyperparameter search (20 LightGBM configs per learner) plus linear models with pairwise
    interactions. Scored by out-of-fold Qini on one fixed CV split; dev set only."""
    spec, X, arm, y = dev_data()
    folds = folds_for(arm, y, SEED)
    lgbm = list(ParameterSampler(LGBM_SPACE, n_iter=20, random_state=SEED))
    cands = []
    for lrn in ("propensity", "s_learner", "t_learner", "transformed_outcome", "x_learner", "dr_learner"):
        cands += [{"learner": lrn, "base": "lgbm", "params": p} for p in lgbm]
    for a in (1.0, 10.0, 100.0):
        cands += [{"learner": "t_learner", "base": "logit2", "params": {"alpha": a}},
                  {"learner": "transformed_outcome", "base": "ridge2", "params": {"alpha": a}},
                  {"learner": "x_learner", "base": "logit2", "params": {"alpha": a}, "reg_base": "ridge2", "reg_params": {"alpha": a}},
                  {"learner": "dr_learner", "base": "logit2", "params": {"alpha": a}, "reg_base": "ridge2", "reg_params": {"alpha": a}}]
    rows = []
    t0 = time.time()
    for i, cfg in enumerate(cands, 1):
        oof = oof_predictions(spec, cfg, X, arm, y, folds)
        rows.append({"learner": cfg["learner"], "config": cfg_str(cfg), "cfg": cfg, "qini_x1000": mean_qini(oof, arm, y) * 1000,
                     "policy@0.2": policy_per_1000(oof, arm, y, 0.2), "policy@0.1": policy_per_1000(oof, arm, y, 0.1)})
        if i % 15 == 0 or i == len(cands):
            log(f"- {now()} · E02 · {i}/{len(cands)} configurations done ({(time.time()-t0)/60:.0f} min)")
    save("E02", {"rows": rows})
    best = {}
    for r in rows:
        if r["learner"] not in best or r["qini_x1000"] > best[r["learner"]]["qini_x1000"]:
            best[r["learner"]] = r
    out = sorted(best.values(), key=lambda r: -r["qini_x1000"])
    by_policy = max(rows, key=lambda r: r["policy@0.2"])
    return (table(out, [("learner", "Learner"), ("config", "Best config in wider search"), ("qini_x1000", "CV Qini ×1000"),
                        ("policy@0.2", "Visits/1000 @20%")])
            + f"\n\nBest single configuration by CV visits/1000 at a 20% budget (policy-aligned selection): "
              f"**{by_policy['learner']}** `{by_policy['config']}` → {by_policy['policy@0.2']:.1f} (Qini {by_policy['qini_x1000']:.2f})."
            + "\n\nThe pairwise-interaction linear models are included above under their learner when they won.")


def e03_learning_curve():
    """How much data does uplift modelling need? Train on a fraction of each training fold, score on
    the full validation fold. Relevant for small businesses with short customer lists."""
    spec, X, arm, y = dev_data()
    cfgs = best_configs()
    rows = []
    rng = np.random.default_rng(SEED)
    for frac in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        for lrn in ("propensity", "transformed_outcome", "t_learner", "dr_learner"):
            q, pol = [], []
            for s in (1, 2, 3):
                oof = np.zeros((len(y), spec.n_arms - 1))
                for tr, va in folds_for(arm, y, s):
                    sub = tr if frac == 1.0 else rng.choice(tr, int(len(tr) * frac), replace=False)
                    m = build(spec, cfgs[lrn]).fit(X.iloc[sub], arm[sub], y[sub])
                    oof[va] = m.predict(X.iloc[va])
                q.append(mean_qini(oof, arm, y) * 1000)
                pol.append(policy_per_1000(oof, arm, y, 0.2))
            rows.append({"train_fraction": frac, "train_customers": int(len(y) * 0.8 * frac), "learner": lrn,
                         "qini_x1000": float(np.mean(q)), "qini_sd": float(np.std(q)), "policy@0.2": float(np.mean(pol))})
        log(f"- {now()} · E03 · fraction {frac:.0%} done")
    save("E03", {"rows": rows})
    return table(rows, [("train_customers", "Training customers"), ("learner", "Learner"), ("qini_x1000", "CV Qini ×1000"),
                        ("qini_sd", "sd"), ("policy@0.2", "Visits/1000 @20%")])


def e04_feature_ablation():
    """Drop one feature at a time from the champion; the fall in CV Qini shows what drives uplift."""
    spec, X, arm, y = dev_data()
    champ = json.loads((ROOT / "models" / NAME / OUTCOME / "champion.json").read_text())["config"]
    full = cv_eval(spec, champ, X, arm, y, seeds=(1, 2, 3))["qini_x1000_mean"]
    rows = [{"dropped": "(none)", "qini_x1000": full, "change": 0.0}]
    for f in spec.features:
        s2 = replace(spec, numeric=tuple(c for c in spec.numeric if c != f), categorical=tuple(c for c in spec.categorical if c != f),
                     binary=tuple(c for c in spec.binary if c != f))
        q = cv_eval(s2, champ, X, arm, y, seeds=(1, 2, 3))["qini_x1000_mean"]
        rows.append({"dropped": f, "qini_x1000": q, "change": q - full})
        log(f"- {now()} · E04 · without {f}: Qini ×1000 {q:.2f} ({q - full:+.2f})")
    save("E04", {"champion": champ, "rows": rows})
    return table(sorted(rows, key=lambda r: r["change"]), [("dropped", "Feature removed"), ("qini_x1000", "CV Qini ×1000"), ("change", "Change vs full")])


def e05_learner_ensemble():
    """Average the uplift estimates of several learners (a simple, low-variance ensemble)."""
    spec, X, arm, y = dev_data()
    cfgs = best_configs()
    members = ["transformed_outcome", "t_learner", "x_learner", "dr_learner"]
    rows = []
    for s in (1, 2, 3):
        folds = folds_for(arm, y, s)
        oofs = {m: oof_predictions(spec, cfgs[m], X, arm, y, folds) for m in members}
        avg = np.mean([oofs[m] for m in members], axis=0)
        for name, sc in list(oofs.items()) + [("average_of_4", avg)]:
            rows.append({"seed": s, "model": name, "qini_x1000": mean_qini(sc, arm, y) * 1000, "policy@0.2": policy_per_1000(sc, arm, y, 0.2)})
        log(f"- {now()} · E05 · CV repeat {s}/3 done")
    agg = {}
    for r in rows:
        agg.setdefault(r["model"], []).append(r)
    out = [{"model": k, "qini_x1000": float(np.mean([r["qini_x1000"] for r in v])), "policy@0.2": float(np.mean([r["policy@0.2"] for r in v]))}
           for k, v in agg.items()]
    save("E05", {"rows": rows, "summary": out})
    return table(sorted(out, key=lambda r: -r["qini_x1000"]), [("model", "Model"), ("qini_x1000", "CV Qini ×1000 (3 repeats)"), ("policy@0.2", "Visits/1000 @20%")])


def e06_conversion_pipeline():
    """Full pipeline for the secondary outcome 'conversion' (purchase, ~1%). Pre-registered here:
    its locked-test evaluation runs exactly once, with the same test customers as the visit outcome."""
    rep = run_cv(NAME, "conversion", log=lambda m: None)
    log(f"- {now()} · E06 · conversion CV done; selected {rep['selected_strategy']}, uplift champion {rep['champion_uplift_learner']}")
    path = REPORTS_DIR / f"{NAME}_conversion_test.json"
    if path.exists():
        log(f"- {now()} · E06 · conversion test set already evaluated earlier; not re-running it")
    else:
        evaluate_on_test(NAME, "conversion", log=lambda m: None)
        log(f"- {now()} · E06 · conversion locked-test evaluation done (1×)")
    fit_ensemble(NAME, "conversion", log=lambda m: None)
    cv_policy_report(NAME, "conversion", log=lambda m: None)
    t = json.loads(path.read_text())
    rows = []
    for lrn, r in t["learners"].items():
        a = r["arms"]
        rows.append({"learner": lrn, **{f"qini {k}": f"{v['qini_x1000']['value']:.2f} [{v['qini_x1000']['ci'][0]:.2f}, {v['qini_x1000']['ci'][1]:.2f}]" for k, v in a.items()},
                     "conv/1000 @20%": f"{r['policy']['0.2']['incremental_per_1000']['value']:.2f}"})
    save("E06", {"test_summary": rows})
    cols = [("learner", "Learner")] + [(k, f"Test {k} ×1000") for k in rows[0] if k.startswith("qini")] + [("conv/1000 @20%", "Extra purchases/1000 @20%")]
    return table(rows, cols)


def e07_criteo():
    """Record the Criteo benchmark once its pipeline (run separately) has finished."""
    path = REPORTS_DIR / "criteo_visit_test.json"
    for _ in range(240):  # wait up to 4 h for the separate Criteo run
        if path.exists():
            break
        time.sleep(60)
    if not path.exists():
        return "_Criteo run did not finish within the waiting window._"
    t = json.loads(path.read_text())
    rows = []
    for lrn, r in t["learners"].items():
        q = r["arms"]["Ad shown"]["qini_x1000"]
        p = r["policy"]["0.2"]["incremental_per_1000"]
        rows.append({"learner": lrn, "qini": f"{q['value']:.2f} [{q['ci'][0]:.2f}, {q['ci'][1]:.2f}]",
                     "policy": f"{p['value']:.2f} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]"})
    save("E07", {"rows": rows})
    return (f"Locked test set: {t['n_test']:,} customers.\n\n"
            + table(rows, [("learner", "Learner"), ("qini", "Test Qini ×1000 [95% CI]"), ("policy", "Extra visits/1000 @20% [95% CI]")]))


def _repeated(spec, X, arm, y, cfgs: dict, seeds, k=5, tag="") -> list[dict]:
    rows = []
    for label, cfg in cfgs.items():
        r = cv_eval(spec, cfg, X, arm, y, seeds=seeds, k=k)
        rows.append({"candidate": label, "config": cfg_str(cfg), **r})
        log(f"- {now()} · {tag} · {label}: Qini ×1000 {r['qini_x1000_mean']:.2f} ± {r['qini_x1000_sd']:.2f}; "
            f"visits/1000 @20% {r['policy@0.2_mean']:.1f} ± {r['policy@0.2_sd']:.1f}")
    return sorted(rows, key=lambda r: -r["qini_x1000_mean"])


REPEATED_COLS = [("candidate", "Candidate"), ("config", "Config"), ("qini_x1000_mean", "Qini ×1000"), ("qini_x1000_sd", "sd"),
                 ("policy@0.1_mean", "Visits/1000 @10%"), ("policy@0.2_mean", "@20%"), ("policy@0.2_sd", "sd @20%")]


def e08_confirm_candidates():
    """Confirm the most promising E02/E04 findings with 5x5 repeated CV (single-split winners can be luck).
    Candidates: current champion, best-per-learner from the wider search, and the champion without the
    two features whose removal helped in E04 (history, zip_code)."""
    spec, X, arm, y = dev_data()
    champ = json.loads((ROOT / "models" / NAME / OUTCOME / "champion.json").read_text())["config"]
    e02 = json.loads((EXP_DIR / "E02.json").read_text())["rows"]
    cands = {"current champion": champ}
    for lrn in ("s_learner", "x_learner", "dr_learner", "t_learner", "propensity"):
        top = sorted([r for r in e02 if r["learner"] == lrn], key=lambda r: -r["qini_x1000"])[:2]
        for i, r in enumerate(top, 1):
            cands[f"{lrn} (E02 #{i})"] = r["cfg"]
    rows = _repeated(spec, X, arm, y, cands, seeds=(11, 12, 13, 14, 15), tag="E08")
    s2 = replace(spec, numeric=("recency",), categorical=("channel",))
    r = cv_eval(s2, champ, X, arm, y, seeds=(11, 12, 13, 14, 15))
    rows.append({"candidate": "champion without history & zip_code", "config": cfg_str(champ), **r})
    log(f"- {now()} · E08 · champion without history & zip_code: Qini ×1000 {r['qini_x1000_mean']:.2f} ± {r['qini_x1000_sd']:.2f}")
    save("E08", {"rows": rows})
    return table(sorted(rows, key=lambda r: -r["qini_x1000_mean"]), REPEATED_COLS)


def e09_robust_search():
    """Larger search for the strongest families (regularised LightGBM S-, X-, DR-learners), each config
    scored by 3x5 repeated CV so selection is less driven by one lucky split."""
    spec, X, arm, y = dev_data()
    space = {"num_leaves": [2, 3, 5, 7], "min_child_samples": [400, 800, 1600, 3200], "n_estimators": [100, 200, 400, 800],
             "learning_rate": [0.02, 0.05], "reg_lambda": [1.0, 10.0, 50.0], "colsample_bytree": [0.7, 1.0],
             "subsample": [0.7], "subsample_freq": [1]}
    configs = list(ParameterSampler(space, n_iter=30, random_state=SEED + 1))
    rows, t0 = [], time.time()
    total = len(configs) * 3
    i = 0
    for lrn in ("s_learner", "x_learner", "dr_learner"):
        for p in configs:
            i += 1
            cfg = {"learner": lrn, "base": "lgbm", "params": p}
            r = cv_eval(spec, cfg, X, arm, y, seeds=(21, 22, 23))
            rows.append({"candidate": lrn, "config": cfg_str(cfg), "cfg": cfg, **r})
            if i % 10 == 0:
                best = max(rows, key=lambda r: r["qini_x1000_mean"])
                log(f"- {now()} · E09 · {i}/{total} configs ({(time.time()-t0)/60:.0f} min); best so far {best['candidate']} "
                    f"Qini {best['qini_x1000_mean']:.2f} ± {best['qini_x1000_sd']:.2f}")
    save("E09", {"rows": rows})
    best = {}
    for r in rows:
        if r["candidate"] not in best or r["qini_x1000_mean"] > best[r["candidate"]]["qini_x1000_mean"]:
            best[r["candidate"]] = r
    return table(sorted(best.values(), key=lambda r: -r["qini_x1000_mean"]), REPEATED_COLS)


def e10_criteo_repeated():
    """Criteo: is the small uplift-vs-response-score edge stable? 3 CV shuffles x 3 folds on the
    1.68M-customer development set, with the per-shuffle paired difference."""
    spec, X, arm, y = dev_data(name="criteo")
    cv = json.loads((REPORTS_DIR / "criteo_visit_cv.json").read_text())
    cfgs = {k: cv["best_per_learner"][k]["config"] for k in ("propensity", "s_learner", "x_learner", "transformed_outcome")}
    per = {k: [] for k in cfgs}
    for s in (31, 32, 33):
        folds = folds_for(arm, y, s, k=3)
        for k, cfg in cfgs.items():
            oof = oof_predictions(spec, cfg, X, arm, y, folds)
            per[k].append({"qini": mean_qini(oof, arm, y) * 1000, "p10": policy_per_1000(oof, arm, y, 0.1), "p20": policy_per_1000(oof, arm, y, 0.2)})
        log(f"- {now()} · E10 · Criteo CV shuffle {s - 30}/3 done: " + ", ".join(f"{k} Qini {v[-1]['qini']:.2f}" for k, v in per.items()))
    rows = []
    for k, v in per.items():
        d = [a["qini"] - b["qini"] for a, b in zip(v, per["propensity"])]
        rows.append({"candidate": k, "qini": float(np.mean([a["qini"] for a in v])), "qini_sd": float(np.std([a["qini"] for a in v])),
                     "p10": float(np.mean([a["p10"] for a in v])), "p20": float(np.mean([a["p20"] for a in v])),
                     "diff_vs_propensity": f"{np.mean(d):+.2f} (min {min(d):+.2f}, max {max(d):+.2f})"})
    save("E10", {"per_seed": per, "rows": rows})
    return table(sorted(rows, key=lambda r: -r["qini"]), [("candidate", "Learner"), ("qini", "Qini ×1000"), ("qini_sd", "sd"),
                 ("p10", "Visits/1000 @10%"), ("p20", "@20%"), ("diff_vs_propensity", "Qini minus response score (per shuffle)")])


def e11_criteo_learning_curve():
    """Criteo: how many customers before uplift beats the response score? Train on a fraction of each
    training fold (3-fold CV), score on the full validation folds."""
    spec, X, arm, y = dev_data(name="criteo")
    cv = json.loads((REPORTS_DIR / "criteo_visit_cv.json").read_text())
    cfgs = {k: cv["best_per_learner"][k]["config"] for k in ("propensity", "s_learner")}
    rng = np.random.default_rng(SEED)
    rows = []
    for frac in (0.005, 0.02, 0.1, 0.4, 1.0):
        for k, cfg in cfgs.items():
            oof = np.zeros((len(y), 1))
            for tr, va in folds_for(arm, y, 41, k=3):
                sub = tr if frac == 1.0 else rng.choice(tr, int(len(tr) * frac), replace=False)
                oof[va] = build(spec, cfg).fit(X.iloc[sub], arm[sub], y[sub]).predict(X.iloc[va])
            rows.append({"train_customers": int(len(y) * 2 / 3 * frac), "learner": k, "qini": mean_qini(oof, arm, y) * 1000,
                         "p20": policy_per_1000(oof, arm, y, 0.2)})
        log(f"- {now()} · E11 · fraction {frac:.1%} done: " + ", ".join(f"{r['learner']} Qini {r['qini']:.2f}" for r in rows[-2:]))
    save("E11", {"rows": rows})
    return table(rows, [("train_customers", "Training customers"), ("learner", "Learner"), ("qini", "CV Qini ×1000"), ("p20", "Visits/1000 @20%")])


def e12_gain_calibration():
    """The planner predicted ~2x the extra visits later measured on the test set. Can a shrink factor
    learned on held-out folds fix the size of predicted gains? Nested on the development set: the factor
    is estimated from 4 folds' out-of-fold predictions and checked on the 5th."""
    spec, X, arm, y = dev_data()
    champ = json.loads((ROOT / "models" / NAME / OUTCOME / "champion.json").read_text())["config"]
    probs = M.arm_probabilities(arm, spec.n_arms)
    rows = []
    for s in (51, 52, 53):
        oof = oof_predictions(spec, champ, X, arm, y, folds_for(arm, y, s))
        outer = folds_for(arm, y, s + 100)
        for fi, (fit_idx, chk_idx) in enumerate(outer):
            def pred_vs_meas(idx):
                a = M.budget_policy(oof[idx], 0.2)
                chosen = np.where(a > 0, a - 1, 0)
                pred = float(oof[idx][np.arange(len(idx)), chosen][a > 0].sum())
                meas = M.incremental_responses(a, arm[idx], y[idx], probs)
                return pred, meas
            pf, mf = pred_vs_meas(fit_idx)
            factor = mf / pf if pf > 0 else 1.0
            pc, mc = pred_vs_meas(chk_idx)
            rows.append({"seed": s, "fold": fi, "factor": factor, "pred_raw": pc, "pred_calibrated": pc * factor, "measured": mc})
        log(f"- {now()} · E12 · CV repeat {s - 50}/3 done")
    raw_err = [abs(r["pred_raw"] - r["measured"]) for r in rows]
    cal_err = [abs(r["pred_calibrated"] - r["measured"]) for r in rows]
    summary = {"mean_factor": float(np.mean([r["factor"] for r in rows])), "sd_factor": float(np.std([r["factor"] for r in rows])),
               "mean_abs_error_raw": float(np.mean(raw_err)), "mean_abs_error_calibrated": float(np.mean(cal_err)),
               "mean_pred_raw": float(np.mean([r["pred_raw"] for r in rows])), "mean_measured": float(np.mean([r["measured"] for r in rows]))}
    save("E12", {"rows": rows, "summary": summary})
    return (f"Per check-fold (~10,240 customers, 20% budget): raw predicted extra visits {summary['mean_pred_raw']:.0f} vs measured "
            f"{summary['mean_measured']:.0f} on average. Learned shrink factor {summary['mean_factor']:.2f} ± {summary['sd_factor']:.2f}. "
            f"Mean absolute error of the predicted gain: raw {summary['mean_abs_error_raw']:.1f} → calibrated {summary['mean_abs_error_calibrated']:.1f} visits.")


def e13_spend_uplift():
    """Revenue: can we target extra *spend* (dollars) rather than visits? Transformed-outcome regression on
    spend (no classifier needed) vs a response-model baseline E[spend | e-mailed, x]. Development set only."""
    from .learners import TransformedOutcome, make_regressor
    spec, X, arm, _ = dev_data()
    df = load_processed(NAME)
    dev = df.iloc[make_split(df, NAME)["dev_idx"]].reset_index(drop=True)
    spend = dev["spend"].to_numpy(float)
    probs = M.arm_probabilities(arm, spec.n_arms)
    rows = []
    cands = {"transformed_outcome ridge": ("to", "ridge", {"alpha": 10.0}),
             "transformed_outcome lgbm": ("to", "lgbm", {"num_leaves": 3, "min_child_samples": 1600, "n_estimators": 200, "learning_rate": 0.05}),
             "response model (spend if e-mailed)": ("resp", "lgbm", {"num_leaves": 3, "min_child_samples": 400, "n_estimators": 100, "learning_rate": 0.05})}
    res = {k: [] for k in list(cands) + ["random"]}
    for s in (61, 62, 63):
        folds = folds_for(arm, (spend > 0).astype(int), s)
        for name, (kind, base, params) in cands.items():
            oof = np.zeros((len(spend), spec.n_arms - 1))
            for tr, va in folds:
                if kind == "to":
                    m = TransformedOutcome(spec, base, params).fit(X.iloc[tr], arm[tr], spend[tr])
                    oof[va] = m.predict(X.iloc[va])
                else:
                    for k in range(1, spec.n_arms):
                        t = tr[arm[tr] == k]
                        oof[va, k - 1] = make_regressor(spec, base, params).fit(X.iloc[t], spend[t]).predict(X.iloc[va])
            a = M.budget_policy(oof, 0.2)
            res[name].append(M.incremental_responses(a, arm, spend, probs) / len(spend) * 1000)
        rnd = np.random.default_rng(s).random((len(spend), spec.n_arms - 1))
        res["random"].append(M.incremental_responses(M.budget_policy(rnd, 0.2), arm, spend, probs) / len(spend) * 1000)
        log(f"- {now()} · E13 · CV repeat {s - 60}/3 done")
    for k, v in res.items():
        rows.append({"strategy": k, "extra_dollars_per_1000": float(np.mean(v)), "sd": float(np.std(v))})
    save("E13", {"rows": rows})
    return ("Extra spend ($ per 1,000 customers) when contacting 20%, out-of-fold, 3 CV repeats. Spend is very noisy "
            "(~1% buy, and amounts vary widely), so read the sd.\n\n"
            + table(sorted(rows, key=lambda r: -r["extra_dollars_per_1000"]), [("strategy", "Strategy"), ("extra_dollars_per_1000", "Extra $/1000 @20%"), ("sd", "sd")]))


EXPERIMENTS = {
    "E01": ("Repeated cross-validation (stability of every learner)", e01_repeated_cv),
    "E02": ("Wider hyperparameter search + interaction features", e02_extended_search),
    "E03": ("Learning curve: how many customers are needed", e03_learning_curve),
    "E04": ("Feature ablation for the champion", e04_feature_ablation),
    "E05": ("Ensemble of uplift learners", e05_learner_ensemble),
    "E06": ("Secondary outcome: purchases (conversion)", e06_conversion_pipeline),
    "E07": ("Criteo large-scale benchmark", e07_criteo),
    "E08": ("Confirm promising candidates with repeated CV", e08_confirm_candidates),
    "E09": ("Robust search: regularised LightGBM S/X/DR-learners (3x5 CV per config)", e09_robust_search),
    "E10": ("Criteo: repeated CV, uplift vs response score", e10_criteo_repeated),
    "E11": ("Criteo: learning curve", e11_criteo_learning_curve),
    "E12": ("Calibrating the size of predicted gains", e12_gain_calibration),
    "E13": ("Revenue (spend) uplift", e13_spend_uplift),
}


def main(ids):
    ids = ids or list(EXPERIMENTS)
    log(f"## Queue started {now()}\n\nExperiments: " + ", ".join(f"{i} ({EXPERIMENTS[i][0]})" for i in ids))
    for i in ids:
        title, fn = EXPERIMENTS[i]
        t0 = time.time()
        log(f"### {i} · {title}\n\n- {now()} · started. {fn.__doc__.strip()}")
        try:
            result = fn()
            log(f"- {now()} · finished in {(time.time() - t0) / 60:.1f} min\n\n{result}")
        except Exception:
            log(f"- {now()} · **FAILED** after {(time.time() - t0) / 60:.1f} min\n\n```\n{traceback.format_exc()[-2000:]}\n```")
    log(f"## Queue finished {now()}")


if __name__ == "__main__":
    main(sys.argv[1:])
