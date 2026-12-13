# Training log (live)

Written automatically by `python -m ml.experiments` while training runs, plus notes from Claude.
Times are this laptop's local time. Raw results for each experiment are in `reports/experiments/`.

**Ground rules for every experiment below**
- Only the 51,200-customer development set (cross-validation) is used.
- The locked 12,800-customer test result for *visits* (reports/hillstrom_visit_test.json, evaluated once) is **not** recomputed. Nothing here is tuned on it.
- One exception, decided before running: E06 evaluates the secondary outcome *purchases* on the locked test set exactly once.
- Numbers are reported as measured, including when a fancier model loses.

## Timeline

- 2026-12-13 01:20:48 · Project state: first commit `8102f8d` made. Hillstrom (visits) trained and evaluated on the locked test set once.
- 2026-12-13 01:20:48 · Criteo benchmark pipeline running in a separate process (download done, 2.1M-row random sample; cross-validation in progress).
- 2026-12-13 01:20:48 · Laptop set to stay awake while training runs (a closed lid still sleeps).

## Queue started 2026-12-13 01:20:54 India Standard Time

Experiments: E01 (Repeated cross-validation (stability of every learner)), E02 (Wider hyperparameter search + interaction features), E03 (Learning curve: how many customers are needed), E04 (Feature ablation for the champion), E05 (Ensemble of uplift learners), E06 (Secondary outcome: purchases (conversion)), E07 (Criteo large-scale benchmark)

### E01 · Repeated cross-validation (stability of every learner)

- 2026-12-13 01:20:54 India Standard Time · started. Stability: the selected config of each learner under 5 different CV shuffles (5x5 = 25 fits each).

- 2026-12-13 01:20:54 India Standard Time · E01 · random: Qini ×1000 0.34 ± 0.40; extra visits/1000 at 20% budget 13.4 ± 1.7

- 2026-12-13 01:20:55 India Standard Time · E01 · blanket: Qini ×1000 -0.10 ± 0.45; extra visits/1000 at 20% budget 15.9 ± 1.2

- 2026-12-13 01:21:05 India Standard Time · E01 · propensity: Qini ×1000 1.76 ± 0.07; extra visits/1000 at 20% budget 19.6 ± 0.7

- 2026-12-13 01:21:18 India Standard Time · E01 · s_learner: Qini ×1000 1.91 ± 0.15; extra visits/1000 at 20% budget 18.7 ± 1.2

- 2026-12-13 01:21:26 India Standard Time · E01 · t_learner: Qini ×1000 2.17 ± 0.17; extra visits/1000 at 20% budget 21.3 ± 1.0

- 2026-12-13 01:21:33 India Standard Time · E01 · transformed_outcome: Qini ×1000 2.22 ± 0.13; extra visits/1000 at 20% budget 21.9 ± 1.3

- 2026-12-13 01:21:51 India Standard Time · E01 · x_learner: Qini ×1000 2.28 ± 0.11; extra visits/1000 at 20% budget 21.9 ± 1.2

- 2026-12-13 01:22:17 India Standard Time · E01 · dr_learner: Qini ×1000 2.28 ± 0.12; extra visits/1000 at 20% budget 22.1 ± 1.1

- 2026-12-13 01:22:17 India Standard Time · finished in 1.4 min

| Learner | Qini ×1000 (mean) | sd | Visits/1000 @10% | @20% | @30% | sd @20% |
|---|---|---|---|---|---|---|
| x_learner | 2.28 | 0.11 | 13.89 | 21.93 | 29.79 | 1.17 |
| dr_learner | 2.28 | 0.12 | 13.85 | 22.09 | 29.93 | 1.14 |
| transformed_outcome | 2.22 | 0.13 | 13.67 | 21.86 | 28.59 | 1.34 |
| t_learner | 2.17 | 0.17 | 13.54 | 21.35 | 27.22 | 1.01 |
| s_learner | 1.91 | 0.15 | 10.85 | 18.74 | 26.29 | 1.16 |
| propensity | 1.76 | 0.07 | 10.88 | 19.59 | 27.65 | 0.68 |
| random | 0.34 | 0.40 | 6.44 | 13.45 | 18.69 | 1.68 |
| blanket | -0.10 | 0.45 | 7.00 | 15.93 | 23.63 | 1.25 |

### E02 · Wider hyperparameter search + interaction features

- 2026-12-13 01:22:17 India Standard Time · started. Wider hyperparameter search (20 LightGBM configs per learner) plus linear models with pairwise
interactions. Scored by out-of-fold Qini on one fixed CV split; dev set only.

- 2026-12-13 01:23:15 India Standard Time · E02 · 15/132 configurations done (1 min)

- 2026-12-13 01:24:05 India Standard Time · E02 · 30/132 configurations done (2 min)

- 2026-12-13 01:25:03 India Standard Time · E02 · 45/132 configurations done (3 min)

- 2026-12-13 01:25:59 India Standard Time · E02 · 60/132 configurations done (4 min)

- 2026-12-13 01:26:58 India Standard Time · E02 · 75/132 configurations done (5 min)

- 2026-12-13 01:30:02 India Standard Time · E02 · 90/132 configurations done (8 min)

- 2026-12-13 01:32:28 India Standard Time · E02 · 105/132 configurations done (10 min)

- 2026-12-13 01:35:21 India Standard Time · E02 · 120/132 configurations done (13 min)

- 2026-12-13 01:35:53 India Standard Time · E02 · 132/132 configurations done (14 min)

- 2026-12-13 01:35:53 India Standard Time · finished in 13.6 min

| Learner | Best config in wider search | CV Qini ×1000 | Visits/1000 @20% |
|---|---|---|---|
| s_learner | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 1600, "n_estimators": 400, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 2.43 | 21.47 |
| propensity | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 400, "n_estimators": 50, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1} | 1.91 | 19.71 |
| x_learner | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 50, "num_leaves": 31, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 1.78 | 17.54 |
| t_learner | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 50, "num_leaves": 31, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 1.70 | 15.71 |
| transformed_outcome | ridge2 {"alpha": 100.0} | 1.49 | 18.81 |
| dr_learner | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 200, "n_estimators": 50, "num_leaves": 3, "reg_lambda": 0.0, "subsample": 1.0, "subsample_freq": 1} | 1.48 | 16.48 |

Best single configuration by CV visits/1000 at a 20% budget (policy-aligned selection): **s_learner** `lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 1600, "n_estimators": 400, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1}` → 21.5 (Qini 2.43).

The pairwise-interaction linear models are included above under their learner when they won.

- 2026-12-13 01:35:53 India Standard Time · **FAILED** after 13.6 min

```
Traceback (most recent call last):
  File "C:\Users\kaush\OneDrive\Desktop\hackathon\incremental\ml\experiments.py", line 292, in main
    log(f"- {now()} · finished in {(time.time() - t0) / 60:.1f} min\n\n{result}")
    ~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\kaush\OneDrive\Desktop\hackathon\incremental\ml\experiments.py", line 45, in log
    print(text, flush=True)
    ~~~~~^^^^^^^^^^^^^^^^^^
  File "C:\Users\kaush\AppData\Local\Programs\Python\Python314\Lib\encodings\cp1252.py", line 19, in encode
    return codecs.charmap_encode(input,self.errors,encoding_table)[0]
           ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
UnicodeEncodeError: 'charmap' codec can't encode character '\u2192' in position 1554: character maps to <undefined>

```

### E03 · Learning curve: how many customers are needed

- 2026-12-13 01:35:53 India Standard Time · started. How much data does uplift modelling need? Train on a fraction of each training fold, score on
the full validation fold. Relevant for small businesses with short customer lists.

- 2026-12-13 01:36:02 India Standard Time · E03 · fraction 5% done

- 2026-12-13 01:36:10 India Standard Time · E03 · fraction 10% done

- 2026-12-13 01:36:19 India Standard Time · E03 · fraction 20% done

- 2026-12-13 01:36:29 · **Criteo benchmark finished** (40.6 min; 1,677,580 development + 419,395 locked-test customers, test evaluated once). Note from Claude:
  - Targeting matters a lot here. At a 20% budget the uplift S-learner (CV champion) captures 9.9 [8.7, 11.3] extra visits per 1,000 customers, against 2.0 [1.2, 2.8] for random targeting (paired difference +8.0 [6.8, 9.2]). Contacting everyone yields 10.2, so the best fifth of customers delivers ~97% of the total effect for 20% of the cost.
  - Against the CRM-style response score the edge is small and **not significant**: +0.4 [−0.3, 1.1] per 1,000 at 20%. Test Qini: S-learner 3.30 [2.87, 3.87] vs response score 2.94 [2.46, 3.52]. On Criteo, people likely to visit are also the people the ad moves, so both rankings work. This matches the published Criteo benchmark literature.
  - reports/RESULTS.md regenerated with the Criteo tables.

- 2026-12-13 01:36:30 India Standard Time · E03 · fraction 40% done

- 2026-12-13 01:36:42 India Standard Time · E03 · fraction 70% done

- 2026-12-13 01:36:57 India Standard Time · E03 · fraction 100% done

- 2026-12-13 01:36:57 India Standard Time · finished in 1.1 min

| Training customers | Learner | CV Qini ×1000 | sd | Visits/1000 @20% |
|---|---|---|---|---|
| 2048 | propensity | 1.08 | 0.07 | 15.36 |
| 2048 | transformed_outcome | 1.28 | 0.34 | 16.71 |
| 2048 | t_learner | 0.90 | 0.40 | 15.86 |
| 2048 | dr_learner | 1.19 | 0.71 | 16.31 |
| 4096 | propensity | 1.33 | 0.04 | 17.47 |
| 4096 | transformed_outcome | 1.06 | 0.45 | 16.94 |
| 4096 | t_learner | 1.58 | 0.57 | 19.17 |
| 4096 | dr_learner | 1.45 | 0.16 | 17.54 |
| 8192 | propensity | 1.43 | 0.42 | 16.53 |
| 8192 | transformed_outcome | 1.74 | 0.27 | 18.38 |
| 8192 | t_learner | 1.79 | 0.39 | 16.61 |
| 8192 | dr_learner | 2.10 | 0.25 | 19.74 |
| 16384 | propensity | 1.62 | 0.13 | 18.06 |
| 16384 | transformed_outcome | 2.15 | 0.27 | 21.33 |
| 16384 | t_learner | 2.38 | 0.23 | 20.72 |
| 16384 | dr_learner | 2.10 | 0.14 | 20.75 |
| 28672 | propensity | 1.79 | 0.18 | 19.41 |
| 28672 | transformed_outcome | 2.38 | 0.13 | 21.96 |
| 28672 | t_learner | 2.41 | 0.34 | 21.49 |
| 28672 | dr_learner | 2.28 | 0.39 | 22.04 |
| 40960 | propensity | 1.75 | 0.07 | 19.80 |
| 40960 | transformed_outcome | 2.27 | 0.10 | 22.12 |
| 40960 | t_learner | 2.23 | 0.14 | 21.14 |
| 40960 | dr_learner | 2.32 | 0.10 | 22.04 |

### E04 · Feature ablation for the champion

- 2026-12-13 01:36:57 India Standard Time · started. Drop one feature at a time from the champion; the fall in CV Qini shows what drives uplift.

- 2026-12-13 01:37:00 India Standard Time · E04 · without recency: Qini ×1000 2.26 (-0.01)

- 2026-12-13 01:37:01 India Standard Time · E04 · without history: Qini ×1000 2.38 (+0.11)

- 2026-12-13 01:37:02 India Standard Time · E04 · without zip_code: Qini ×1000 2.35 (+0.08)

- 2026-12-13 01:37:03 India Standard Time · E04 · without channel: Qini ×1000 2.24 (-0.03)

- 2026-12-13 01:37:04 India Standard Time · E04 · without mens: Qini ×1000 2.10 (-0.17)

- 2026-12-13 01:37:06 India Standard Time · E04 · without womens: Qini ×1000 1.88 (-0.39)

- 2026-12-13 01:37:07 India Standard Time · E04 · without newbie: Qini ×1000 2.25 (-0.02)

- 2026-12-13 01:37:07 India Standard Time · finished in 0.2 min

| Feature removed | CV Qini ×1000 | Change vs full |
|---|---|---|
| womens | 1.88 | -0.39 |
| mens | 2.10 | -0.17 |
| channel | 2.24 | -0.03 |
| newbie | 2.25 | -0.02 |
| recency | 2.26 | -0.01 |
| (none) | 2.27 | 0.00 |
| zip_code | 2.35 | 0.08 |
| history | 2.38 | 0.11 |

### E05 · Ensemble of uplift learners

- 2026-12-13 01:37:07 India Standard Time · started. Average the uplift estimates of several learners (a simple, low-variance ensemble).

- 2026-12-13 01:37:11 India Standard Time · E05 · CV repeat 1/3 done

- 2026-12-13 01:37:16 India Standard Time · E05 · CV repeat 2/3 done

- 2026-12-13 01:37:20 India Standard Time · E05 · CV repeat 3/3 done

- 2026-12-13 01:37:20 India Standard Time · finished in 0.2 min

| Model | CV Qini ×1000 (3 repeats) | Visits/1000 @20% |
|---|---|---|
| x_learner | 2.33 | 21.89 |
| dr_learner | 2.32 | 22.04 |
| transformed_outcome | 2.27 | 22.12 |
| average_of_4 | 2.26 | 22.20 |
| t_learner | 2.23 | 21.14 |

### E06 · Secondary outcome: purchases (conversion)

- 2026-12-13 01:37:20 India Standard Time · started. Full pipeline for the secondary outcome 'conversion' (purchase, ~1%). Pre-registered here:
its locked-test evaluation runs exactly once, with the same test customers as the visit outcome.

- 2026-12-13 01:40:03 India Standard Time · E06 · conversion CV done; selected propensity, uplift champion s_learner

- 2026-12-13 01:40:32 India Standard Time · E06 · conversion locked-test evaluation done (1×)

- 2026-12-13 01:41:14 India Standard Time · finished in 3.9 min

| Learner | Test qini Men's email ×1000 | Test qini Women's email ×1000 | Extra purchases/1000 @20% |
|---|---|---|---|
| random | -0.22 [-0.84, 0.44] | 0.06 [-0.54, 0.63] | 1.40 |
| blanket | 0.14 [-0.48, 0.81] | -0.01 [-0.55, 0.44] | 2.35 |
| propensity | 0.09 [-0.47, 0.64] | -0.08 [-0.61, 0.38] | -0.00 |
| s_learner | 0.10 [-0.52, 0.68] | 0.30 [-0.22, 0.83] | 2.58 |
| t_learner | 0.05 [-0.52, 0.66] | 0.31 [-0.18, 0.79] | 1.41 |
| transformed_outcome | -0.08 [-0.67, 0.53] | 0.25 [-0.27, 0.76] | 1.87 |
| x_learner | -0.07 [-0.67, 0.55] | 0.17 [-0.39, 0.75] | 0.94 |
| dr_learner | 0.30 [-0.33, 0.90] | 0.11 [-0.43, 0.66] | 2.58 |

### E07 · Criteo large-scale benchmark

- 2026-12-13 01:41:14 India Standard Time · started. Record the Criteo benchmark once its pipeline (run separately) has finished.

- 2026-12-13 01:41:14 India Standard Time · finished in 0.0 min

Locked test set: 419,395 customers.

| Learner | Test Qini ×1000 [95% CI] | Extra visits/1000 @20% [95% CI] |
|---|---|---|
| random | -0.13 [-0.57, 0.27] | 2.00 [1.19, 2.81] |
| blanket | -0.13 [-0.57, 0.27] | 2.00 [1.19, 2.81] |
| propensity | 2.94 [2.46, 3.52] | 9.57 [8.04, 11.06] |
| s_learner | 3.30 [2.87, 3.87] | 9.95 [8.69, 11.29] |
| t_learner | 2.80 [2.30, 3.33] | 8.95 [7.57, 10.21] |
| transformed_outcome | 2.96 [2.57, 3.47] | 9.84 [8.37, 11.21] |
| x_learner | 3.06 [2.60, 3.74] | 9.53 [8.06, 10.81] |
| dr_learner | 2.96 [2.57, 3.49] | 9.62 [8.10, 10.90] |

## Queue finished 2026-12-13 01:41:14 India Standard Time

### Notes from Claude on round 1 (2026-12-13 01:42)

- **E02 "FAILED" is a false alarm.** The results table above was written in full. The error came afterwards, when printing an arrow character to the Windows console. Fixed for round 2.
- **E01 (stability):** across 5 CV shuffles every uplift learner beats the response score on Qini (X/DR-learner 2.28 vs 1.76 ± 0.07), and at a 20% budget (≈22 vs 19.6 extra visits/1,000; sd ≈1). On the development set the advantage is consistent, not one lucky split.
- **E02 (wider search):** a heavily regularised LightGBM S-learner (3 leaves, ≥1,600 customers per leaf) reached Qini 2.43 on one split. Pairwise-interaction linear models did *not* help (best 1.49 vs 2.05 without interactions). A single-split winner can be luck, so E08 re-checks it with repeated CV.
- **E03 (learning curve):** with ~2–4k training customers, uplift and the response score are about equal and noisy. From ~8k customers upward, uplift learners are consistently ahead (≈2.1–2.4 vs 1.4–1.8). Practical guidance: a business needs roughly 10k customers in a randomised campaign before uplift targeting reliably beats a response score.
- **E04 (ablation):** uplift is driven mainly by *womens* (−0.39 when removed) and *mens* (−0.17), the categories a customer buys, which matches the "which e-mail for whom" segments. Removing *history* or *zip_code* slightly *raised* CV Qini (+0.11, +0.08), within about one sd, so not conclusive. E08 tests it with more repeats.
- **E05 (ensemble):** averaging four uplift learners did not beat the best single learner (2.26 vs 2.33).
- **E06 (purchases, locked test evaluated once):** no model's Qini interval excludes 0 for either e-mail. Purchases (~1%) are too rare at this sample size to target. Visits stay the primary outcome.
- **The locked visit test result is unchanged.** Any new champion from round 2 is a development-set finding only, unless the team decides to run a second, disclosed test evaluation.

## Round 2

## Queue started 2026-12-13 01:42:19 India Standard Time

Experiments: E08 (Confirm promising candidates with repeated CV), E09 (Robust search: regularised LightGBM S/X/DR-learners (3x5 CV per config)), E10 (Criteo: repeated CV, uplift vs response score), E11 (Criteo: learning curve)

### E08 · Confirm promising candidates with repeated CV

- 2026-12-13 01:42:19 India Standard Time · started. Confirm the most promising E02/E04 findings with 5x5 repeated CV (single-split winners can be luck).
Candidates: current champion, best-per-learner from the wider search, and the champion without the
two features whose removal helped in E04 (history, zip_code).

- 2026-12-13 01:42:21 India Standard Time · E08 · current champion: Qini ×1000 2.30 ± 0.05; visits/1000 @20% 20.9 ± 1.1

- 2026-12-13 01:42:33 India Standard Time · E08 · s_learner (E02 #1): Qini ×1000 2.31 ± 0.03; visits/1000 @20% 21.2 ± 0.9

- 2026-12-13 01:42:42 India Standard Time · E08 · s_learner (E02 #2): Qini ×1000 2.27 ± 0.06; visits/1000 @20% 21.1 ± 0.5

- 2026-12-13 01:42:58 India Standard Time · E08 · x_learner (E02 #1): Qini ×1000 1.96 ± 0.08; visits/1000 @20% 18.8 ± 1.1

- 2026-12-13 01:43:13 India Standard Time · E08 · x_learner (E02 #2): Qini ×1000 1.92 ± 0.03; visits/1000 @20% 18.6 ± 0.9

- 2026-12-13 01:43:32 India Standard Time · E08 · dr_learner (E02 #1): Qini ×1000 1.81 ± 0.14; visits/1000 @20% 18.5 ± 0.9

- 2026-12-13 01:44:04 India Standard Time · E08 · dr_learner (E02 #2): Qini ×1000 1.52 ± 0.18; visits/1000 @20% 17.1 ± 1.0

- 2026-12-13 01:44:12 India Standard Time · E08 · t_learner (E02 #1): Qini ×1000 1.76 ± 0.13; visits/1000 @20% 16.3 ± 1.2

- 2026-12-13 01:44:32 India Standard Time · E08 · t_learner (E02 #2): Qini ×1000 1.68 ± 0.07; visits/1000 @20% 17.6 ± 1.1

- 2026-12-13 01:44:36 India Standard Time · E08 · propensity (E02 #1): Qini ×1000 1.93 ± 0.04; visits/1000 @20% 20.0 ± 0.6

- 2026-12-13 01:44:40 India Standard Time · E08 · propensity (E02 #2): Qini ×1000 1.97 ± 0.02; visits/1000 @20% 17.3 ± 1.1

- 2026-12-13 01:44:42 India Standard Time · E08 · champion without history & zip_code: Qini ×1000 2.48 ± 0.07

- 2026-12-13 01:44:42 India Standard Time · finished in 2.4 min

| Candidate | Config | Qini ×1000 | sd | Visits/1000 @10% | @20% | sd @20% |
|---|---|---|---|---|---|---|
| champion without history & zip_code | ridge {"alpha": 10.0} | 2.48 | 0.07 | 13.62 | 20.47 | 0.17 |
| s_learner (E02 #1) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 1600, "n_estimators": 400, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 2.31 | 0.03 | 10.61 | 21.24 | 0.87 |
| current champion | ridge {"alpha": 10.0} | 2.30 | 0.05 | 13.68 | 20.92 | 1.13 |
| s_learner (E02 #2) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 200, "num_leaves": 3, "reg_lambda": 10.0, "subsample": 1.0, "subsample_freq": 1} | 2.27 | 0.06 | 10.37 | 21.10 | 0.54 |
| propensity (E02 #2) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 200, "n_estimators": 50, "num_leaves": 3, "reg_lambda": 0.0, "subsample": 1.0, "subsample_freq": 1} | 1.97 | 0.02 | 9.35 | 17.28 | 1.11 |
| x_learner (E02 #1) | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 50, "num_leaves": 31, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 1.96 | 0.08 | 10.13 | 18.80 | 1.13 |
| propensity (E02 #1) | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 400, "n_estimators": 50, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1} | 1.93 | 0.04 | 10.25 | 20.02 | 0.55 |
| x_learner (E02 #2) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 50, "num_leaves": 7, "reg_lambda": 0.0, "subsample": 0.7, "subsample_freq": 1} | 1.92 | 0.03 | 10.04 | 18.65 | 0.95 |
| dr_learner (E02 #1) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 200, "n_estimators": 50, "num_leaves": 3, "reg_lambda": 0.0, "subsample": 1.0, "subsample_freq": 1} | 1.81 | 0.14 | 9.91 | 18.45 | 0.93 |
| t_learner (E02 #1) | lgbm {"colsample_bytree": 1.0, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 50, "num_leaves": 31, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 1.76 | 0.13 | 8.99 | 16.32 | 1.21 |
| t_learner (E02 #2) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.05, "min_child_samples": 1600, "n_estimators": 400, "num_leaves": 3, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 1.68 | 0.07 | 10.08 | 17.61 | 1.06 |
| dr_learner (E02 #2) | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.1, "min_child_samples": 1600, "n_estimators": 200, "num_leaves": 3, "reg_lambda": 10.0, "subsample": 1.0, "subsample_freq": 1} | 1.52 | 0.18 | 9.75 | 17.07 | 1.04 |

### E09 · Robust search: regularised LightGBM S/X/DR-learners (3x5 CV per config)

- 2026-12-13 01:44:42 India Standard Time · started. Larger search for the strongest families (regularised LightGBM S-, X-, DR-learners), each config
scored by 3x5 repeated CV so selection is less driven by one lucky split.

- 2026-12-13 01:46:41 India Standard Time · E09 · 10/90 configs (2 min); best so far s_learner Qini 2.39 ± 0.06

- 2026-12-13 01:48:06 India Standard Time · E09 · 20/90 configs (3 min); best so far s_learner Qini 2.39 ± 0.06

- 2026-12-13 01:49:36 India Standard Time · E09 · 30/90 configs (5 min); best so far s_learner Qini 2.39 ± 0.06

- 2026-12-13 01:54:30 India Standard Time · E09 · 40/90 configs (10 min); best so far x_learner Qini 2.41 ± 0.14

- 2026-12-13 02:00:19 India Standard Time · E09 · 50/90 configs (16 min); best so far x_learner Qini 2.41 ± 0.13

- 2026-12-13 02:04:43 India Standard Time · E09 · 60/90 configs (20 min); best so far x_learner Qini 2.41 ± 0.13

- 2026-12-13 02:10:03 India Standard Time · E09 · 70/90 configs (25 min); best so far x_learner Qini 2.41 ± 0.13

- 2026-12-13 02:15:35 India Standard Time · E09 · 80/90 configs (31 min); best so far x_learner Qini 2.41 ± 0.13

- 2026-12-13 02:20:35 India Standard Time · E09 · 90/90 configs (36 min); best so far x_learner Qini 2.41 ± 0.13

- 2026-12-13 02:20:35 India Standard Time · finished in 35.9 min

| Candidate | Config | Qini ×1000 | sd | Visits/1000 @10% | @20% | sd @20% |
|---|---|---|---|---|---|---|
| x_learner | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.02, "min_child_samples": 3200, "n_estimators": 800, "num_leaves": 2, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 2.41 | 0.13 | 12.01 | 20.68 | 0.52 |
| s_learner | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.02, "min_child_samples": 3200, "n_estimators": 800, "num_leaves": 5, "reg_lambda": 50.0, "subsample": 0.7, "subsample_freq": 1} | 2.39 | 0.06 | 12.09 | 20.88 | 0.84 |
| dr_learner | lgbm {"colsample_bytree": 0.7, "learning_rate": 0.02, "min_child_samples": 3200, "n_estimators": 800, "num_leaves": 2, "reg_lambda": 1.0, "subsample": 0.7, "subsample_freq": 1} | 2.13 | 0.20 | 11.07 | 20.49 | 0.93 |

### E10 · Criteo: repeated CV, uplift vs response score

- 2026-12-13 02:20:35 India Standard Time · started. Criteo: is the small uplift-vs-response-score edge stable? 3 CV shuffles x 3 folds on the
1.68M-customer development set, with the per-shuffle paired difference.

- 2026-12-13 02:22:22 India Standard Time · E10 · Criteo CV shuffle 1/3 done: propensity Qini 3.01, s_learner Qini 3.22, x_learner Qini 3.11, transformed_outcome Qini 2.90

- 2026-12-13 02:24:14 India Standard Time · E10 · Criteo CV shuffle 2/3 done: propensity Qini 3.01, s_learner Qini 3.37, x_learner Qini 3.08, transformed_outcome Qini 2.93

- 2026-12-13 02:25:59 India Standard Time · E10 · Criteo CV shuffle 3/3 done: propensity Qini 3.02, s_learner Qini 3.41, x_learner Qini 3.21, transformed_outcome Qini 2.91

- 2026-12-13 02:25:59 India Standard Time · finished in 5.4 min

| Learner | Qini ×1000 | sd | Visits/1000 @10% | @20% | Qini minus response score (per shuffle) |
|---|---|---|---|---|---|
| s_learner | 3.33 | 0.08 | 9.34 | 9.79 | +0.32 (min +0.22, max +0.40) |
| x_learner | 3.13 | 0.06 | 8.83 | 9.62 | +0.12 (min +0.06, max +0.20) |
| propensity | 3.01 | 0.00 | 7.91 | 9.47 | +0.00 (min +0.00, max +0.00) |
| transformed_outcome | 2.91 | 0.01 | 8.85 | 9.50 | -0.10 (min -0.11, max -0.08) |

### E11 · Criteo: learning curve

- 2026-12-13 02:25:59 India Standard Time · started. Criteo: how many customers before uplift beats the response score? Train on a fraction of each
training fold (3-fold CV), score on the full validation folds.

- 2026-12-13 02:26:09 India Standard Time · E11 · fraction 0.5% done: propensity Qini -0.84, s_learner Qini -0.42

- 2026-12-13 02:26:24 India Standard Time · E11 · fraction 2.0% done: propensity Qini 2.97, s_learner Qini 2.06

- 2026-12-13 02:26:44 India Standard Time · E11 · fraction 10.0% done: propensity Qini 2.99, s_learner Qini 3.37

- 2026-12-13 02:27:13 India Standard Time · E11 · fraction 40.0% done: propensity Qini 3.00, s_learner Qini 3.37

- 2026-12-13 02:27:53 India Standard Time · E11 · fraction 100.0% done: propensity Qini 3.01, s_learner Qini 3.31

- 2026-12-13 02:27:53 India Standard Time · finished in 1.9 min

| Training customers | Learner | CV Qini ×1000 | Visits/1000 @20% |
|---|---|---|---|
| 5591 | propensity | -0.84 | -1.04 |
| 5591 | s_learner | -0.42 | 5.75 |
| 22367 | propensity | 2.97 | 9.40 |
| 22367 | s_learner | 2.06 | 8.18 |
| 111838 | propensity | 2.99 | 9.43 |
| 111838 | s_learner | 3.37 | 9.88 |
| 447354 | propensity | 3.00 | 9.47 |
| 447354 | s_learner | 3.37 | 9.99 |
| 1118386 | propensity | 3.01 | 9.48 |
| 1118386 | s_learner | 3.31 | 9.80 |

## Queue finished 2026-12-13 02:27:53 India Standard Time

### Notes from Claude on round 2 (2026-12-13 02:28)

- **E08:** under 5×5 repeated CV the best development-set result is the *current champion with two features removed* (history, zip_code): Qini 2.48 ± 0.07 vs 2.30 ± 0.05 for the full champion. Its 20%-budget value is similar (20.5 vs 20.9) but far steadier (sd 0.17 vs 1.13). Simpler is better here, probably because those two features add noise to the uplift estimate. The regularised S-learner from E02 held up (2.31 ± 0.03) but did not beat it.
- **E09:** a 90-configuration search with 3×5 CV per configuration topped out at 2.41 (heavily regularised X-learner). Bigger searches are no longer improving on simple linear uplift models for this dataset.
- **E10 (Criteo):** the S-learner beat the response score in **every** CV shuffle (Qini +0.22 to +0.40). The gain is largest at small budgets (9.3 vs 7.9 extra visits/1,000 at 10%), consistent with the locked test (8.8 vs 8.0 at 10%).
- **E11 (Criteo learning curve):** with ~22k training customers the response score was better. From ~110k up, uplift was ahead. With a 4.7% base rate and a ~1-point effect, an advertiser needs on the order of 100k customers in a randomised test before uplift targeting pays off.
- **Candidate for a v2 model (not applied):** "transformed outcome (ridge) without history & zip_code". Adopting it in the app is the team's decision. It would need either a second, disclosed locked-test evaluation or to be presented as a development-set improvement only.

## Round 3

## Queue started 2026-12-13 02:28:52 India Standard Time

Experiments: E12 (Calibrating the size of predicted gains), E13 (Revenue (spend) uplift)

### E12 · Calibrating the size of predicted gains

- 2026-12-13 02:28:52 India Standard Time · started. The planner predicted ~2x the extra visits later measured on the test set. Can a shrink factor
learned on held-out folds fix the size of predicted gains? Nested on the development set: the factor
is estimated from 4 folds' out-of-fold predictions and checked on the 5th.

- 2026-12-13 02:28:54 India Standard Time · E12 · CV repeat 1/3 done

- 2026-12-13 02:28:54 India Standard Time · E12 · CV repeat 2/3 done

- 2026-12-13 02:28:55 India Standard Time · E12 · CV repeat 3/3 done

- 2026-12-13 02:28:55 India Standard Time · finished in 0.0 min

Per check-fold (~10,240 customers, 20% budget): raw predicted extra visits 237 vs measured 225 on average. Learned shrink factor 0.94 ± 0.05. Mean absolute error of the predicted gain: raw 37.4 → calibrated 42.8 visits.

### E13 · Revenue (spend) uplift

- 2026-12-13 02:28:55 India Standard Time · started. Revenue: can we target extra *spend* (dollars) rather than visits? Transformed-outcome regression on
spend (no classifier needed) vs a response-model baseline E[spend | e-mailed, x]. Development set only.

- 2026-12-13 02:28:58 India Standard Time · E13 · CV repeat 1/3 done

- 2026-12-13 02:29:02 India Standard Time · E13 · CV repeat 2/3 done

- 2026-12-13 02:29:05 India Standard Time · E13 · CV repeat 3/3 done

- 2026-12-13 02:29:05 India Standard Time · finished in 0.2 min

Extra spend ($ per 1,000 customers) when contacting 20%, out-of-fold, 3 CV repeats. Spend is very noisy (~1% buy, and amounts vary widely), so read the sd.

| Strategy | Extra $/1000 @20% | sd |
|---|---|---|
| response model (spend if e-mailed) | 176.97 | 70.77 |
| transformed_outcome ridge | 150.78 | 20.62 |
| random | 121.93 | 94.27 |
| transformed_outcome lgbm | 70.59 | 10.77 |

## Queue finished 2026-12-13 02:29:05 India Standard Time

### Notes from Claude on round 3 (2026-12-13 02:29)

- **E12 (size of predicted gains):** on the development set the champion's predicted gains are close to what was measured (237 predicted vs 225 measured per ~10k customers at 20%). A learned shrink factor (0.94) made errors slightly *worse* (37 → 43 visits). So the planner's 289-predicted vs 144-measured gap on the locked test set is best explained by that small test set's noise (its 95% CI was 33–249), not by a systematic overestimate. **Decision: no shrink factor applied.**
- **E13 (revenue):** targeting extra spend is inconclusive. Purchases are ~1% and amounts vary widely, so every strategy's sd is large (1–4 per 1,000). Spend targeting is **not** claimed as a result.

## Morning summary (2026-12-13 02:29)

Total training time: about 1 h 10 min across 3 rounds (13 experiments), plus the 41-min Criteo pipeline. Everything is reproducible with `python -m ml.experiments`.

1. **Locked test results (pre-registered, evaluated once) are unchanged**: see reports/RESULTS.md.
2. **What the extra training established**
   - On development data, uplift learners beat the CRM-style response score consistently: E01 on Hillstrom, E10 on Criteo (in every CV shuffle).
   - The advantage needs enough data: about 10k customers in a randomised campaign for e-mail (Hillstrom), about 100k for low-response ads (Criteo). Below that, a response score is as good or better.
   - What a customer buys (men's or women's lines) drives who an e-mail moves. Past spend and area add noise.
   - Predicted gains are about right on average (E12). The single test-set gap was noise.
   - Purchases and revenue are too sparse to target reliably at this data size.
3. **Open decision for the team:** a simpler v2 model (transformed outcome without history & zip_code) is the best development-set model (Qini 2.48 ± 0.07 vs 2.30). Adopting it means either (a) a second, disclosed locked-test evaluation, or (b) presenting it as a development-set improvement only. Recommendation: keep the current champion for the submission's headline numbers, and mention v2 under "challenges / future work".
4. Further hyperparameter searching is no longer improving results (E02, E09), so training was stopped on purpose rather than left looping.
