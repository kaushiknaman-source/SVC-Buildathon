# Incremental: market to the customers your message actually moves

**SVC Buildathon 2026 · Problem Statement 02 (AI-Powered Business Growth & Marketing Automation) · Team: acoustic brainrots**

Most marketing tools score *who is likely to buy*. Many of those people would buy anyway. Incremental estimates
**how much each message changes each customer's behaviour** (the *uplift*). It then plans a campaign under a budget:
**who to contact and which message to send**. Every strategy is compared, with confidence intervals, on a locked
slice of a **real randomised experiment** that the models never saw.

- **ML core:** five uplift learners (S-, T-, X-, DR-learner, transformed outcome), written from scratch on scikit-learn and LightGBM, compared against three baselines (random, best average e-mail, CRM-style response score).
- **Honest evaluation:** a hash-locked 20% test set evaluated once, 5-fold CV for selection, bootstrap CIs, IPW policy values, a placebo test and leakage tests.
- **Product:** a React web app with a budget planner, strategy comparison, customer groups, per-customer SHAP explanations, segment rules checked against held-out outcomes, and human approval before export.

## Results (summary; full tables in [reports/RESULTS.md](reports/RESULTS.md))

Hillstrom e-mail experiment (64,000 customers, 3 random groups, outcome = website visit):

- **Which e-mail works for whom:** the uplift models rank customers for the *women's e-mail* well on the locked test set, with test Qini (×1000) of about 5.0–5.9 and 95% CIs entirely above 0. Random scores 0.8 [−1.4, 2.8] and the CRM response score 3.9 [2.1, 5.8]. Segment rules show the women's e-mail adds about +7 to +8 pts of visits for past women's-item buyers and about 0 to +2 pts for others, measured on held-out customers.
- **The men's e-mail works about equally for everyone.** No model ranks better than random for it, and the app says so.
- **Campaign value at a budget:** at a 10% budget the uplift learners gave more extra visits on the test set than every baseline. At 20–30% the test set showed **no significant difference** between strategies (intervals overlap; the paired difference vs. the CRM score at 20% is −4.9 [−12.3, 1.7] per 1,000). On the 4× larger out-of-fold development set, the uplift learners came out ahead at every budget. That estimate is secondary evidence and slightly optimistic. We report both, not just the favourable one.
Criteo uplift benchmark (real ad experiment; seeded 15% random sample = 2.1M customers; locked test set of 419,395):

- **Targeting pays off strongly.** At a 20% contact budget the uplift champion (S-learner) captured 9.9 [8.7, 11.3] extra visits per 1,000 customers, against 2.0 [1.2, 2.8] for random targeting (paired difference +8.0 [6.8, 9.2]). Contacting *everyone* yields 10.2, so the best-ranked fifth of customers delivers about 97% of the effect for 20% of the cost.
- **Against the CRM-style response score the edge is small and not significant:** +0.4 [−0.3, 1.1] per 1,000 at 20%. On this data the customers likely to visit are also the ones the ad moves. The app's strategy comparison exists precisely to measure this, not to assume it.

## Quick start (Windows PowerShell; macOS/Linux: use `source .venv/bin/activate`)

Requirements: Python 3.12+ (tested on 3.14), Node 20+ (tested on 26). No GPU, no paid services, no API keys from third parties.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then set INCREMENTAL_API_KEY to a long random string

python -m ml.cli all --dataset hillstrom   # download, split, CV, locked test evaluation, ensemble (~5 min)
python -m ml.results_md                    # regenerate reports/RESULTS.md

uvicorn backend.app.main:app --port 8000   # API + docs at http://localhost:8000/docs
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173
```

Optional, the larger benchmark: `python -m ml.cli all --dataset criteo` streams the 297 MB file once and keeps a seeded 15% random sample. It needs about 4 GB of RAM and roughly 30–60 minutes.

## Tests

```powershell
python -m pytest -q
```

- Metrics are checked against hand-computed cases.
- Leakage guards: outcome and post-treatment columns can never become features.
- Learners must recover an effect planted in a small synthetic test dataset (test-only data, never used as evidence).
- A placebo test with shuffled treatment must find no signal.
- API tests cover the full plan → approve → export flow, PII-column rejection, auth and validation errors.

## How it works

| Stage | Where |
|---|---|
| Download & validation (Criteo: streamed + random sample, because the file is sorted by treatment) | `ml/data.py` |
| Hash-locked 80/20 split | `ml/split.py` |
| Leakage-guarded preprocessing | `ml/features.py` |
| Baselines and uplift learners | `ml/learners.py` |
| Qini, uplift@k, IPW policy value, calibration, bootstrap | `ml/metrics.py` |
| CV selection, one-time test evaluation, bootstrap ensemble | `ml/train.py` |
| Budget/value-aware planning, customer groups | `ml/planner.py` |
| SHAP surrogate explanations, segment rules | `ml/explain.py` |
| FastAPI backend, SQLite (plans, approvals, audit log) | `backend/app/` |
| React + TypeScript + Tailwind + Recharts UI | `frontend/src/` |

Architecture, diagrams and design decisions: [docs/architecture.md](docs/architecture.md). Datasets: [docs/datasheets.md](docs/datasheets.md).
Submission document (12 sections, with screenshots): [docs/submission/Incremental_acoustic_brainrots.pdf](docs/submission/Incremental_acoustic_brainrots.pdf).

## Data and licences

| Dataset | Source | Licence |
|---|---|---|
| Hillstrom MineThatData E-Mail Challenge (2008) | <http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv> | **None stated** by the publisher; used with attribution for research and education |
| Criteo Uplift Prediction Dataset v2.1 | <https://huggingface.co/datasets/criteo/criteo-uplift> (the original Criteo AI Lab link no longer resolves) | CC BY-NC-SA 4.0. Diemert et al., *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018 |

Raw data is not committed. `ml.cli download` fetches it. No personal data is used. Uploaded customer lists are rejected if they contain e-mail, phone, name or similar columns.

## Limitations

- Public experiments validate the *method*. For a specific business, effectiveness needs that business's own campaign with a random holdout group.
- Hillstrom is a 2008 US retailer with a 2-week window. Purchases (about 1%) are too rare for reliable ranking, so visits are the primary outcome.
- Effects are a few percentage points. A 12,800-customer test set cannot separate strategies that differ by a few visits per 1,000.
- Per-customer ranges come from 20 bootstrap refits and understate total uncertainty. Explanations come from a surrogate model whose fidelity is shown.
- Single-user local app: write endpoints are protected by one API key, with no multi-user accounts. The app never sends messages itself. Recipients must have opted in (DPDP Act 2023, TRAI rules).

## Team

acoustic brainrots: Naman Kaushik and Krishnaditya Singh. Code licence: MIT (see `LICENSE`). Datasets keep their own licences.
