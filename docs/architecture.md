# Incremental — ML Research & Architecture Proposal

**Status:** Approved design (implemented; deviations noted in section 4) · **Team:** acoustic brainrots · **Event:** SVC Buildathon 2026 (48 h) · **Problem statement:** PS02
**Working name:** "Incremental" (check for trademark clashes before submission)

Legend: **[O]** official requirement · **[D]** design decision · **[M]** measured in the feasibility check (quick, untuned; not final results)

---

## 0. One-paragraph summary

A web app where a small business loads its customer list and past campaign results, and gets back **which customers to contact, with which message, under a fixed budget** — ranked by *incremental* effect (uplift) rather than by "likely to buy anyway". Every recommendation is benchmarked against random targeting and CRM-style propensity scoring on a **locked, held-out slice of a real randomised trial**, with confidence intervals. The product picks whichever strategy actually generates the most extra responses on held-out data, explains each recommendation, and requires human approval before a target list is exported.

---

## 1. Product requirements

### 1.1 Personas (fictional)
| Persona | Context | Need |
|---|---|---|
| **Owner of a small online apparel store** | ~60k past customers, sends 2 email types (men's / women's), small budget, no analyst | "Who should get which email, and is it worth it?" |
| **Marketing analyst at an agency** | Runs campaigns for several SMEs; must justify spend to clients | Defensible numbers: extra conversions vs status quo, with uncertainty |

### 1.2 Functional requirements
| ID | Requirement | Priority |
|---|---|---|
| F1 | Load a dataset (preloaded Hillstrom demo, or CSV upload) with schema validation and PII-column rejection | Must |
| F2 | Data profile: rows, arms, outcome rates, randomisation balance check, average effect per arm with CI | Must |
| F3 | Train baselines + uplift learners; evaluate on a locked test set | Must |
| F4 | Model leaderboard: Qini/AUUC, uplift@k, policy value, with bootstrap CIs; auto-select best by validation (not test) | Must |
| F5 | Campaign planner ("Budget Slider"): budget (contacts or ₹), cost per contact, value per response → recommended action per customer (no contact / message A / message B) | Must |
| F6 | Strategy comparison at the chosen budget: contact-everyone vs random vs propensity vs uplift (measured on held-out data) | Must |
| F7 | Customer groups: persuadables / sure things / lost causes / sleeping dogs | Must |
| F8 | Per-customer explanation (top drivers of predicted uplift) + segment-level rules | Must |
| F9 | Human approval → export target list CSV; audit log entry | Must |
| F10 | "Predicted vs actual" panel (Wind Tunnel): predicted incremental responses for the plan vs IPW estimate on held-out data, with CI | Should |
| F11 | Criteo benchmark page (scale + generalisation; propensity ≈ uplift reported honestly) | Should |
| F12 | Upload new campaign results → retrain → champion/challenger promotion | Could |
| F13 | Plain-language summary of a plan via a free/local LLM (optional, off by default) | Could |

### 1.3 Non-functional requirements
| Area | Target |
|---|---|
| Hardware | Any laptop, CPU only, ≤ 4 GB RAM for app; Criteo training offline ≤ 8 GB |
| Speed | Score 64k customers < 3 s; full Hillstrom training suite < 3 min; page interactions < 1 s |
| Cost | ₹0 — open-source only; no paid API, no cloud required |
| Offline | Demo works without internet (datasets & models cached locally) |
| Reproducibility | Fixed seeds, pinned dependencies, one command per stage, evaluation results saved as JSON |
| Security | No secrets in git (**[O]** `.env.example`), API key for write endpoints, upload size/type limits, no PII required |
| Honesty | Every number on screen traceable to a saved evaluation artefact; synthetic data (if any) labelled |

---

## 2. ML research strategy

### 2.1 Problem formulation
- Units: customers *i* with pre-campaign features **x**ᵢ, randomly assigned treatment *T* ∈ {0 = no email, 1 = men's, 2 = women's} (Hillstrom) or {0,1} (Criteo), outcome *Y* (visit; secondary: conversion, spend).
- Target quantity: **conditional average treatment effect** τₖ(x) = E[Y | T=k, x] − E[Y | T=0, x] for each arm *k*.
- Decision: policy π(x) ∈ {0,1,2} maximising expected incremental value Σ [τ_π(x)·value − cost·1(π≠0)] subject to a contact budget.
- Why ML is necessary: τ(x) is never observed for an individual (each customer gets one arm), so it must be **estimated** from randomised groups; rules cannot produce it and an LLM has no access to it.

### 2.2 Datasets
| | Hillstrom (primary, explainable demo) | Criteo v2.1 (secondary, scale benchmark) |
|---|---|---|
| Source | minethatdata.com CSV (link in HANDOFF) | huggingface.co/datasets/criteo/criteo-uplift (official link dead) |
| Licence | Not stated → attribute, disclose | CC BY-NC-SA 4.0, cite Diemert et al. 2018 |
| Size | 64,000 × 12 **[M]** | 13,979,592 rows; we use a seeded random 15 % sample (~2.1 M) **[M]** |
| Features used | recency, history, mens, womens, zip_code, newbie, channel | f0–f11 |
| **Excluded (leakage / redundancy)** | visit, conversion, spend (outcomes); history_segment (binned copy of history) | visit, conversion (outcomes); **exposure** (post-treatment) |
| Treatment | segment → {0,1,2} | treatment {0,1} (85 % treated) |
| Known limits | 2008 US retailer, 2-week window, conversion ~1 % (sparse) | anonymised features (no business explanation), ad context not email |

### 2.3 Preprocessing & feature engineering
- Schema + type validation (pandera-style checks in plain pandas), drop exact duplicates count report, no imputation needed (0 missing **[M]**).
- One-hot: zip_code, channel. Numeric: recency, log1p(history). Binary flags as-is. No target encoding (leakage risk, little gain).
- Light, interpretable engineered features only if CV shows gain: `history_per_recency`, `both_categories = mens & womens`.
- Criteo: features used as-is (already dense floats); standardised for linear learners.
- All transforms fitted on training folds only (sklearn `Pipeline`/`ColumnTransformer`).

### 2.4 Models (all fitted per outcome; multi-arm handled per arm vs control)
| ID | Model | Role | Why |
|---|---|---|---|
| B0 | Random ranking | Floor | Any model must beat it |
| B1 | Blanket best arm (send everyone the arm with the highest average effect) | Business status quo | What an owner does without a model |
| B2 | **Propensity** P(Y=1 \| treated, x), LightGBM | CRM-style baseline | What CRMs score today; strong on Criteo **[M]** |
| U1 | S-learner (single model with T as feature), LightGBM | Uplift | Simple; tends to shrink effects — known weakness, worth showing |
| U2 | T-learner (separate model per arm), LightGBM & logistic | Uplift | Standard; weak in feasibility (16.5 vs 61.8) **[M]** — tune or drop |
| U3 | Transformed-outcome (IPW) regression, Ridge & LightGBM | Uplift | Best on Hillstrom in feasibility **[M]**; propensities known exactly (RCT) |
| U4 | X-learner | Uplift | Handles unequal arm sizes (Criteo 85/15) |
| U5 | DR-learner (doubly robust pseudo-outcome) | Uplift | Lower variance than U3; still valid because propensity is known |
| (opt) | Causal forest (EconML) | Cross-check only | Only if it installs cleanly; not a hard dependency |

Implementation **[D]**: U1–U5 written in-house on top of scikit-learn + LightGBM (each ~30–60 lines, fully explainable to the jury, no dependency on unmaintained uplift libraries). Metrics cross-checked against a hand-computed toy example in unit tests.

### 2.5 Validation protocol (leakage-proof)
1. **Locked test set**: 20 % of each dataset, stratified by arm × outcome, seed fixed, written to disk once, hash recorded. Touched **only** by the final evaluation script.
2. **Development set** (80 %): 5-fold stratified CV for model selection and tuning; out-of-fold predictions used for all selection metrics.
3. Hyperparameters: small random search (≤ 20 configs per learner, CV Qini as objective). No tuning on test.
4. Final models refit on the full dev set; evaluated once on test; results saved to `reports/*.json`.
5. Uncertainty: 1,000× bootstrap of the test set for every metric; **paired** bootstrap for "model A − model B" differences.
6. Leakage guards (automated tests): outcome & post-treatment columns can never enter the feature list; test indices disjoint from training indices; preprocessing fitted inside CV.
7. Sanity checks: randomisation balance table; placebo test (shuffle T → Qini ≈ 0).

### 2.6 Evaluation metrics
| Metric | What it answers |
|---|---|
| **Qini coefficient / AUUC** (normalised) | Does the ranking put high-effect customers first? |
| **Uplift@k** (k = 10/20/30 %) | Extra response rate among the targeted top-k |
| **Policy value (IPW)** on test: V(π) = mean[ Y·1(T=π(x)) / P(T) ] | Expected responses per customer if we followed the policy — unbiased because P(T) is known |
| **Incremental responses & cost per extra response** at budget | The business number on the Budget Slider |
| **Uplift calibration** (predicted vs observed uplift by decile) | Are the predicted effect sizes trustworthy, not just the ranking? |
| Propensity baseline: ROC-AUC, PR-AUC | Shows a "good" response model ≠ good targeting |

### 2.7 Explainability
- **Global:** permutation importance measured on CV Qini (which features drive *uplift*, not response).
- **Segments:** shallow decision tree (depth ≤ 3) fitted to predicted uplift → human-readable rules ("past women's buyers, web channel: +7 pts from women's email"); fidelity R² reported.
- **Per customer:** SHAP values of a LightGBM surrogate fitted to the chosen model's uplift scores (fidelity reported); for linear U3 use exact coefficient × feature contributions.
- Customer groups (F7) from predicted uplift and predicted baseline response, thresholds shown in the UI.

### 2.8 Inference
- Batch: load champion model + preprocessing pipeline (joblib), score all customers, return τ̂ per arm, recommended action, group, CI (from bootstrap ensemble of 20 refits — **[D]** cheap at this size).
- Single customer: same path, plus explanation.

### 2.9 Retraining (F12, "Could")
New campaign file with a random holdout → validated → appended → retrain with same protocol → **challenger promoted only if its policy value on its own holdout beats the champion's with a positive paired-bootstrap lower bound.** Every model version stored with metrics and data hash.

### 2.10 Known limitations (to be stated in the docs)
- Public RCTs validate the **method**; effectiveness for a specific SME requires its own randomised holdout.
- Hillstrom is 2008 US retail; Criteo is advertising with anonymised features.
- Conversion is too sparse on Hillstrom for reliable ranking **[M]**; visit is the primary outcome.
- On Criteo, propensity performs about as well as uplift **[M]** — the product's strategy selector exists precisely for this.

---

## 3. System architecture

**[D] One deployable backend (modular monolith) + one frontend.** No microservices, no agents, no message queue: the data is small, there is one user at a time, and two people have 48 h.

### 3.1 Complete system architecture
```mermaid
flowchart LR
  subgraph Client
    UI[React web app]
  end
  subgraph Backend[FastAPI backend - single process]
    API[REST API layer]
    SVC[Service layer: datasets, training, planning, approval]
    MLP[ml package: features, learners, metrics, policy, explain]
  end
  subgraph Storage[Local storage]
    DB[(SQLite: metadata, runs, plans, audit)]
    FS[(Files: raw and processed data, model artefacts, reports JSON)]
  end
  CLI[Offline CLI: download, train, evaluate] --> MLP
  UI -- HTTPS JSON --> API
  API --> SVC --> MLP
  SVC --> DB
  MLP --> FS
  SVC --> FS
  LLM[Optional local LLM - off by default] -.-> SVC
```

### 3.2 End-to-end application workflow
```mermaid
flowchart TD
  A[Load dataset] --> B[Validate schema and reject PII columns]
  B --> C[Profile: arms, rates, balance, average effects with CI]
  C --> D[Train baselines and uplift learners with CV]
  D --> E[Select champion by CV metric]
  E --> F[Evaluate once on locked test set]
  F --> G[Plan campaign: budget, cost, value]
  G --> H[Recommendations per customer and strategy comparison]
  H --> I[Inspect explanations and customer groups]
  I --> J{Human approves?}
  J -- No --> G
  J -- Yes --> K[Export target list and write audit log]
```

### 3.3 Machine learning pipeline
```mermaid
flowchart LR
  R[Raw CSV] --> S[Locked split: 80 dev / 20 test, hash saved]
  S --> DV[Dev set]
  S --> TS[Test set - final eval only]
  DV --> CV[5-fold stratified CV]
  CV --> PP[Preprocessing fitted per fold]
  PP --> L[Baselines B0-B2 and learners U1-U5]
  L --> HP[Random search on CV Qini]
  HP --> SEL[Champion selection]
  SEL --> FIT[Refit on full dev set plus bootstrap ensemble]
  FIT --> EV[Single evaluation on test: Qini, uplift at k, policy value, calibration, bootstrap CI]
  TS --> EV
  EV --> REP[reports JSON and model registry]
```

### 3.4 Data processing pipeline
```mermaid
flowchart LR
  SRC1[Hillstrom CSV - minethatdata] --> DL[download script with checksum]
  SRC2[Criteo gz - Hugging Face] --> DL
  DL --> SMP[Criteo: seeded random 15 percent sample]
  DL --> VAL[Schema and type validation]
  SMP --> VAL
  VAL --> LEAK[Drop outcomes and post-treatment columns from features]
  LEAK --> ENC[Encode treatment arms]
  ENC --> PQ[Processed Parquet files]
  PQ --> MLPIPE[ML pipeline]
```

### 3.5 User interaction workflow
```mermaid
sequenceDiagram
  actor U as Owner or analyst
  participant UI as Web app
  participant API as FastAPI
  participant ML as ml package
  U->>UI: Open demo dataset
  UI->>API: GET dataset profile
  API-->>UI: Arms, rates, effects with CI
  U->>UI: Set budget, cost, value
  UI->>API: POST campaign plan
  API->>ML: Score customers with champion model
  ML-->>API: Uplift per arm, action, group, CI
  API-->>UI: Plan and strategy comparison
  U->>UI: Open a customer
  UI->>API: GET explanation
  API-->>UI: Top drivers and segment rule
  U->>UI: Approve plan
  UI->>API: POST approve
  API-->>UI: Export link and audit entry
```

### 3.6 Model feedback and retraining workflow
```mermaid
flowchart TD
  A[Approved campaign sent by business with random holdout] --> B[Upload results CSV]
  B --> C[Validate: treatment, outcome, holdout present]
  C --> D[Append to training data with version hash]
  D --> E[Retrain challenger with same protocol]
  E --> F[Paired bootstrap: challenger vs champion policy value]
  F --> G{Lower bound above 0?}
  G -- Yes --> H[Promote challenger to champion]
  G -- No --> I[Keep champion, log result]
  H --> J[Registry and audit log updated]
  I --> J
```

### 3.7 Database entity relationships
```mermaid
erDiagram
  DATASET ||--o{ MODEL_RUN : trains
  MODEL_RUN ||--o{ METRIC : has
  MODEL_RUN ||--o{ CAMPAIGN_PLAN : scores
  CAMPAIGN_PLAN ||--o{ RECOMMENDATION : contains
  CAMPAIGN_PLAN ||--o| APPROVAL : receives
  DATASET {
    int id PK
    string name
    string source
    string licence
    string file_path
    string sha256
    int n_rows
    string arms_json
    datetime created_at
  }
  MODEL_RUN {
    int id PK
    int dataset_id FK
    string learner
    string outcome
    string params_json
    string artefact_path
    string status
    bool is_champion
    datetime created_at
  }
  METRIC {
    int id PK
    int model_run_id FK
    string split
    string name
    float value
    float ci_low
    float ci_high
  }
  CAMPAIGN_PLAN {
    int id PK
    int model_run_id FK
    int budget_contacts
    float cost_per_contact
    float value_per_response
    float predicted_incremental
    float predicted_ci_low
    float predicted_ci_high
    datetime created_at
  }
  RECOMMENDATION {
    int id PK
    int plan_id FK
    string customer_ref
    string action
    float uplift
    float uplift_ci_low
    float uplift_ci_high
    string customer_group
    int rank
  }
  APPROVAL {
    int id PK
    int plan_id FK
    string approved_by
    datetime approved_at
    string export_path
  }
```
Plus an `AUDIT_LOG` table (id, timestamp, action, entity, detail) — omitted from the diagram for clarity. Customer feature rows live in Parquet files, not the DB **[D]** (64k–2M rows; faster and simpler).

### 3.8 How information moves
1. **Offline (CLI):** download → validate → split/lock → train/evaluate → artefacts (`models/`) + metrics (`reports/`) + registry rows (SQLite). Criteo is trained here only (too heavy for a request).
2. **Online (API):** the UI never touches files; it calls the API. The service layer loads the champion artefact once (cached), scores on request, writes plans/recommendations/approvals to SQLite.
3. **Training from the UI** (Hillstrom only, seconds): FastAPI `BackgroundTasks`; UI polls run status.
4. **Separation:** `ml/` has no web code; `backend/` has no modelling code beyond calling `ml/`; `frontend/` only renders API data.

---

## 4. API specification (as implemented; interactive docs at `http://localhost:8000/docs`)
| Method & path | Purpose | Auth |
|---|---|---|
| GET `/api/health` | Liveness | — |
| GET `/api/datasets` | Datasets, licences, trained outcomes | — |
| GET `/api/datasets/{dataset}/profile` | Arm sizes, response rates, average effects with 95% CI, randomisation balance | — |
| GET `/api/models/{dataset}/evaluation` | Locked-test report, CV leaderboard, out-of-fold policy values | — |
| GET `/api/models/{dataset}/segments?arm=k` | Segment rules with observed held-out uplift | — |
| POST `/api/uploads?dataset=hillstrom` | Upload a customer CSV (features only; PII columns rejected; ≤ 50 MB) | API key |
| POST `/api/plans` | `{dataset, source: "holdout" or "upload:<id>", budget_fraction, cost_per_contact, value_per_response}` → plan, predicted vs measured, strategy comparison | — |
| GET `/api/plans`, `/api/plans/{id}` | Plan summaries | — |
| GET `/api/plans/{id}/recommendations?page&size&group&contacted` | Paginated recommendations | — |
| GET `/api/plans/{id}/customers/{ref}` | Per-customer uplift per e-mail, interval, SHAP drivers | — |
| POST `/api/plans/{id}/approve` | Human approval (logged) | API key |
| GET `/api/plans/{id}/export` | Target list CSV (only after approval; logged) | — |
| GET `/api/audit` | Audit log | — |

Errors: `{"error": {"code", "message", "details"}}` with 401/404/409/413/422/500.

Added for the full Problem Statement 02 scope (v1.1):

| Method & path | Purpose | Auth |
|---|---|---|
| GET `/api/config` | Demo mode, uploads on/off, AI model status | — |
| GET `/api/dashboard` | Lead funnel, tiers, follow-ups, plans, campaigns, model quality, activity | — |
| GET `/api/leads/meta`, `/api/leads` | Lead list with AI scores (response chance, uplift, tier), filters, sort, paging | — |
| GET / PATCH `/api/leads/{ref}` | Lead detail (scores per e-mail, SHAP drivers, timeline) / update status, owner, note, follow-up, contact | — |
| POST `/api/leads/bulk` | Bulk status / contact / follow-up updates | — |
| POST `/api/plans/{id}/pipeline` | After approval: mark targets as e-mailed and schedule follow-ups | — |
| GET `/api/follow-ups?when=due\|upcoming` | Follow-up queue with next best action | — |
| POST `/api/follow-ups/{ref}/draft`, `/done` | Draft a follow-up message; record sent / responded / stop | — |
| GET `/api/studio/audiences` | Audiences with predicted and measured (held-out) effect of each e-mail | — |
| POST `/api/studio/content`, `/api/studio/social-plan` | Content assistant; social media calendar | — |
| GET / DELETE `/api/studio/drafts` | Saved drafts | — |
| POST / GET / DELETE `/api/campaigns` | AI campaign generator (uplift plan + brief + copy) | — |

Lead, follow-up and content edits are internal workspace changes and need no key; approvals, exports and uploads do.
In demo mode (`INCREMENTAL_DEMO_MODE=1`) uploads are refused (403), approvals need no key and only the newest plans are kept.
Text generation (`backend/app/genai.py`) calls any OpenAI-compatible endpoint when configured and falls back to labelled templates;
prompts contain the user's inputs and audience-level figures only.

Changes from the original proposal: model training runs from the CLI only (the locked test set must be evaluated once, so the UI cannot retrain); retraining from uploaded results (F12) and the optional LLM summary (F13) were not built.

## 5. Authentication, privacy, security
- **[D]** Single-tenant local app: read endpoints open on localhost; write endpoints require `X-API-Key` from `.env` (`.env.example` committed **[O]**). Justification: a full user system adds hours and no ML value; stated as a limitation.
- Uploads: CSV only, size limit, columns matching e-mail/phone/name patterns rejected; data stays on the machine.
- Demo uses only public, anonymised data; no fabricated customer names (customer refs are row IDs).
- Human approval required before any export; app never sends messages itself (DND/WhatsApp/consent obligations noted in docs).
- Optional LLM receives only aggregate plan numbers, never customer rows.
- Dependency pinning; `pip-audit` run before submission.

---

## 6. Technology selection (all free, CPU-only)
| Layer | Choice | Why | Alternative rejected |
|---|---|---|---|
| Language | Python 3.12–3.14 (tested on 3.14 on the user's laptop **[M]**) | Whole ML ecosystem | — |
| Data | pandas, NumPy, PyArrow (Parquet) | Standard, fast enough | Polars (team familiarity) |
| ML | scikit-learn 1.10, LightGBM 4.7 **[M installs]** | Tabular state of the art on CPU; trains in seconds | XGBoost (equivalent), deep nets (no benefit on 12 features) |
| Uplift | In-house learners + metrics | Transparent, testable; uplift libraries are less maintained / heavy | scikit-uplift, CausalML as hard deps |
| Explainability | SHAP 0.54 **[M installs]** | Per-customer drivers | LIME (less stable) |
| Stats | SciPy | Bootstrap, tests | — |
| Backend | FastAPI + Uvicorn, Pydantic, SQLAlchemy 2 + SQLite | Typed, auto OpenAPI docs, zero DB setup | Django (heavier), Postgres (setup cost) |
| Frontend | React + TypeScript (Vite), Tailwind CSS, Recharts | Polished, responsive, good chart support | Streamlit (fast but looks like a student project) — **fallback if neither teammate knows React** |
| Testing | pytest, FastAPI TestClient, Playwright (1–2 smoke e2e) | Free, standard | — |
| Optional LLM | Ollama with a small local model | Free, offline, no key | Paid APIs (excluded) |
| Deploy | Local: two commands; optional free Hugging Face Spaces / Render free tier | ₹0, demo runs offline | Paid cloud |
| Env | `venv` + pinned `requirements.txt` **[O dependency file]**, `package.json` | No extra installer needed | Docker (not installed on this machine) |

**External services / keys needed: none.** Internet needed only for the one-time dataset download.

---

## 7. Repository layout (to create after approval — a NEW standalone git repo)
```
incremental/
  ml/            features.py learners.py metrics.py policy.py explain.py split.py cli.py
  backend/       app/main.py api/ services/ db/ schemas/
  frontend/      src/pages src/components src/api
  scripts/       download_data.py
  data/          (gitignored) raw/ processed/ splits/
  models/        (gitignored) artefacts
  reports/       evaluation JSON + figures (committed)
  tests/         test_metrics.py test_leakage.py test_api.py e2e/
  docs/          architecture.md datasheets.md model_card.md
  README.md requirements.txt .env.example LICENSE
```

---

## 8. Testing strategy & acceptance criteria
| Feature | Test type | Acceptance criterion |
|---|---|---|
| Metrics | Unit | Qini/AUUC/policy value match hand-computed toy cases exactly |
| Leakage guard | Unit | Test fails if any outcome/post-treatment column reaches features; split indices disjoint |
| Placebo | Model test | Shuffled-treatment Qini CI includes 0 |
| Data validation | Unit | Bad schema → 422 with column names; PII columns rejected |
| Learners | Model test | Every learner beats random on CV Qini, or is reported as failing |
| Champion | Model test | Selected on CV only; test evaluated once (script asserts) |
| Planner | Integration | Plan respects budget exactly; strategy comparison sums reconcile |
| API | API tests | All endpoints: happy path + 404/409/422 |
| E2E | Playwright | Load demo → plan → approve → export succeeds |
| Performance | Benchmark | 64k scoring < 3 s on the dev laptop |
| Security | Checks | No secrets in git; write endpoints reject missing key; upload limits enforced |

---

## 9. Flagship demo (≈ 3 min, all numbers from saved evaluation artefacts)
1. "Here's a real retailer's randomised email test — 64,000 customers." Profile shows both emails work on average.
2. Budget Slider at 20 %: contact-everyone vs random vs propensity vs Incremental → measured extra visits on customers the model never saw, with CIs.
3. "Which message for whom": past women's buyers vs others — women's email effect differs ~7× **[M]**; the app sends each customer the message that moves *them*.
4. Sleeping dogs & lost causes: budget not wasted.
5. Wind Tunnel: predicted incremental visits for the plan vs held-out actual, with CI.
6. Honesty slide: Criteo — propensity ≈ uplift, so the selector would pick either; that's the point of measuring.
7. Approve → export; audit log.

---

## 10. 48-hour build plan (two people)
| Hours | ML track (Person A) | Product track (Person B) |
|---|---|---|
| 0–3 | Repo, env, download + split + leakage tests | Repo scaffolding, FastAPI skeleton, React shell, API contract (stub JSON) |
| 3–12 | Baselines, U1–U3, metrics + unit tests, CV | Dataset/profile endpoints, DB models, UI: dataset + profile pages against stubs |
| 12–20 | U4–U5, tuning, champion selection, locked test eval, bootstrap CIs | Planner + leaderboard UI with stub data, charts |
| 20–26 | Policy/planner logic, explanations, segments | Wire real endpoints, recommendations table, customer drawer |
| 26–32 | Criteo offline run, calibration, Wind Tunnel numbers | Approval/export, audit log, error states |
| 32–38 | Model tests, placebo, performance | API tests, Playwright smoke, responsive polish |
| 38–44 | Model card, datasheets, results tables | README, screenshots, documentation DOCX/PDF |
| 44–48 | Demo rehearsal, buffer, submission | Demo rehearsal, buffer, submission |

**Cut order if behind:** F13 → F12 → F11 → U4/U5 (keep U1–U3) → Wind Tunnel panel. F1–F9 are never cut.

---

## 11. Risks
| Risk | Mitigation |
|---|---|
| Tuned uplift no better than propensity on Hillstrom test | Report it; selector picks the measured winner; "which message" story still holds |
| Frontend overrun | Stub-first contract; Streamlit fallback decided at hour 0 |
| Python 3.14 package issue on teammate's laptop | Pinned requirements; 3.12 also supported |
| Criteo download/RAM | Offline only, sample cached, optional feature |
| Licence ambiguity (Hillstrom) | Attribute, disclose, no commercial claim |
