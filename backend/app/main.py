"""Incremental API (FastAPI). Run from the repo root:  uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import hashlib
import json
import io
import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from scipy import stats
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml import metrics as M
from ml.config import SPECS
from ml.data import load_processed
from ml.learners import BASELINES, UPLIFT_LEARNERS
from ml.planner import PlanInputs, compare_strategies_on_holdout, customer_groups, plan_actions

from . import settings
from .db import Approval, AuditLog, Plan, Recommendation, Upload, get_session, init_db
from .registry import ModelNotTrained, get_bundle, trained_outcomes

log = logging.getLogger("incremental")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()

    def _warm():  # load the demo model in the background so the first request is fast
        try:
            get_bundle("hillstrom", "visit").get_explainer()
        except Exception:  # model not trained yet: endpoints report it with a 409
            pass
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, title="Incremental API", version="1.0.0",
              description="Uplift-based campaign targeting, evaluated on held-out randomised-trial data.")
app.add_middleware(CORSMiddleware, allow_origins=[settings.CORS_ORIGIN], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ errors
class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(status, detail={"code": code, "message": message, "details": details})


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException):
    d = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail), "details": None}
    return JSONResponse(status_code=exc.status_code, content={"error": d})


@app.exception_handler(ModelNotTrained)
async def _not_trained(_: Request, exc: ModelNotTrained):
    return JSONResponse(status_code=409, content={"error": {"code": "model_not_trained", "message": str(exc), "details": None}})


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    rid = uuid.uuid4().hex[:8]
    log.exception("unhandled error %s", rid)
    return JSONResponse(status_code=500, content={"error": {"code": "internal", "message": f"Internal error (ref {rid})", "details": None}})


def require_key(x_api_key: str | None = Header(default=None)):
    if not settings.API_KEY:
        raise ApiError(503, "no_api_key_configured", "Set INCREMENTAL_API_KEY in .env to enable write endpoints")
    if x_api_key != settings.API_KEY:
        raise ApiError(401, "unauthorised", "Missing or invalid X-API-Key header")


def audit(s: Session, action: str, entity: str, detail: dict):
    s.add(AuditLog(action=action, entity=entity, detail=detail))


def _spec(dataset: str):
    if dataset not in SPECS:
        raise ApiError(404, "unknown_dataset", f"Unknown dataset '{dataset}'")
    return SPECS[dataset]


def _outcome(dataset: str, outcome: str | None) -> str:
    spec = _spec(dataset)
    outcome = outcome or spec.primary_outcome
    if outcome not in trained_outcomes(dataset):
        raise ModelNotTrained(f"No trained model for {dataset}/{outcome}")
    return outcome


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/datasets")
def list_datasets():
    out = []
    for name, spec in SPECS.items():
        out.append({"name": name, "licence": spec.licence, "citation": spec.citation, "arms": list(spec.arm_names),
                    "outcomes": list(spec.outcomes), "primary_outcome": spec.primary_outcome,
                    "features": list(spec.features), "trained_outcomes": trained_outcomes(name)})
    return out


@app.get("/api/datasets/{dataset}/profile")
def dataset_profile(dataset: str):
    spec = _spec(dataset)
    try:
        df = load_processed(dataset)
    except FileNotFoundError as e:
        raise ApiError(409, "dataset_not_downloaded", str(e))
    arms = []
    for k, name in enumerate(spec.arm_names):
        sub = df[df.arm == k]
        arms.append({"arm": k, "name": name, "n": int(len(sub)), "rates": {o: float(sub[o].mean()) for o in spec.outcomes}})
    effects = []
    ctrl = df[df.arm == 0]
    for k in range(1, spec.n_arms):
        t = df[df.arm == k]
        for o in spec.outcomes:
            a, b = t[o].to_numpy(float), ctrl[o].to_numpy(float)
            d = a.mean() - b.mean()
            se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
            effects.append({"arm": spec.arm_names[k], "outcome": o, "effect": float(d), "ci": [d - 1.96 * se, d + 1.96 * se],
                            "p_value": float(2 * (1 - stats.norm.cdf(abs(d / se)))) if se > 0 else None})
    num_cols = [c for c in spec.numeric + spec.binary][:8]
    balance = {spec.arm_names[k]: {c: float(df.loc[df.arm == k, c].mean()) for c in num_cols} for k in range(spec.n_arms)}
    return {"dataset": dataset, "n_rows": int(len(df)), "arms": arms, "effects": effects, "balance": balance,
            "licence": spec.licence, "citation": spec.citation}


@app.get("/api/models/{dataset}/evaluation")
def evaluation(dataset: str, outcome: str | None = None):
    outcome = _outcome(dataset, outcome)
    b = get_bundle(dataset, outcome)
    cv = b.cv_report
    leaderboard = [{"learner": k, "cv_qini_x1000": v["cv_qini_x1000"], "config": v["config"],
                    "kind": "baseline" if k in BASELINES else "uplift"} for k, v in cv["best_per_learner"].items()]
    leaderboard.sort(key=lambda r: -r["cv_qini_x1000"])
    from ml.config import REPORTS_DIR
    pol = REPORTS_DIR / f"{dataset}_{outcome}_cv_policy.json"
    cv_policy = json.loads(pol.read_text()) if pol.exists() else None
    return {"test": b.test_report, "cv_leaderboard": leaderboard, "cv_objective": cv["objective"],
            "n_configs_tried": len(cv["all_configs"]), "champion": b.champion_name, "cv_policy": cv_policy}


@app.get("/api/models/{dataset}/segments")
def segments(dataset: str, arm: int = Query(1, ge=1), outcome: str | None = None):
    outcome = _outcome(dataset, outcome)
    b = get_bundle(dataset, outcome)
    if arm >= b.spec.n_arms:
        raise ApiError(422, "bad_arm", f"arm must be between 1 and {b.spec.n_arms - 1}")
    ex = b.get_explainer()
    h = b.holdout
    return {"arm": b.spec.arm_names[arm], "surrogate_fidelity_r2": ex.fidelity_[arm - 1],
            "rules": ex.segment_rules(arm, h[b.features], h["arm"].to_numpy(), h[outcome].to_numpy())}


# ------------------------------------------------------------------ uploads
PII_PATTERN = re.compile(r"(e-?mail|phone|mobile|name|address|aadhaar|pan_?no|ssn|dob|birth)", re.I)


@app.post("/api/uploads", dependencies=[Depends(require_key)])
async def upload_customers(dataset: str = Query("hillstrom"), file: UploadFile = File(...), s: Session = Depends(get_session)):
    spec = _spec(dataset)
    if not (file.filename or "").lower().endswith(".csv"):
        raise ApiError(422, "bad_file_type", "Only .csv files are accepted")
    raw = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if len(raw) > settings.MAX_UPLOAD_BYTES:
        raise ApiError(413, "file_too_large", "Maximum upload size is 50 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise ApiError(422, "unreadable_csv", "Could not parse the CSV file")
    pii = [c for c in df.columns if PII_PATTERN.search(str(c))]
    if pii:
        raise ApiError(422, "pii_columns", "Remove personal-data columns before uploading; they are not needed", {"columns": pii})
    missing = [c for c in spec.features if c not in df.columns]
    if missing:
        raise ApiError(422, "missing_columns", "Required feature columns are missing", {"columns": missing})
    bad = [c for c in spec.features if df[c].isna().any()]
    if bad:
        raise ApiError(422, "missing_values", "Feature columns contain empty values", {"columns": bad})
    for c in spec.numeric + spec.binary:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ApiError(422, "bad_type", f"Column '{c}' must be numeric", {"columns": [c]})
    out = df[list(spec.features)].copy()
    out.insert(0, "customer_ref", [f"U{i:07d}" for i in range(len(out))])
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    path = settings.UPLOAD_DIR / f"{digest[:16]}.parquet"
    out.to_parquet(path, index=False)
    up = Upload(dataset=dataset, filename=file.filename, path=str(path), n_rows=len(out), sha256=digest)
    s.add(up)
    s.flush()
    audit(s, "upload", f"upload:{up.id}", {"rows": len(out), "filename": file.filename})
    s.commit()
    return {"id": up.id, "n_rows": up.n_rows, "dataset": dataset}


# ------------------------------------------------------------------ plans
class PlanRequest(BaseModel):
    dataset: str = "hillstrom"
    outcome: str | None = None
    source: str = Field("holdout", description="'holdout' (held-out randomised customers) or 'upload:<id>'")
    budget_fraction: float = Field(0.2, gt=0, le=1)
    cost_per_contact: float = Field(0.0, ge=0)
    value_per_response: float = Field(1.0, gt=0)


def _plan_summary(p: Plan) -> dict:
    return {"id": p.id, "dataset": p.dataset, "outcome": p.outcome, "source": p.source, "model": p.model,
            "budget_contacts": p.budget_contacts, "cost_per_contact": p.cost_per_contact,
            "value_per_response": p.value_per_response, "status": p.status, "created_at": p.created_at.isoformat(),
            "approved_by": p.approval.approved_by if p.approval else None, **p.summary}


@app.post("/api/plans")
def create_plan(req: PlanRequest, s: Session = Depends(get_session)):
    outcome = _outcome(req.dataset, req.outcome)
    b = get_bundle(req.dataset, outcome)
    spec = b.spec
    if req.source == "holdout":
        customers, scored, measurable = b.holdout, b.holdout_scored, True
    elif req.source.startswith("upload:"):
        up = s.get(Upload, int(req.source.split(":", 1)[1])) if req.source.split(":", 1)[1].isdigit() else None
        if up is None or up.dataset != req.dataset:
            raise ApiError(404, "unknown_upload", "Upload not found for this dataset")
        customers = pd.read_parquet(up.path)
        scored, measurable = b.score(customers), False
    else:
        raise ApiError(422, "bad_source", "source must be 'holdout' or 'upload:<id>'")

    n = len(customers)
    budget = int(round(n * req.budget_fraction))
    inp = PlanInputs(budget, req.cost_per_contact, req.value_per_response)
    tau, lo, hi = scored["tau"], scored["lo"], scored["hi"]
    actions, profit = plan_actions(tau, inp)
    groups = customer_groups(tau, lo, hi, scored["p_control"], breakeven=req.cost_per_contact / req.value_per_response)
    contacted = actions > 0
    chosen = np.where(contacted, actions - 1, 0)
    idx = np.arange(n)
    pred_incr = float(tau[idx, chosen][contacted].sum())
    pred_ci = None
    if b.ensemble:
        X = customers[b.features]
        member_totals = [float(m.predict(X)[idx, chosen][contacted].sum()) for m in b.ensemble]
        pred_ci = [float(np.quantile(member_totals, 0.05)), float(np.quantile(member_totals, 0.95))]

    summary = {
        "n_customers": n, "contacts": int(contacted.sum()),
        "contacts_by_arm": {spec.arm_names[k]: int((actions == k).sum()) for k in range(spec.n_arms)},
        "groups": {g: int((groups == g).sum()) for g in ("persuadable", "sure_thing", "lost_cause", "sleeping_dog")},
        "predicted_incremental": pred_incr, "predicted_incremental_ci90": pred_ci,
        "expected_profit": float(profit[contacted].sum()),
        "measured": None, "strategy_comparison": None,
    }
    if measurable:
        arm, y = customers["arm"].to_numpy(), customers[outcome].to_numpy()
        p, l, h = M.bootstrap_ci(lambda i: M.incremental_responses(actions[i], arm[i], y[i], b.arm_probs), n, 300, seed=0)
        summary["measured"] = {"incremental": p, "ci95": [l, h],
                               "note": "IPW estimate on held-out randomised customers the model never saw"}
        learners = [l_ for l_ in ("random", "blanket", "propensity") + UPLIFT_LEARNERS
                    if f"{l_}__a1" in b.holdout_preds.columns]
        comp = compare_strategies_on_holdout(b.holdout_preds, b.arm_probs, spec.n_arms, req.budget_fraction, outcome, learners)
        everyone = M.budget_policy(b.holdout_preds[[f"blanket__a{k}" for k in range(1, spec.n_arms)]].to_numpy(), 1.0)
        p, l, h = M.bootstrap_ci(lambda i: M.incremental_responses(everyone[i], arm[i], y[i], b.arm_probs), n, 300, seed=0)
        comp.insert(0, {"strategy": "contact_everyone", "incremental_responses": p, "ci": [l, h],
                        "contacts": n, "n_customers": n})
        summary["strategy_comparison"] = comp

    plan = Plan(dataset=req.dataset, outcome=outcome, source=req.source, model=b.champion_name, budget_contacts=budget,
                cost_per_contact=req.cost_per_contact, value_per_response=req.value_per_response, summary=summary)
    s.add(plan)
    s.flush()
    order = np.lexsort((-profit, ~contacted))  # contacted first, then by expected profit
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)
    refs = customers["customer_ref"].to_numpy()
    rows = [{"plan_id": plan.id, "customer_ref": str(refs[i]), "action": int(actions[i]),
             "uplift": float(tau[i, chosen[i]] if contacted[i] else tau[i].max()),
             "uplift_lo": float(lo[i, chosen[i] if contacted[i] else tau[i].argmax()]) if lo is not None else None,
             "uplift_hi": float(hi[i, chosen[i] if contacted[i] else tau[i].argmax()]) if hi is not None else None,
             "expected_profit": float(profit[i]), "customer_group": str(groups[i]), "rank": int(rank[i])} for i in range(n)]
    s.execute(Recommendation.__table__.insert(), rows)
    audit(s, "create_plan", f"plan:{plan.id}", {"budget_fraction": req.budget_fraction, "source": req.source})
    s.commit()
    return _plan_summary(plan)


def _get_plan(s: Session, plan_id: int) -> Plan:
    p = s.get(Plan, plan_id)
    if p is None:
        raise ApiError(404, "unknown_plan", f"Plan {plan_id} not found")
    return p


@app.get("/api/plans")
def list_plans(s: Session = Depends(get_session)):
    return [_plan_summary(p) for p in s.scalars(select(Plan).order_by(Plan.id.desc()).limit(50))]


@app.get("/api/plans/{plan_id}")
def get_plan(plan_id: int, s: Session = Depends(get_session)):
    return _plan_summary(_get_plan(s, plan_id))


@app.get("/api/plans/{plan_id}/recommendations")
def recommendations(plan_id: int, page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=500),
                    group: str | None = None, contacted: bool | None = None, s: Session = Depends(get_session)):
    p = _get_plan(s, plan_id)
    spec = SPECS[p.dataset]
    q = select(Recommendation).where(Recommendation.plan_id == plan_id)
    if group:
        q = q.where(Recommendation.customer_group == group)
    if contacted is not None:
        q = q.where(Recommendation.action > 0) if contacted else q.where(Recommendation.action == 0)
    total = s.scalar(select(func.count()).select_from(q.subquery()))
    rows = s.scalars(q.order_by(Recommendation.rank).offset((page - 1) * size).limit(size)).all()
    return {"total": total, "page": page, "size": size, "items": [
        {"customer_ref": r.customer_ref, "action": r.action, "action_name": spec.arm_names[r.action], "uplift": r.uplift,
         "uplift_ci": [r.uplift_lo, r.uplift_hi] if r.uplift_lo is not None else None,
         "expected_profit": r.expected_profit, "group": r.customer_group, "rank": r.rank} for r in rows]}


@app.get("/api/plans/{plan_id}/customers/{ref}")
def customer_detail(plan_id: int, ref: str, s: Session = Depends(get_session)):
    p = _get_plan(s, plan_id)
    b = get_bundle(p.dataset, p.outcome)
    r = s.scalar(select(Recommendation).where(Recommendation.plan_id == plan_id, Recommendation.customer_ref == ref))
    if r is None:
        raise ApiError(404, "unknown_customer", f"Customer {ref} not in plan {plan_id}")
    if p.source == "holdout":
        rows = b.holdout[b.holdout.customer_ref == ref]
    else:
        up = s.get(Upload, int(p.source.split(":")[1]))
        df = pd.read_parquet(up.path)
        rows = df[df.customer_ref == ref]
    x = rows[b.features].iloc[[0]]
    sc = b.score(x)
    arms = []
    for k in range(1, b.spec.n_arms):
        arms.append({"arm": k, "name": b.spec.arm_names[k], "uplift": float(sc["tau"][0, k - 1]),
                     "ci": [float(sc["lo"][0, k - 1]), float(sc["hi"][0, k - 1])] if sc["lo"] is not None else None})
    best_arm = r.action if r.action > 0 else int(np.argmax(sc["tau"][0])) + 1
    drivers = b.get_explainer().customer_drivers(x, best_arm)
    return {"customer_ref": ref, "features": {c: (v.item() if hasattr(v, "item") else v) for c, v in x.iloc[0].items()},
            "action": r.action, "action_name": b.spec.arm_names[r.action], "group": r.customer_group,
            "p_control": float(sc["p_control"][0]), "arms": arms, "explained_arm": b.spec.arm_names[best_arm],
            "drivers": drivers, "surrogate_fidelity_r2": b.get_explainer().fidelity_[best_arm - 1]}


class ApproveRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, max_length=100)


@app.post("/api/plans/{plan_id}/approve", dependencies=[Depends(require_key)])
def approve(plan_id: int, req: ApproveRequest, s: Session = Depends(get_session)):
    p = _get_plan(s, plan_id)
    if p.approval:
        raise ApiError(409, "already_approved", "Plan is already approved")
    s.add(Approval(plan_id=plan_id, approved_by=req.approved_by))
    p.status = "approved"
    audit(s, "approve_plan", f"plan:{plan_id}", {"approved_by": req.approved_by})
    s.commit()
    s.refresh(p)
    return _plan_summary(p)


@app.get("/api/plans/{plan_id}/export")
def export(plan_id: int, s: Session = Depends(get_session)):
    p = _get_plan(s, plan_id)
    if p.status != "approved":
        raise ApiError(409, "not_approved", "A plan must be approved by a person before it can be exported")
    spec = SPECS[p.dataset]
    rows = s.scalars(select(Recommendation).where(Recommendation.plan_id == plan_id, Recommendation.action > 0)
                     .order_by(Recommendation.rank)).all()
    df = pd.DataFrame([{"customer_ref": r.customer_ref, "send": spec.arm_names[r.action], "estimated_uplift": round(r.uplift, 5),
                        "group": r.customer_group, "rank": r.rank} for r in rows])
    audit(s, "export_plan", f"plan:{plan_id}", {"rows": len(df)})
    s.commit()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="plan_{plan_id}_targets.csv"'})


@app.get("/api/audit")
def audit_log(s: Session = Depends(get_session)):
    return [{"at": a.at.isoformat(), "action": a.action, "entity": a.entity, "detail": a.detail}
            for a in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(100))]
