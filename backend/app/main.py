"""Incremental API (FastAPI). Run from the repo root:  uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import hashlib
import io
import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy import stats
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ml import metrics as M
from ml.config import SPECS
from ml.data import load_processed
from ml.learners import BASELINES
from ml.planner import PlanInputs, plan_actions

from . import genai, settings
from .common import ApiError, audit, iso, no_demo_uploads, outcome_or_409, require_key, spec_or_404
from .db import Approval, AuditLog, Campaign, Plan, Recommendation, Upload, get_session, init_db
from .registry import ModelNotTrained, get_bundle, load_reports, trained_outcomes

log = logging.getLogger("incremental")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()

    def _warm():  # load the demo model in the background so the first request is fast
        try:
            b = get_bundle("hillstrom", "visit")
            b.strategy_comparison(0.2)
            b.get_explainer()
        except Exception:  # model not trained yet: endpoints report it with a 409
            pass
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, title="Incremental API", version="1.1.0",
              description="Uplift-based campaign targeting, evaluated on held-out randomised-trial data.")
app.add_middleware(CORSMiddleware, allow_origins=[settings.CORS_ORIGIN], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ errors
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


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    """What the web app should enable."""
    return {"demo_mode": settings.DEMO_MODE, "uploads_enabled": not settings.DEMO_MODE,
            "api_key_required": not settings.DEMO_MODE, **genai.status()}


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
    spec = spec_or_404(dataset)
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
    """Saved locked-test and cross-validation reports (no data needs to be loaded)."""
    outcome = outcome_or_409(dataset, outcome)
    r = load_reports(dataset, outcome)
    cv = r["cv"]
    leaderboard = [{"learner": k, "cv_qini_x1000": v["cv_qini_x1000"], "config": v["config"],
                    "kind": "baseline" if k in BASELINES else "uplift"} for k, v in cv["best_per_learner"].items()]
    leaderboard.sort(key=lambda row: -row["cv_qini_x1000"])
    return {"test": r["test"], "cv_leaderboard": leaderboard, "cv_objective": cv["objective"],
            "n_configs_tried": len(cv["all_configs"]), "champion": r["champion"], "cv_policy": r["cv_policy"],
            "cv_folds": cv.get("folds")}


@app.get("/api/models/{dataset}/segments")
def segments(dataset: str, arm: int = Query(1, ge=1), outcome: str | None = None):
    outcome = outcome_or_409(dataset, outcome)
    b = get_bundle(dataset, outcome)
    if arm >= b.spec.n_arms:
        raise ApiError(422, "bad_arm", f"arm must be between 1 and {b.spec.n_arms - 1}")
    ex = b.get_explainer()
    h = b.holdout
    return {"arm": b.spec.arm_names[arm], "surrogate_fidelity_r2": ex.fidelity_[arm - 1],
            "rules": ex.segment_rules(arm, h[b.features], h["arm"].to_numpy(), h[outcome].to_numpy())}


# ------------------------------------------------------------------ uploads
PII_PATTERN = re.compile(r"(e-?mail|phone|mobile|name|address|aadhaar|pan_?no|ssn|dob|birth)", re.I)
CATEGORY_ALIASES = {"zip_code": {"suburban": "Surburban"}}  # the source data spells it "Surburban"


@app.post("/api/uploads", dependencies=[Depends(no_demo_uploads), Depends(require_key)])
async def upload_customers(dataset: str = Query("hillstrom"), file: UploadFile = File(...), s: Session = Depends(get_session)):
    spec = spec_or_404(dataset)
    if not (file.filename or "").lower().endswith(".csv"):
        raise ApiError(422, "bad_file_type", "Only .csv files are accepted")
    raw = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if len(raw) > settings.MAX_UPLOAD_BYTES:
        raise ApiError(413, "file_too_large", "Maximum upload size is 50 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise ApiError(422, "unreadable_csv", "Could not parse the CSV file")
    if df.empty:
        raise ApiError(422, "empty_file", "The CSV file has no customer rows")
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
    for c in spec.binary:
        if not df[c].isin([0, 1]).all():
            raise ApiError(422, "bad_value", f"Column '{c}' must contain only 0 or 1", {"columns": [c]})
    if (df[list(spec.numeric)] < 0).any().any():
        raise ApiError(422, "bad_value", "Numeric columns cannot be negative", {"columns": list(spec.numeric)})
    out = df[list(spec.features)].copy()
    if spec.categorical:
        dev = get_bundle(dataset, spec.primary_outcome).dev
        for c in spec.categorical:
            aliases = {**{str(v).lower(): v for v in dev[c].unique()}, **CATEGORY_ALIASES.get(c, {})}
            mapped = out[c].astype(str).str.strip().str.lower().map(aliases)
            if mapped.isna().any():
                raise ApiError(422, "bad_category", f"Column '{c}' has unknown values",
                               {"columns": [c], "allowed": sorted(map(str, dev[c].unique())),
                                "found": sorted(out.loc[mapped.isna(), c].astype(str).unique())[:10]})
            out[c] = mapped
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


def _upload_frame(s: Session, source: str, dataset: str) -> pd.DataFrame:
    key = source.split(":", 1)[1] if ":" in source else ""
    up = s.get(Upload, int(key)) if key.isdigit() else None
    if up is None or up.dataset != dataset:
        raise ApiError(404, "unknown_upload", "Upload not found for this dataset")
    try:
        return pd.read_parquet(up.path)
    except FileNotFoundError:
        raise ApiError(410, "upload_gone", "The uploaded file is no longer available; upload it again")


# ------------------------------------------------------------------ plans
class PlanRequest(BaseModel):
    dataset: str = "hillstrom"
    outcome: str | None = None
    source: str = Field("holdout", description="'holdout' (held-out randomised customers) or 'upload:<id>'")
    budget_fraction: float = Field(0.2, gt=0, le=1)
    cost_per_contact: float = Field(0.0, ge=0, le=1e6)
    value_per_response: float = Field(1.0, gt=0, le=1e9)


def _plan_summary(p: Plan) -> dict:
    return {"id": p.id, "dataset": p.dataset, "outcome": p.outcome, "source": p.source, "model": p.model,
            "budget_contacts": p.budget_contacts, "budget_fraction": p.summary.get("budget_fraction"),
            "cost_per_contact": p.cost_per_contact, "value_per_response": p.value_per_response, "status": p.status,
            "created_at": iso(p.created_at), "approved_by": p.approval.approved_by if p.approval else None, **p.summary}


def _prune_plans(s: Session):
    """Public demo: keep only the most recent plans so the shared database stays small."""
    newest = s.scalar(select(func.max(Plan.id))) or 0
    cutoff = newest - settings.MAX_PLANS_KEPT
    if cutoff <= 0:
        return
    keep_ids = select(Campaign.plan_id)  # plans used by saved campaigns are kept
    old = select(Plan.id).where(Plan.id <= cutoff, Plan.id.not_in(keep_ids))
    s.execute(delete(Recommendation).where(Recommendation.plan_id.in_(old)))
    s.execute(delete(Approval).where(Approval.plan_id.in_(old)))
    s.execute(delete(Plan).where(Plan.id.in_(old.scalar_subquery())))


def make_plan(s: Session, req: PlanRequest) -> Plan:
    """Score customers, choose who to contact with which e-mail, and (on held-out data) measure the result."""
    outcome = outcome_or_409(req.dataset, req.outcome)
    b = get_bundle(req.dataset, outcome)
    spec = b.spec
    if req.source == "holdout":
        customers, scored, measurable = b.holdout, b.holdout_scored, True
    elif req.source.startswith("upload:"):
        customers = _upload_frame(s, req.source, req.dataset)
        scored, measurable = b.score(customers), False
    else:
        raise ApiError(422, "bad_source", "source must be 'holdout' or 'upload:<id>'")

    n = len(customers)
    budget = int(round(n * req.budget_fraction))
    tau, lo, hi = scored["tau"], scored["lo"], scored["hi"]
    actions, profit = plan_actions(tau, PlanInputs(budget, req.cost_per_contact, req.value_per_response))
    groups = b.groups(scored, breakeven=req.cost_per_contact / req.value_per_response)
    contacted = actions > 0
    chosen = np.where(contacted, actions - 1, 0)
    idx = np.arange(n)
    pred_ci = None
    if scored["members"] is not None:
        totals = scored["members"][:, idx, chosen][:, contacted].sum(axis=1)
        pred_ci = [float(np.quantile(totals, 0.05)), float(np.quantile(totals, 0.95))]

    summary = {
        "budget_fraction": req.budget_fraction, "n_customers": n, "contacts": int(contacted.sum()),
        "contacts_by_arm": {spec.arm_names[k]: int((actions == k).sum()) for k in range(spec.n_arms)},
        "groups": {g: int((groups == g).sum()) for g in ("persuadable", "sure_thing", "lost_cause", "sleeping_dog")},
        "predicted_incremental": float(tau[idx, chosen][contacted].sum()), "predicted_incremental_ci90": pred_ci,
        "expected_profit": float(profit[contacted].sum()),
        "measured": None, "strategy_comparison": None,
    }
    if measurable:
        arm, y = customers["arm"].to_numpy(), customers[outcome].to_numpy()
        p, l, h = M.bootstrap_ci(lambda i: M.incremental_responses(actions[i], arm[i], y[i], b.arm_probs), n, 300, seed=0)
        summary["measured"] = {"incremental": p, "ci95": [l, h],
                               "note": "IPW estimate on held-out randomised customers the model never saw"}
        summary["strategy_comparison"] = b.strategy_comparison(req.budget_fraction)

    if settings.DEMO_MODE:
        _prune_plans(s)
    plan = Plan(dataset=req.dataset, outcome=outcome, source=req.source, model=b.champion_name, budget_contacts=budget,
                cost_per_contact=req.cost_per_contact, value_per_response=req.value_per_response, summary=summary)
    s.add(plan)
    s.flush()
    order = np.lexsort((-profit, ~contacted))  # contacted first, then by expected profit
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)
    shown = np.where(contacted, chosen, tau.argmax(axis=1))
    refs = customers["customer_ref"].to_numpy()
    rows = [{"plan_id": plan.id, "customer_ref": str(refs[i]), "action": int(actions[i]),
             "uplift": float(tau[i, shown[i]]),
             "uplift_lo": float(lo[i, shown[i]]) if lo is not None else None,
             "uplift_hi": float(hi[i, shown[i]]) if hi is not None else None,
             "expected_profit": float(profit[i]), "customer_group": str(groups[i]), "rank": int(rank[i])} for i in range(n)]
    s.execute(Recommendation.__table__.insert(), rows)
    audit(s, "create_plan", f"plan:{plan.id}", {"budget_fraction": req.budget_fraction, "source": req.source})
    return plan


@app.post("/api/plans")
def create_plan(req: PlanRequest, s: Session = Depends(get_session)):
    plan = make_plan(s, req)
    s.commit()
    return _plan_summary(plan)


def get_plan_or_404(s: Session, plan_id: int) -> Plan:
    p = s.get(Plan, plan_id)
    if p is None:
        raise ApiError(404, "unknown_plan", f"Plan {plan_id} not found (plans in the public demo are kept for a limited time)")
    return p


@app.get("/api/plans")
def list_plans(s: Session = Depends(get_session)):
    return [_plan_summary(p) for p in s.scalars(select(Plan).order_by(Plan.id.desc()).limit(50))]


@app.get("/api/plans/{plan_id}")
def get_plan(plan_id: int, s: Session = Depends(get_session)):
    return _plan_summary(get_plan_or_404(s, plan_id))


@app.get("/api/plans/{plan_id}/recommendations")
def recommendations(plan_id: int, page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=500),
                    group: str | None = None, contacted: bool | None = None, s: Session = Depends(get_session)):
    p = get_plan_or_404(s, plan_id)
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


def customer_explanation(b, x: pd.DataFrame, preferred_arm: int | None = None) -> dict:
    """Per-e-mail uplift with refit range, response chances and SHAP drivers for one customer row."""
    sc = b.score(x)
    arms = []
    for k in range(1, b.spec.n_arms):
        arms.append({"arm": k, "name": b.spec.arm_names[k], "uplift": float(sc["tau"][0, k - 1]),
                     "ci": [float(sc["lo"][0, k - 1]), float(sc["hi"][0, k - 1])] if sc["lo"] is not None else None,
                     "p_response": float(sc["p_response"][0, k - 1])})
    best_arm = preferred_arm if preferred_arm else int(np.argmax(sc["tau"][0])) + 1
    ex = b.get_explainer()
    return {"features": {c: (v.item() if hasattr(v, "item") else v) for c, v in x.iloc[0].items()},
            "p_control": float(sc["p_control"][0]), "arms": arms, "explained_arm": b.spec.arm_names[best_arm],
            "drivers": ex.customer_drivers(x, best_arm), "surrogate_fidelity_r2": ex.fidelity_[best_arm - 1]}


@app.get("/api/plans/{plan_id}/customers/{ref}")
def customer_detail(plan_id: int, ref: str, s: Session = Depends(get_session)):
    p = get_plan_or_404(s, plan_id)
    b = get_bundle(p.dataset, p.outcome)
    r = s.scalar(select(Recommendation).where(Recommendation.plan_id == plan_id, Recommendation.customer_ref == ref))
    if r is None:
        raise ApiError(404, "unknown_customer", f"Customer {ref} not in plan {plan_id}")
    df = b.holdout if p.source == "holdout" else _upload_frame(s, p.source, p.dataset)
    rows = df[df.customer_ref == ref]
    if rows.empty:
        raise ApiError(404, "unknown_customer", f"Customer {ref} not found")
    detail = customer_explanation(b, rows[b.features].iloc[[0]], r.action if r.action > 0 else None)
    return {"customer_ref": ref, "action": r.action, "action_name": b.spec.arm_names[r.action], "group": r.customer_group,
            **detail}


class ApproveRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, max_length=100)


@app.post("/api/plans/{plan_id}/approve", dependencies=[Depends(require_key)])
def approve(plan_id: int, req: ApproveRequest, s: Session = Depends(get_session)):
    p = get_plan_or_404(s, plan_id)
    if p.approval:
        raise ApiError(409, "already_approved", "Plan is already approved")
    s.add(Approval(plan_id=plan_id, approved_by=req.approved_by.strip()))
    p.status = "approved"
    audit(s, "approve_plan", f"plan:{plan_id}", {"approved_by": req.approved_by.strip()})
    s.commit()
    s.refresh(p)
    return _plan_summary(p)


@app.get("/api/plans/{plan_id}/export")
def export(plan_id: int, s: Session = Depends(get_session)):
    p = get_plan_or_404(s, plan_id)
    if p.status != "approved":
        raise ApiError(409, "not_approved", "A plan must be approved by a person before it can be exported")
    spec = SPECS[p.dataset]
    rows = s.scalars(select(Recommendation).where(Recommendation.plan_id == plan_id, Recommendation.action > 0)
                     .order_by(Recommendation.rank)).all()
    df = pd.DataFrame([{"customer_ref": r.customer_ref, "send": spec.arm_names[r.action], "estimated_uplift": round(r.uplift, 5),
                        "group": r.customer_group, "rank": r.rank} for r in rows],
                      columns=["customer_ref", "send", "estimated_uplift", "group", "rank"])
    audit(s, "export_plan", f"plan:{plan_id}", {"rows": len(df)})
    s.commit()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="plan_{plan_id}_targets.csv"'})


@app.get("/api/audit")
def audit_log(s: Session = Depends(get_session)):
    return [{"at": iso(a.at), "action": a.action, "entity": a.entity, "detail": a.detail}
            for a in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(100))]


# ------------------------------------------------------------------ feature modules
from . import leads, studio  # noqa: E402  (they use make_plan and the helpers above)

app.include_router(leads.router)
app.include_router(studio.router)


# ------------------------------------------------------------------ web app (built React files), same origin as the API
if (settings.STATIC_DIR / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=settings.STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def web_app(path: str):
        if path.startswith("api/"):
            raise ApiError(404, "not_found", "Unknown API path")
        f = (settings.STATIC_DIR / path).resolve()
        if path and f.is_file() and settings.STATIC_DIR.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(settings.STATIC_DIR / "index.html")
