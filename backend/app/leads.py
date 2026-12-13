"""Lead management, AI lead scoring, the follow-up assistant and the business dashboard.

Leads are the held-out customers of the experiment (anonymised references, no personal data). Their scores
come live from the trained models:
- response score: chance of responding if sent the best e-mail (no-contact chance + uplift, same models)
- uplift score:   extra chance of responding that the best e-mail causes (the champion uplift model)
- priority tier:  A/B/C by uplift rank among positive-uplift leads; D = no expected gain from contact
Only what a person changes (status, owner, notes, follow-ups) is stored.

Follow-up rules use the model's estimate of each e-mail's effect. The experiment tested one e-mail per
customer, so follow-up effects themselves are not validated; the app says so.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import genai
from .common import ApiError, as_utc, audit, iso, outcome_or_409, utcnow
from .db import AuditLog, Campaign, ContentDraft, Lead, LeadEvent, Plan, get_session
from .registry import get_bundle

router = APIRouter(prefix="/api", tags=["leads"])

STATUSES = ("new", "contacted", "responded", "converted", "unsubscribed", "lost")
TIER_HELP = {
    "A": "Top 20% of expected extra response: contact first",
    "B": "Next 30%: contact if budget allows",
    "C": "Small but positive expected gain",
    "D": "No expected gain from contact: do not e-mail",
}
MAX_FOLLOW_UPS = 2
DATASET = "hillstrom"


# ------------------------------------------------------------------ scores
_scores_cache: dict[int, pd.DataFrame] = {}


def lead_scores(b) -> pd.DataFrame:
    """One row per lead with model scores (cached per loaded bundle)."""
    key = id(b)
    if key not in _scores_cache:
        sc = b.holdout_scored
        tau, resp = sc["tau"], sc["p_response"]
        best = tau.argmax(axis=1)
        best_tau = tau[np.arange(len(tau)), best]
        groups = b.groups(sc)
        pos = best_tau > 0
        q80, q50 = (np.quantile(best_tau[pos], [0.8, 0.5]) if pos.any() else (np.inf, np.inf))
        tier = np.where(~pos | (groups == "sleeping_dog"), "D", np.where(best_tau >= q80, "A", np.where(best_tau >= q50, "B", "C")))
        _scores_cache[key] = pd.DataFrame({
            "customer_ref": b.holdout["customer_ref"].to_numpy(),
            "response_score": resp.max(axis=1), "p_no_contact": sc["p_control"],
            "uplift": best_tau, "best_arm": best + 1, "group": groups.astype(str), "tier": tier,
            "uplift_lo": sc["lo"][np.arange(len(tau)), best] if sc["lo"] is not None else np.nan,
            "uplift_hi": sc["hi"][np.arange(len(tau)), best] if sc["hi"] is not None else np.nan,
        })
    return _scores_cache[key]


def _bundle():
    return get_bundle(DATASET, outcome_or_409(DATASET, None))


def _lead_rows(s: Session) -> dict[str, Lead]:
    return {l.customer_ref: l for l in s.scalars(select(Lead).where(Lead.dataset == DATASET))}


def _state(lead: Lead | None) -> dict:
    if lead is None:
        return {"status": "new", "owner": None, "last_action": None, "contacted_at": None, "next_follow_up": None,
                "follow_ups_sent": 0}
    return {"status": lead.status, "owner": lead.owner, "last_action": lead.last_action, "contacted_at": iso(lead.contacted_at),
            "next_follow_up": iso(lead.next_follow_up), "follow_ups_sent": lead.follow_ups_sent}


def next_best_action(b, row, lead: Lead | None) -> dict:
    """Rule-based recommendation built on the uplift model's per-e-mail estimates."""
    names = b.spec.arm_names
    st = lead.status if lead else "new"
    if st in ("responded", "converted"):
        return {"action": "none", "label": "No action: already responded", "arm": None}
    if st in ("unsubscribed", "lost"):
        return {"action": "stop", "label": "Do not contact", "arm": None}
    i = b.holdout_index[row["customer_ref"]]
    tau, lo = b.holdout_scored["tau"][i], b.holdout_scored["lo"]
    lo = lo[i] if lo is not None else tau
    if st == "new":
        if row["tier"] == "D":
            return {"action": "skip", "label": "Do not e-mail: no expected gain", "arm": None}
        k = int(row["best_arm"])
        return {"action": "send", "label": f"Send the {names[k].lower()} ({tau[k - 1] * 100:+.1f} pts expected)", "arm": k}
    # contacted: follow-up logic
    if lead.follow_ups_sent >= MAX_FOLLOW_UPS:
        return {"action": "stop", "label": f"Stop: {MAX_FOLLOW_UPS} follow-ups already sent", "arm": None}
    last = lead.last_action or int(row["best_arm"])
    others = [k for k in range(1, b.spec.n_arms) if k != last]
    alt = max(others, key=lambda k: tau[k - 1]) if others else None
    if alt and lo[alt - 1] > 0:
        return {"action": "follow_up", "label": f"Follow up with the {names[alt].lower()} ({tau[alt - 1] * 100:+.1f} pts expected)", "arm": alt}
    if tau[last - 1] > 0:
        return {"action": "follow_up", "label": f"Send a short reminder of the {names[last].lower()}", "arm": last}
    return {"action": "stop", "label": "Stop: no expected gain from another e-mail", "arm": None}


def _row_out(b, row, lead: Lead | None) -> dict:
    return {"customer_ref": row["customer_ref"], "response_score": float(row["response_score"]),
            "p_no_contact": float(row["p_no_contact"]), "uplift": float(row["uplift"]),
            "uplift_ci": [float(row["uplift_lo"]), float(row["uplift_hi"])] if not np.isnan(row["uplift_lo"]) else None,
            "best_email": b.spec.arm_names[int(row["best_arm"])], "group": row["group"], "tier": row["tier"],
            **_state(lead), "next_action": next_best_action(b, row, lead)}


# ------------------------------------------------------------------ leads
@router.get("/leads/meta")
def leads_meta():
    b = _bundle()
    sc = lead_scores(b)
    return {"n_leads": len(sc), "statuses": list(STATUSES), "tiers": TIER_HELP,
            "tier_counts": {t: int((sc.tier == t).sum()) for t in "ABCD"},
            "emails": list(b.spec.arm_names[1:]),
            "note": "Demo leads are the 12,800 held-out customers of the Hillstrom e-mail experiment (anonymised)."}


@router.get("/leads")
def list_leads(page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200), status: str | None = None,
               tier: str | None = None, group: str | None = None, q: str | None = None,
               sort: str = Query("uplift", pattern="^(uplift|response|ref)$"), s: Session = Depends(get_session)):
    b = _bundle()
    sc = lead_scores(b)
    rows = _lead_rows(s)
    df = sc
    if q:
        df = df[df.customer_ref.str.contains(q.strip().upper(), regex=False)]
    if tier:
        df = df[df.tier == tier]
    if group:
        df = df[df.group == group]
    if status:
        st = df.customer_ref.map(lambda r: rows[r].status if r in rows else "new")
        df = df[st == status]
    key = {"uplift": "uplift", "response": "response_score", "ref": "customer_ref"}[sort]
    df = df.sort_values(key, ascending=(sort == "ref"), kind="mergesort")
    page_df = df.iloc[(page - 1) * size: page * size]
    return {"total": int(len(df)), "page": page, "size": size,
            "items": [_row_out(b, r, rows.get(r["customer_ref"])) for _, r in page_df.iterrows()]}


def _get_or_create(s: Session, ref: str) -> Lead:
    lead = s.scalar(select(Lead).where(Lead.dataset == DATASET, Lead.customer_ref == ref))
    if lead is None:
        lead = Lead(dataset=DATASET, customer_ref=ref, status="new", follow_ups_sent=0)
        s.add(lead)
        s.flush()
    return lead


def _check_ref(b, ref: str):
    if ref not in b.holdout_index:
        raise ApiError(404, "unknown_lead", f"Lead {ref} not found")


@router.get("/leads/{ref}")
def lead_detail(ref: str, s: Session = Depends(get_session)):
    from .main import customer_explanation
    b = _bundle()
    _check_ref(b, ref)
    sc = lead_scores(b)
    row = sc.iloc[b.holdout_index[ref]]
    lead = s.scalar(select(Lead).where(Lead.dataset == DATASET, Lead.customer_ref == ref))
    x = b.holdout.iloc[[b.holdout_index[ref]]][b.features]
    events = [{"at": iso(e.at), "kind": e.kind, "text": e.text} for e in (lead.events if lead else [])]
    return {**_row_out(b, row, lead), "events": list(reversed(events)), **customer_explanation(b, x)}


class LeadUpdate(BaseModel):
    status: str | None = None
    owner: str | None = Field(None, max_length=100)
    note: str | None = Field(None, max_length=1000)
    follow_up_in_days: int | None = Field(None, ge=0, le=90)
    contacted_with: int | None = Field(None, ge=1, le=10)  # e-mail sent (arm index)


def _apply_update(s: Session, b, lead: Lead, u: LeadUpdate, now):
    if u.status is not None:
        if u.status not in STATUSES:
            raise ApiError(422, "bad_status", f"status must be one of {', '.join(STATUSES)}")
        if u.status != lead.status:
            s.add(LeadEvent(lead=lead, kind="status", text=f"Status: {lead.status} → {u.status}"))
            lead.status = u.status
            if u.status in ("responded", "converted", "unsubscribed", "lost"):
                lead.next_follow_up = None
    if u.contacted_with is not None:
        if u.contacted_with >= b.spec.n_arms:
            raise ApiError(422, "bad_arm", "Unknown e-mail")
        if lead.status == "new":
            lead.status = "contacted"
        lead.last_action, lead.contacted_at = u.contacted_with, now
        s.add(LeadEvent(lead=lead, kind="contacted", text=f"Sent the {b.spec.arm_names[u.contacted_with].lower()}"))
    if u.owner is not None:
        lead.owner = u.owner.strip() or None
        s.add(LeadEvent(lead=lead, kind="owner", text=f"Owner: {lead.owner or 'unassigned'}"))
    if u.note:
        s.add(LeadEvent(lead=lead, kind="note", text=u.note.strip()))
    if u.follow_up_in_days is not None:
        lead.next_follow_up = now + timedelta(days=u.follow_up_in_days)
        s.add(LeadEvent(lead=lead, kind="follow_up_scheduled", text=f"Follow-up scheduled for {lead.next_follow_up.date().isoformat()}"))


@router.patch("/leads/{ref}")
def update_lead(ref: str, u: LeadUpdate, s: Session = Depends(get_session)):
    b = _bundle()
    _check_ref(b, ref)
    lead = _get_or_create(s, ref)
    _apply_update(s, b, lead, u, utcnow())
    audit(s, "update_lead", f"lead:{ref}", u.model_dump(exclude_none=True))
    s.commit()
    return lead_detail(ref, s)


class BulkUpdate(BaseModel):
    refs: list[str] = Field(..., min_length=1, max_length=20000)
    update: LeadUpdate


@router.post("/leads/bulk")
def bulk_update(req: BulkUpdate, s: Session = Depends(get_session)):
    b = _bundle()
    refs = list(dict.fromkeys(req.refs))
    unknown = [r for r in refs if r not in b.holdout_index]
    if unknown:
        raise ApiError(404, "unknown_lead", "Some leads were not found", {"refs": unknown[:10]})
    existing = {l.customer_ref: l for l in s.scalars(select(Lead).where(Lead.dataset == DATASET, Lead.customer_ref.in_(refs)))}
    now = utcnow()
    for r in refs:
        lead = existing.get(r) or Lead(dataset=DATASET, customer_ref=r, status="new", follow_ups_sent=0)
        if r not in existing:
            s.add(lead)
        _apply_update(s, b, lead, req.update, now)
    audit(s, "bulk_update_leads", "leads", {"count": len(refs), **req.update.model_dump(exclude_none=True)})
    s.commit()
    return {"updated": len(refs)}


class PipelineRequest(BaseModel):
    follow_up_in_days: int = Field(7, ge=0, le=90)
    owner: str | None = Field(None, max_length=100)


@router.post("/plans/{plan_id}/pipeline")
def plan_to_pipeline(plan_id: int, req: PipelineRequest, s: Session = Depends(get_session)):
    """After approval: mark the plan's targets as contacted with their e-mail and schedule follow-ups."""
    from .db import Recommendation
    from .main import get_plan_or_404
    p = get_plan_or_404(s, plan_id)
    if p.status != "approved":
        raise ApiError(409, "not_approved", "Approve the plan before adding its targets to the pipeline")
    if p.source != "holdout":
        raise ApiError(422, "not_supported", "Only plans on the demo leads can be added to the pipeline")
    recs = s.execute(select(Recommendation.customer_ref, Recommendation.action)
                     .where(Recommendation.plan_id == plan_id, Recommendation.action > 0)).all()
    existing = {l.customer_ref: l for l in s.scalars(select(Lead).where(Lead.dataset == DATASET))}
    b, now = _bundle(), utcnow()
    added = 0
    for ref, action in recs:
        lead = existing.get(ref)
        if lead is None:
            lead = Lead(dataset=DATASET, customer_ref=ref, status="new", follow_ups_sent=0)
            s.add(lead)
        if lead.status not in ("new", "contacted"):
            continue
        _apply_update(s, b, lead, LeadUpdate(contacted_with=int(action), follow_up_in_days=req.follow_up_in_days,
                                             owner=req.owner), now)
        added += 1
    audit(s, "plan_to_pipeline", f"plan:{plan_id}", {"leads": added, "follow_up_in_days": req.follow_up_in_days})
    s.commit()
    return {"added": added, "follow_up_in_days": req.follow_up_in_days}


# ------------------------------------------------------------------ follow-up assistant
@router.get("/follow-ups")
def follow_ups(when: str = Query("due", pattern="^(due|upcoming)$"), s: Session = Depends(get_session)):
    b = _bundle()
    sc = lead_scores(b)
    now = utcnow()
    leads = s.scalars(select(Lead).where(Lead.dataset == DATASET, Lead.next_follow_up.is_not(None),
                                         Lead.status == "contacted")).all()
    due = [l for l in leads if (as_utc(l.next_follow_up) <= now) == (when == "due")]
    due.sort(key=lambda l: as_utc(l.next_follow_up))
    items = []
    for l in due[:500]:
        row = sc.iloc[b.holdout_index[l.customer_ref]]
        items.append({**_row_out(b, row, l), "days_since_contact": (now - as_utc(l.contacted_at)).days if l.contacted_at else None})
    counts = {"due": sum(as_utc(l.next_follow_up) <= now for l in leads), "upcoming": sum(as_utc(l.next_follow_up) > now for l in leads)}
    return {"when": when, "counts": counts, "items": items, "max_follow_ups": MAX_FOLLOW_UPS,
            "note": "Next steps use the model's estimate of each e-mail's effect. The experiment tested a single e-mail, so follow-up effects are not validated."}


class FollowUpDone(BaseModel):
    outcome: str = Field(..., pattern="^(sent|responded|stop)$")
    arm: int | None = Field(None, ge=1, le=10)
    next_in_days: int = Field(7, ge=0, le=90)


@router.post("/follow-ups/{ref}/done")
def follow_up_done(ref: str, req: FollowUpDone, s: Session = Depends(get_session)):
    b = _bundle()
    _check_ref(b, ref)
    lead = _get_or_create(s, ref)
    now = utcnow()
    if req.outcome == "responded":
        _apply_update(s, b, lead, LeadUpdate(status="responded"), now)
    elif req.outcome == "stop":
        lead.next_follow_up = None
        s.add(LeadEvent(lead=lead, kind="follow_up_stopped", text="Follow-ups stopped"))
    else:
        lead.follow_ups_sent += 1
        if req.arm:
            lead.last_action = req.arm
        s.add(LeadEvent(lead=lead, kind="follow_up_sent", text=f"Follow-up {lead.follow_ups_sent} sent"
                        + (f" ({b.spec.arm_names[req.arm].lower()})" if req.arm else "")))
        if lead.follow_ups_sent < MAX_FOLLOW_UPS:
            lead.next_follow_up = now + timedelta(days=req.next_in_days)
        else:
            lead.next_follow_up = None
    audit(s, "follow_up", f"lead:{ref}", req.model_dump())
    s.commit()
    return lead_detail(ref, s)


class DraftRequest(BaseModel):
    business: str = Field("Our store", min_length=1, max_length=100)
    tone: str = Field("friendly", max_length=50)


@router.post("/follow-ups/{ref}/draft")
def follow_up_draft(ref: str, req: DraftRequest, s: Session = Depends(get_session)):
    b = _bundle()
    _check_ref(b, ref)
    lead = s.scalar(select(Lead).where(Lead.dataset == DATASET, Lead.customer_ref == ref))
    row = lead_scores(b).iloc[b.holdout_index[ref]]
    nba = next_best_action(b, row, lead)
    if nba["action"] not in ("follow_up", "send"):
        raise ApiError(409, "no_follow_up", nba["label"])
    def line(arm: int | None) -> str:  # "Women's email" -> "women's"
        return b.spec.arm_names[arm].lower().replace(" email", "") if arm else "latest"
    prev_arm = lead.last_action if lead and lead.last_action else None
    days = (utcnow() - as_utc(lead.contacted_at)).days if lead and lead.contacted_at else 0
    inputs = {"business": req.business, "previous_line": line(prev_arm), "next_line": line(nba["arm"]),
              "same_line": nba["arm"] == prev_arm, "days_since": days, "reason": nba["label"], "tone": req.tone}
    out, generator = genai.follow_up_message(inputs)
    d = ContentDraft(kind="follow_up", title=out["subject"] or "Follow-up", inputs={**inputs, "customer_ref": ref}, output=out, generator=generator)
    s.add(d)
    s.commit()
    return {"id": d.id, "kind": d.kind, "title": d.title, "output": out, "generator": generator, "next_action": nba}


# ------------------------------------------------------------------ business analytics dashboard
@router.get("/dashboard")
def dashboard(s: Session = Depends(get_session)):
    from .registry import load_reports
    b = _bundle()
    sc = lead_scores(b)
    n = len(sc)
    by_status = dict(s.execute(select(Lead.status, func.count()).where(Lead.dataset == DATASET).group_by(Lead.status)).all())
    touched = sum(by_status.values())
    status_counts = {st: int(by_status.get(st, 0)) for st in STATUSES}
    status_counts["new"] += n - touched
    now = utcnow()
    fu = s.scalars(select(Lead.next_follow_up).where(Lead.dataset == DATASET, Lead.status == "contacted",
                                                     Lead.next_follow_up.is_not(None))).all()
    plans_total = s.scalar(select(func.count(Plan.id))) or 0
    plans_approved = s.scalar(select(func.count(Plan.id)).where(Plan.status == "approved")) or 0
    latest = s.scalars(select(Plan).where(Plan.source == "holdout").order_by(Plan.id.desc()).limit(1)).first()
    r = load_reports(DATASET, b.outcome)
    t = r["test"]
    best_arm = max(t["arm_names"][1:], key=lambda a: t["learners"][r["champion"]]["arms"][a]["qini_x1000"]["value"])
    activity = [{"at": iso(a.at), "action": a.action, "entity": a.entity}
                for a in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(8))]
    return {
        "leads": {"total": n, "by_status": status_counts,
                  "by_tier": {t_: int((sc.tier == t_).sum()) for t_ in "ABCD"},
                  "by_best_email": {b.spec.arm_names[k]: int((sc.best_arm == k).sum()) for k in range(1, b.spec.n_arms)},
                  "avg_response_score": float(sc.response_score.mean()), "avg_uplift": float(sc.uplift.mean())},
        "follow_ups": {"due": sum(as_utc(x) <= now for x in fu), "upcoming": sum(as_utc(x) > now for x in fu)},
        "plans": {"total": int(plans_total), "approved": int(plans_approved)},
        "campaigns": int(s.scalar(select(func.count(Campaign.id))) or 0),
        "drafts": int(s.scalar(select(func.count(ContentDraft.id))) or 0),
        "latest_plan": None if latest is None else {
            "id": latest.id, "contacts": latest.summary["contacts"], "budget_fraction": latest.summary.get("budget_fraction"),
            "predicted": latest.summary["predicted_incremental"], "measured": latest.summary["measured"],
            "expected_profit": latest.summary["expected_profit"]},
        "model": {"champion": r["champion"], "best_arm": best_arm, "n_test": t["n_test"],
                  "qini": {name: t["learners"][name]["arms"][best_arm]["qini_x1000"] for name in ("random", "propensity", r["champion"])},
                  "policy_20": {name: t["learners"][name]["policy"]["0.2"]["incremental_per_1000"]
                                for name in ("random", "blanket", "propensity", r["champion"])},
                  "observed_ate": t["observed_ate"]},
        "activity": activity,
    }
