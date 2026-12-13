"""Content studio: AI content marketing assistant, social media content planner, AI campaign generator.

Text is written by a language model when one is configured (see genai.py), otherwise by labelled templates.
What is data-driven: the audiences (each with the e-mail effect our model predicts and the effect actually
measured on held-out customers), and in the campaign generator, who is contacted with which e-mail.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from . import genai
from .common import ApiError, audit, iso, outcome_or_409
from .db import Campaign, ContentDraft, Recommendation, get_session
from .registry import get_bundle

router = APIRouter(prefix="/api", tags=["studio"])
DATASET = "hillstrom"

# Audience definitions on the experiment's (pre-campaign) customer features.
AUDIENCES = {
    "all": ("All customers", lambda d: np.ones(len(d), bool)),
    "womens_buyers": ("Bought women's items only", lambda d: (d.womens == 1) & (d.mens == 0)),
    "mens_buyers": ("Bought men's items only", lambda d: (d.mens == 1) & (d.womens == 0)),
    "both_lines": ("Bought both men's and women's items", lambda d: (d.mens == 1) & (d.womens == 1)),
    "new_customers": ("New customers (first purchase in the last 12 months)", lambda d: d.newbie == 1),
    "web_buyers": ("Customers who bought on the web", lambda d: d.channel == "Web"),
    "lapsing": ("Lapsing customers (no purchase for 9+ months)", lambda d: d.recency >= 9),
}


def _bundle():
    return get_bundle(DATASET, outcome_or_409(DATASET, None))


_aud_cache: dict[int, list[dict]] = {}


def audiences(b) -> list[dict]:
    """Each audience with predicted and measured (held-out) effect of every e-mail on visits."""
    if id(b) in _aud_cache:
        return _aud_cache[id(b)]
    h, tau = b.holdout, b.holdout_scored["tau"]
    y, arm = h[b.outcome].to_numpy(float), h["arm"].to_numpy()
    out = []
    for key, (label, fn) in AUDIENCES.items():
        m = np.asarray(fn(h), bool)
        effects = []
        for k in range(1, b.spec.n_arms):
            a, c = y[m & (arm == k)], y[m & (arm == 0)]
            obs = float(a.mean() - c.mean()) if len(a) and len(c) else float("nan")
            se = float(np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c))) if len(a) > 1 and len(c) > 1 else float("nan")
            effects.append({"arm": k, "email": b.spec.arm_names[k], "predicted": float(tau[m, k - 1].mean()),
                            "observed": obs, "observed_ci": [obs - 1.96 * se, obs + 1.96 * se]})
        best = max(effects, key=lambda e: e["predicted"])
        insight = "; ".join(f"{e['email']}: {e['predicted'] * 100:+.1f} pts predicted, {e['observed'] * 100:+.1f} pts measured"
                            for e in effects) + " (extra chance of a website visit)"
        out.append({"id": key, "label": label, "n_holdout": int(m.sum()), "share": float(m.mean()),
                    "best_email": best["email"], "effects": effects, "insight": insight})
    _aud_cache[id(b)] = out
    return out


def _audience(b, aid: str) -> dict:
    for a in audiences(b):
        if a["id"] == aid:
            return a
    raise ApiError(422, "unknown_audience", f"Unknown audience '{aid}'")


@router.get("/studio/status")
def studio_status():
    return genai.status()


@router.get("/studio/audiences")
def list_audiences():
    return {"audiences": audiences(_bundle()),
            "note": "Measured effects are differences in visit rates between e-mailed and not e-mailed customers in the held-out test set."}


def _save(s: Session, kind: str, title: str, inputs: dict, output: dict, generator: str) -> dict:
    d = ContentDraft(kind=kind, title=title[:200] or kind, inputs=inputs, output=output, generator=generator)
    s.add(d)
    s.flush()
    audit(s, "generate_content", f"draft:{d.id}", {"kind": kind, "generator": generator})
    s.commit()
    return _draft_out(d)


def _draft_out(d: ContentDraft) -> dict:
    return {"id": d.id, "kind": d.kind, "title": d.title, "inputs": d.inputs, "output": d.output,
            "generator": d.generator, "created_at": iso(d.created_at)}


# ------------------------------------------------------------------ content assistant
class ContentRequest(BaseModel):
    kind: str = Field("email", pattern="^(email|ad|product|blog)$")
    business: str = Field("Our store", min_length=1, max_length=100)
    product: str = Field("new season collection", min_length=1, max_length=120)
    audience: str = "womens_buyers"
    goal: str = Field("bring customers back to the website", min_length=1, max_length=200)
    tone: str = Field("friendly", max_length=50)
    offer: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=500)


@router.post("/studio/content")
def generate_content(req: ContentRequest, s: Session = Depends(get_session)):
    a = _audience(_bundle(), req.audience)
    p = {**req.model_dump(), "audience_label": a["label"], "audience_insight": a["insight"]}
    out, generator = genai.content(req.kind, p)
    return _save(s, req.kind, out["title"], {**req.model_dump(), "audience_label": a["label"]}, out, generator)


# ------------------------------------------------------------------ social media planner
CHANNEL_SLOTS = {  # general posting guidelines, not learned from data
    "Instagram": ("18:00", ["Carousel", "Reel", "Single image"]),
    "Facebook": ("13:00", ["Image post", "Short video"]),
    "LinkedIn": ("09:00", ["Text + image"]),
    "X": ("12:00", ["Short post"]),
    "WhatsApp": ("19:00", ["Broadcast message"]),
}
PILLARS = ["Product spotlight", "Customer tips", "Behind the scenes", "Offer or update", "Community question"]
WEEKDAY_PATTERN = {1: [2], 2: [1, 3], 3: [0, 2, 4], 4: [0, 1, 3, 4], 5: [0, 1, 2, 3, 4], 6: [0, 1, 2, 3, 4, 5], 7: list(range(7))}


class SocialRequest(BaseModel):
    business: str = Field("Our store", min_length=1, max_length=100)
    theme: str = Field("new season collection", min_length=1, max_length=120)
    audience: str = "womens_buyers"
    tone: str = Field("friendly", max_length=50)
    offer: str | None = Field(None, max_length=200)
    start_date: date | None = None
    weeks: int = Field(2, ge=1, le=4)
    posts_per_week: int = Field(3, ge=1, le=7)
    channels: list[str] = Field(default_factory=lambda: ["Instagram", "Facebook"], min_length=1, max_length=5)


def schedule_posts(req: SocialRequest) -> list[dict]:
    unknown = [c for c in req.channels if c not in CHANNEL_SLOTS]
    if unknown:
        raise ApiError(422, "unknown_channel", f"Unknown channel(s): {', '.join(unknown)}", {"allowed": list(CHANNEL_SLOTS)})
    start = req.start_date or date.today() + timedelta(days=1)
    start = start + timedelta(days=(7 - start.weekday()) % 7)  # plan whole weeks, from the next Monday
    posts, n = [], 0
    for w in range(req.weeks):
        for day in WEEKDAY_PATTERN[req.posts_per_week]:
            ch = req.channels[n % len(req.channels)]
            time_, formats = CHANNEL_SLOTS[ch]
            d = start + timedelta(weeks=w, days=day)
            posts.append({"week": w + 1, "date": d.isoformat(), "weekday": d.strftime("%a"), "time": time_, "channel": ch,
                          "pillar": PILLARS[n % len(PILLARS)], "format": formats[n % len(formats)]})
            n += 1
    return posts


@router.post("/studio/social-plan")
def social_plan(req: SocialRequest, s: Session = Depends(get_session)):
    a = _audience(_bundle(), req.audience)
    slots = schedule_posts(req)
    p = {**req.model_dump(mode="json"), "audience_label": a["label"], "audience_insight": a["insight"]}
    posts, generator = genai.social_captions(slots, p)
    out = {"posts": posts, "note": "Posting times are general guidelines, not learned from your data."}
    title = f"{req.theme} · {req.weeks}-week plan · {', '.join(req.channels)}"
    return _save(s, "social_plan", title, {**req.model_dump(mode="json"), "audience_label": a["label"]}, out, generator)


@router.get("/studio/drafts")
def list_drafts(kind: str | None = None, limit: int = Query(30, ge=1, le=100), s: Session = Depends(get_session)):
    q = select(ContentDraft).order_by(ContentDraft.id.desc()).limit(limit)
    if kind:
        q = q.where(ContentDraft.kind == kind)
    return [_draft_out(d) for d in s.scalars(q)]


@router.delete("/studio/drafts/{draft_id}")
def delete_draft(draft_id: int, s: Session = Depends(get_session)):
    d = s.get(ContentDraft, draft_id)
    if d is None:
        raise ApiError(404, "unknown_draft", f"Draft {draft_id} not found")
    s.delete(d)
    audit(s, "delete_draft", f"draft:{draft_id}", {})
    s.commit()
    return {"deleted": draft_id}


# ------------------------------------------------------------------ campaign generator
class CampaignRequest(BaseModel):
    business: str = Field("Our store", min_length=1, max_length=100)
    goal: str = Field("Bring past customers back to the website", min_length=1, max_length=200)
    tone: str = Field("friendly", max_length=50)
    offer: str | None = Field(None, max_length=200)
    budget_fraction: float = Field(0.2, gt=0, le=1)
    value_per_response: float = Field(100.0, gt=0, le=1e9)
    cost_per_contact: float = Field(2.0, ge=0, le=1e6)
    holdout_share: float = Field(0.1, ge=0.05, le=0.5)


SEGMENTS = [("both", "Bought both men's and women's items", lambda d: (d.mens == 1) & (d.womens == 1)),
            ("womens", "Bought women's items only", lambda d: d.womens == 1),
            ("mens", "Bought men's items only", lambda d: d.mens == 1),
            ("other", "Other customers", lambda d: np.ones(len(d), bool))]  # checked in order, so segments do not overlap


def _plan_segments(b, plan_id: int, s: Session) -> list[dict]:
    rows = s.execute(select(Recommendation.customer_ref, Recommendation.action, Recommendation.uplift)
                     .where(Recommendation.plan_id == plan_id, Recommendation.action > 0)).all()
    if not rows:
        return []
    idx = np.array([b.holdout_index[r[0]] for r in rows])
    act, upl = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    feats = b.holdout.iloc[idx].reset_index(drop=True)
    taken = np.zeros(len(rows), bool)
    segs = []
    for k in range(1, b.spec.n_arms):
        for sid, label, fn in SEGMENTS:
            m = (act == k) & np.asarray(fn(feats), bool) & ~taken
            taken |= m
            if m.sum():
                segs.append({"id": f"{sid}-{k}", "label": label, "email": b.spec.arm_names[k], "contacts": int(m.sum()),
                             "avg_uplift": float(upl[m].mean()), "insight": f"{upl[m].mean() * 100:+.1f} pts expected extra visit chance"})
    return sorted(segs, key=lambda x: -x["contacts"])


@router.post("/campaigns")
def create_campaign(req: CampaignRequest, s: Session = Depends(get_session)):
    from .main import PlanRequest, _plan_summary, make_plan
    b = _bundle()
    plan = make_plan(s, PlanRequest(dataset=DATASET, source="holdout", budget_fraction=req.budget_fraction,
                                    cost_per_contact=req.cost_per_contact, value_per_response=req.value_per_response))
    s.flush()
    summary = _plan_summary(plan)
    segs = _plan_segments(b, plan.id, s)
    if not segs:
        raise ApiError(422, "no_targets", "With this cost and value no customer is worth contacting. Lower the cost or raise the value.")
    copy, generator = genai.campaign_copy(req.model_dump(), [{k: x[k] for k in ("id", "label", "email", "insight")} for x in segs])
    msgs = {m["id"]: m for m in copy["messages"]}
    contacts = summary["contacts"]
    holdout_n = int(round(contacts * req.holdout_share))
    cost = contacts * req.cost_per_contact
    pred = summary["predicted_incremental"]
    brief = {
        "name": copy["name"], "tagline": copy["tagline"], "goal": req.goal, "business": req.business,
        "audience": {"customers": summary["n_customers"], "contacts": contacts, "by_email": summary["contacts_by_arm"],
                     "not_contacted": summary["n_customers"] - contacts, "groups": summary["groups"]},
        "segments": [{**x, **{k: msgs.get(x["id"], {}).get(k, "") for k in ("subject", "preheader", "body")}} for x in segs],
        "forecast": {"predicted_extra_responses": pred, "refit_range": summary["predicted_incremental_ci90"],
                     "measured_on_holdout": summary["measured"], "expected_profit": summary["expected_profit"],
                     "send_cost": cost, "cost_per_extra_response": (cost / pred) if pred > 0 else None},
        "schedule": [
            {"day": 0, "step": f"Send each segment its e-mail ({contacts:,} contacts). Keep {holdout_n:,} randomly chosen targets un-emailed as a control group."},
            {"day": 3, "step": "Check early visit rates of e-mailed vs control customers."},
            {"day": 7, "step": "Follow-up assistant: due follow-ups for customers who have not visited."},
            {"day": 14, "step": "Measure the real lift: visit rate of e-mailed targets minus the control group. Feed results back for retraining."},
        ],
        "kpis": ["Extra visits caused (e-mailed minus control visit rate × contacts)", "Cost per extra visit",
                 "Unsubscribe rate per segment", "Visits from customers the model chose not to contact (should be near the control rate)"],
        "measurement": (f"A random {req.holdout_share:.0%} of targets is held back so the campaign's true effect can be measured, "
                        f"not just its response rate. The forecast assumes every target is e-mailed, so expect about "
                        f"{req.holdout_share:.0%} fewer extra visits."),
        "compliance": "Send only to customers who opted in to marketing (DPDP Act 2023, TRAI and e-mail rules). Include an unsubscribe link.",
    }
    c = Campaign(name=copy["name"][:200], plan_id=plan.id, goal=req.goal, brief=brief, generator=generator)
    s.add(c)
    s.flush()
    audit(s, "create_campaign", f"campaign:{c.id}", {"plan": plan.id, "generator": generator})
    s.commit()
    return _campaign_out(c)


def _campaign_out(c: Campaign) -> dict:
    return {"id": c.id, "name": c.name, "plan_id": c.plan_id, "goal": c.goal, "brief": c.brief, "generator": c.generator,
            "created_at": iso(c.created_at)}


@router.get("/campaigns")
def list_campaigns(s: Session = Depends(get_session)):
    return [_campaign_out(c) for c in s.scalars(select(Campaign).order_by(Campaign.id.desc()).limit(30))]


@router.get("/campaigns/{campaign_id}")
def get_campaign(campaign_id: int, s: Session = Depends(get_session)):
    c = s.get(Campaign, campaign_id)
    if c is None:
        raise ApiError(404, "unknown_campaign", f"Campaign {campaign_id} not found")
    return _campaign_out(c)


@router.delete("/campaigns/{campaign_id}")
def delete_campaign(campaign_id: int, s: Session = Depends(get_session)):
    c = s.get(Campaign, campaign_id)
    if c is None:
        raise ApiError(404, "unknown_campaign", f"Campaign {campaign_id} not found")
    s.execute(delete(Campaign).where(Campaign.id == campaign_id))
    audit(s, "delete_campaign", f"campaign:{campaign_id}", {})
    s.commit()
    return {"deleted": campaign_id}
