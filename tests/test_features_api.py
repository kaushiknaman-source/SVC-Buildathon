"""API tests for lead management, lead scoring, follow-ups, content studio, campaigns, dashboard and demo mode."""
import pytest
from fastapi.testclient import TestClient

from ml.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "hillstrom" / "visit" / "champion.json").exists(),
                                reason="run `python -m ml.cli all --dataset hillstrom` first")
KEY = "test-key-123"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from backend.app import db, genai, settings
    settings.API_KEY = KEY
    genai.BASE_URL, genai.MODEL = "", ""  # templates only: no network in tests
    eng = db.make_engine(tmp_path_factory.mktemp("db") / "features.db")
    db.SessionLocal.configure(bind=eng)
    db.init_db(eng)
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_lead_scoring_and_tiers(client):
    meta = client.get("/api/leads/meta").json()
    assert meta["n_leads"] == 12800 and sum(meta["tier_counts"].values()) == 12800
    leads = client.get("/api/leads", params={"size": 50}).json()
    ups = [l["uplift"] for l in leads["items"]]
    assert ups == sorted(ups, reverse=True), "default order is by extra response"
    first = leads["items"][0]
    assert first["tier"] == "A" and 0 <= first["response_score"] <= 1
    assert abs(first["response_score"] - (first["p_no_contact"] + first["uplift"])) < 1e-9  # one consistent model
    assert client.get("/api/leads", params={"tier": "D"}).json()["total"] == meta["tier_counts"]["D"]
    assert client.get("/api/leads", params={"q": first["customer_ref"]}).json()["total"] == 1


def test_lead_update_timeline_and_validation(client):
    ref = client.get("/api/leads", params={"size": 1, "sort": "ref"}).json()["items"][0]["customer_ref"]
    r = client.patch(f"/api/leads/{ref}", json={"contacted_with": 2, "owner": "Asha", "note": "Asked for sizes", "follow_up_in_days": 0})
    d = r.json()
    assert r.status_code == 200 and d["status"] == "contacted" and d["owner"] == "Asha"
    assert {e["kind"] for e in d["events"]} >= {"contacted", "note", "owner", "follow_up_scheduled"}
    assert d["next_action"]["action"] in ("follow_up", "stop")
    assert client.patch(f"/api/leads/{ref}", json={"status": "bogus"}).status_code == 422
    assert client.get("/api/leads/NOPE123").status_code == 404
    assert client.get("/api/leads", params={"status": "contacted"}).json()["total"] >= 1


def test_follow_up_cycle(client):
    ref = client.get("/api/leads", params={"size": 1}).json()["items"][0]["customer_ref"]
    client.patch(f"/api/leads/{ref}", json={"contacted_with": 1, "follow_up_in_days": 0})
    due = client.get("/api/follow-ups").json()
    assert ref in [x["customer_ref"] for x in due["items"]]
    draft = client.post(f"/api/follow-ups/{ref}/draft", json={"business": "Asha Fashions"}).json()
    assert draft["generator"] == "template" and "Asha Fashions" in draft["output"]["body"] and "unsubscribe" in draft["output"]["body"].lower()
    for _ in range(2):
        d = client.post(f"/api/follow-ups/{ref}/done", json={"outcome": "sent", "arm": 2, "next_in_days": 0}).json()
    assert d["follow_ups_sent"] == 2 and d["next_follow_up"] is None  # capped at 2 follow-ups
    assert d["next_action"]["action"] == "stop"
    d = client.post(f"/api/follow-ups/{ref}/done", json={"outcome": "responded"}).json()
    assert d["status"] == "responded"


def test_plan_pipeline_requires_approval(client):
    plan = client.post("/api/plans", json={"budget_fraction": 0.05, "cost_per_contact": 2, "value_per_response": 100}).json()
    assert client.post(f"/api/plans/{plan['id']}/pipeline", json={}).status_code == 409
    client.post(f"/api/plans/{plan['id']}/approve", json={"approved_by": "T"}, headers={"X-API-Key": KEY})
    r = client.post(f"/api/plans/{plan['id']}/pipeline", json={"follow_up_in_days": 7}).json()
    assert 0 < r["added"] <= plan["contacts"]
    assert client.get("/api/follow-ups", params={"when": "upcoming"}).json()["counts"]["upcoming"] >= r["added"]


def test_content_studio(client):
    aud = client.get("/api/studio/audiences").json()["audiences"]
    w = next(a for a in aud if a["id"] == "womens_buyers")
    assert w["n_holdout"] > 0 and len(w["effects"]) == 2 and w["best_email"] in ("Men's email", "Women's email")
    for kind in ("email", "ad", "product", "blog"):
        r = client.post("/api/studio/content", json={"kind": kind, "audience": "womens_buyers", "offer": "Free delivery"})
        assert r.status_code == 200 and r.json()["output"]["title"]
    assert client.post("/api/studio/content", json={"kind": "poem"}).status_code == 422
    assert client.post("/api/studio/content", json={"audience": "nobody"}).status_code == 422
    plan = client.post("/api/studio/social-plan", json={"weeks": 2, "posts_per_week": 3, "channels": ["Instagram", "LinkedIn"],
                                                         "start_date": "2026-12-16"}).json()
    posts = plan["output"]["posts"]
    assert len(posts) == 6 and posts[0]["date"] == "2026-12-21" and {p["channel"] for p in posts} == {"Instagram", "LinkedIn"}
    assert all(p["caption"] for p in posts)
    assert client.post("/api/studio/social-plan", json={"channels": ["MySpace"]}).status_code == 422
    drafts = client.get("/api/studio/drafts").json()
    assert len(drafts) >= 5
    assert client.delete(f"/api/studio/drafts/{drafts[0]['id']}").status_code == 200
    assert client.delete(f"/api/studio/drafts/{drafts[0]['id']}").status_code == 404


def test_campaign_generator(client):
    c = client.post("/api/campaigns", json={"budget_fraction": 0.2, "business": "Asha Fashions", "offer": "Free delivery"}).json()
    b = c["brief"]
    assert b["audience"]["contacts"] == sum(s["contacts"] for s in b["segments"])
    assert all(s["subject"] and s["body"] for s in b["segments"])
    assert len({s["id"] for s in b["segments"]}) == len(b["segments"])
    assert b["forecast"]["measured_on_holdout"] is not None and "control" in b["schedule"][0]["step"]
    assert client.get(f"/api/campaigns/{c['id']}").json()["name"] == c["name"]
    r = client.post("/api/campaigns", json={"cost_per_contact": 1000, "value_per_response": 1})
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_targets"


def test_dashboard(client):
    d = client.get("/api/dashboard").json()
    assert d["leads"]["total"] == 12800 and sum(d["leads"]["by_status"].values()) == 12800
    assert d["leads"]["by_status"]["contacted"] >= 1 and d["campaigns"] >= 1 and d["drafts"] >= 4
    assert d["model"]["champion"] in d["model"]["qini"]


def test_upload_category_validation(client):
    head = "recency,history,mens,womens,zip_code,newbie,channel\n"
    r = client.post("/api/uploads", files={"file": ("c.csv", head + "1,10,1,0,Moon,0,Web\n", "text/csv")}, headers={"X-API-Key": KEY})
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_category"
    r = client.post("/api/uploads", files={"file": ("c.csv", head + "1,10,1,0,suburban,0,web\n", "text/csv")}, headers={"X-API-Key": KEY})
    assert r.status_code == 200  # case-insensitive, and "Suburban" maps to the source spelling
    r = client.post("/api/uploads", files={"file": ("c.csv", head, "text/csv")}, headers={"X-API-Key": KEY})
    assert r.json()["error"]["code"] == "empty_file"
    r = client.post("/api/uploads", files={"file": ("c.csv", head + "1,10,3,0,Urban,0,Web\n", "text/csv")}, headers={"X-API-Key": KEY})
    assert r.json()["error"]["code"] == "bad_value"


def test_demo_mode(client, monkeypatch):
    from backend.app import settings
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "MAX_PLANS_KEPT", 3)
    cfg = client.get("/api/config").json()
    assert cfg["demo_mode"] and not cfg["uploads_enabled"] and not cfg["api_key_required"]
    r = client.post("/api/uploads", files={"file": ("c.csv", "a\n1\n", "text/csv")}, headers={"X-API-Key": KEY})
    assert r.status_code == 403 and r.json()["error"]["code"] == "demo_mode"
    ids = [client.post("/api/plans", json={"budget_fraction": 0.1}).json()["id"] for _ in range(5)]
    assert client.post(f"/api/plans/{ids[-1]}/approve", json={"approved_by": "Visitor"}).status_code == 200  # no key in the demo
    assert client.get(f"/api/plans/{ids[0]}").status_code == 404  # pruned
    assert client.get(f"/api/plans/{ids[-1]}").status_code == 200
