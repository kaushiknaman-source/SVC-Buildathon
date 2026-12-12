"""API tests against the real trained Hillstrom artefacts (skipped if the model has not been trained)."""
import io

import pytest
from fastapi.testclient import TestClient

from ml.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "hillstrom" / "visit" / "champion.json").exists(),
                                reason="run `python -m ml.cli all --dataset hillstrom` first")

KEY = "test-key-123"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from backend.app import db, settings
    settings.API_KEY = KEY
    eng = db.make_engine(tmp_path_factory.mktemp("db") / "test.db")
    db.SessionLocal.configure(bind=eng)
    db.init_db(eng)
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_datasets_and_profile(client):
    ds = {d["name"]: d for d in client.get("/api/datasets").json()}
    assert "visit" in ds["hillstrom"]["trained_outcomes"]
    prof = client.get("/api/datasets/hillstrom/profile").json()
    assert prof["n_rows"] == 64000
    assert sum(a["n"] for a in prof["arms"]) == 64000


def test_unknown_dataset_404(client):
    r = client.get("/api/datasets/nope/profile")
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_dataset"


def test_evaluation(client):
    ev = client.get("/api/models/hillstrom/evaluation").json()
    assert ev["test"]["n_test"] == 12800
    assert ev["test"]["n_test_evaluations"] == 1
    assert {"random", "propensity", "transformed_outcome"} <= set(ev["test"]["learners"])


def test_plan_lifecycle(client):
    r = client.post("/api/plans", json={"dataset": "hillstrom", "budget_fraction": 0.2, "cost_per_contact": 0, "value_per_response": 1})
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["contacts"] <= round(12800 * 0.2)
    assert plan["measured"] is not None and len(plan["strategy_comparison"]) >= 4
    pid = plan["id"]

    recs = client.get(f"/api/plans/{pid}/recommendations", params={"contacted": True}).json()
    assert recs["total"] == plan["contacts"]
    ref = recs["items"][0]["customer_ref"]
    detail = client.get(f"/api/plans/{pid}/customers/{ref}").json()
    assert len(detail["drivers"]) > 0 and len(detail["arms"]) == 2

    assert client.get(f"/api/plans/{pid}/export").status_code == 409            # not approved yet
    assert client.post(f"/api/plans/{pid}/approve", json={"approved_by": "x"}).status_code == 401  # no key
    ok = client.post(f"/api/plans/{pid}/approve", json={"approved_by": "Tester"}, headers={"X-API-Key": KEY})
    assert ok.status_code == 200 and ok.json()["status"] == "approved"
    assert client.post(f"/api/plans/{pid}/approve", json={"approved_by": "Tester"}, headers={"X-API-Key": KEY}).status_code == 409
    csv = client.get(f"/api/plans/{pid}/export")
    assert csv.status_code == 200 and csv.text.startswith("customer_ref,send")
    assert len(csv.text.strip().splitlines()) == plan["contacts"] + 1
    actions = [a["action"] for a in client.get("/api/audit").json()]
    assert {"create_plan", "approve_plan", "export_plan"} <= set(actions)


def test_budget_respected_with_costs(client):
    # with a cost per contact larger than any plausible gain, nobody should be contacted
    r = client.post("/api/plans", json={"dataset": "hillstrom", "budget_fraction": 0.5, "cost_per_contact": 100, "value_per_response": 1})
    assert r.json()["contacts"] == 0


def test_plan_validation(client):
    r = client.post("/api/plans", json={"dataset": "hillstrom", "budget_fraction": 1.5})
    assert r.status_code == 422


def test_upload_rejects_pii_and_scores_valid_file(client):
    bad = "recency,history,mens,womens,zip_code,newbie,channel,email\n1,10,1,0,Urban,0,Web,a@b.c\n"
    r = client.post("/api/uploads", files={"file": ("c.csv", bad, "text/csv")}, headers={"X-API-Key": KEY})
    assert r.status_code == 422 and r.json()["error"]["code"] == "pii_columns"
    missing = "recency,history\n1,10\n"
    r = client.post("/api/uploads", files={"file": ("c.csv", missing, "text/csv")}, headers={"X-API-Key": KEY})
    assert r.json()["error"]["code"] == "missing_columns"
    good = "recency,history,mens,womens,zip_code,newbie,channel\n" + "\n".join(
        f"{i % 12 + 1},{50 + i * 7},{i % 2},{(i + 1) % 2},Urban,{i % 2},Web" for i in range(40))
    r = client.post("/api/uploads", files={"file": ("c.csv", good, "text/csv")}, headers={"X-API-Key": KEY})
    assert r.status_code == 200 and r.json()["n_rows"] == 40
    plan = client.post("/api/plans", json={"dataset": "hillstrom", "source": f"upload:{r.json()['id']}", "budget_fraction": 0.5}).json()
    assert plan["n_customers"] == 40 and plan["measured"] is None


def test_write_requires_key(client):
    r = client.post("/api/uploads", files={"file": ("c.csv", io.BytesIO(b"a\n1\n"), "text/csv")})
    assert r.status_code == 401
