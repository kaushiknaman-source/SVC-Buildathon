"""Text generation: OpenAI-compatible calls (simulated server, no network) and the template fallback."""
import json

import httpx
import pytest

from backend.app import genai

P = {"business": "Asha Fashions", "product": "summer range", "audience_label": "Bought women's items only",
     "audience_insight": "Women's email: +7.5 pts predicted", "goal": "bring customers back", "tone": "friendly", "offer": ""}


class FakeResponse:
    def __init__(self, status, content):
        self.status_code = status
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


@pytest.fixture
def llm_on(monkeypatch):
    monkeypatch.setattr(genai, "BASE_URL", "https://api.example.test/v1")
    monkeypatch.setattr(genai, "MODEL", "test-model")
    monkeypatch.setattr(genai, "API_KEY", "secret")
    calls = []

    def install(status=200, content=None, exc=None):
        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append({"url": url, "headers": headers, "body": json})
            if exc:
                raise exc
            return FakeResponse(status, content)
        monkeypatch.setattr(genai.httpx, "post", fake_post)
        return calls
    return install


def test_templates_when_no_model(monkeypatch):
    monkeypatch.setattr(genai, "BASE_URL", "")
    monkeypatch.setattr(genai, "MODEL", "")
    assert genai.status()["llm_enabled"] is False
    for kind in genai.CONTENT_TYPES:
        out, gen = genai.content(kind, P)
        assert gen == "template" and out["title"] and out["body"]


def test_llm_content_and_request_shape(llm_on):
    calls = llm_on(content=json.dumps({"title": "Summer is here", "body": "Hi!\nNew pieces.", "variants": ["A", "B"],
                                       "cta": "Shop", "hashtags": []}))
    out, gen = genai.content("email", P)
    assert gen == "llm:test-model" and out["title"] == "Summer is here" and out["variants"] == ["A", "B"]
    req = calls[0]
    assert req["url"] == "https://api.example.test/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer secret"
    prompt = req["body"]["messages"][1]["content"]
    assert "Asha Fashions" in prompt and "C00" not in prompt  # audience facts only, never customer refs


def test_llm_json_inside_code_fence(llm_on):
    llm_on(content='Here you go:\n```json\n{"title": "T", "body": "B", "variants": [], "cta": "C"}\n```')
    out, gen = genai.content("ad", P)
    assert gen.startswith("llm:") and out["title"] == "T"


@pytest.mark.parametrize("kwargs, reason", [
    ({"status": 500, "content": ""}, "HTTP 500"),
    ({"content": "not json at all"}, "unavailable"),
    ({"exc": httpx.ConnectError("down")}, "unavailable"),
])
def test_llm_failure_falls_back_to_template(llm_on, kwargs, reason):
    llm_on(**kwargs)
    out, gen = genai.content("email", P)
    assert gen.startswith("template (") and reason in gen and out["body"]


def test_social_captions_partial_llm_output_falls_back(llm_on):
    slots = [{"channel": "Instagram", "pillar": "Customer tips", "format": "Reel"} for _ in range(5)]
    llm_on(content=json.dumps({"posts": [{"i": 0, "caption": "only one", "hashtags": []}]}))
    posts, gen = genai.social_captions(slots, {**P, "theme": "summer"})
    assert gen.startswith("template") and all(p["caption"] for p in posts)


def test_campaign_copy_needs_every_segment(llm_on):
    segs = [{"id": "womens-2", "label": "W", "email": "Women's email", "insight": "+8"},
            {"id": "mens-1", "label": "M", "email": "Men's email", "insight": "+9"}]
    llm_on(content=json.dumps({"name": "N", "tagline": "T", "messages": [
        {"id": "womens-2", "subject": "s1", "preheader": "p1", "body": "b1"},
        {"id": "mens-1", "subject": "s2", "preheader": "p2", "body": "b2"}]}))
    out, gen = genai.campaign_copy({**P, "goal": "g"}, segs)
    assert gen.startswith("llm:") and [m["subject"] for m in out["messages"]] == ["s1", "s2"]
    llm_on(content=json.dumps({"name": "N", "messages": [{"id": "womens-2", "subject": "s1", "body": "b1"}]}))
    out, gen = genai.campaign_copy({**P, "goal": "g"}, segs)
    assert gen.startswith("template") and len(out["messages"]) == 2


def test_offer_is_used_verbatim_in_templates(monkeypatch):
    monkeypatch.setattr(genai, "MODEL", "")
    out, _ = genai.content("email", {**P, "offer": "Free delivery this week"})
    assert "Free delivery this week" in out["body"]
    out, _ = genai.content("email", P)
    assert "%" not in out["body"] and "discount" not in out["body"].lower()  # never invents offers
