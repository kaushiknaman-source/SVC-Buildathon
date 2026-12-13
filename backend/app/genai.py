"""Text generation for marketing content.

Uses any OpenAI-compatible chat endpoint when configured (all of these have free options):
  Groq            INCREMENTAL_LLM_BASE_URL=https://api.groq.com/openai/v1
  Google Gemini   INCREMENTAL_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
  Ollama (local)  INCREMENTAL_LLM_BASE_URL=http://localhost:11434/v1   (no key needed)
with INCREMENTAL_LLM_MODEL and INCREMENTAL_LLM_API_KEY. Without one, deterministic templates are used and
labelled as such. Prompts contain only segment-level facts and the user's own inputs, never customer rows.
The ML core (who to contact, with which e-mail) never depends on this module.
"""
from __future__ import annotations

import json
import logging
import os
import re

import httpx

from . import settings  # noqa: F401  (loads .env before the variables below are read)

log =logging.getLogger("incremental.genai")

BASE_URL = os.getenv("INCREMENTAL_LLM_BASE_URL", "").rstrip("/")
API_KEY = os.getenv("INCREMENTAL_LLM_API_KEY", "")
MODEL = os.getenv("INCREMENTAL_LLM_MODEL", "")
TIMEOUT = float(os.getenv("INCREMENTAL_LLM_TIMEOUT", "40"))

SYSTEM = (
    "You are a careful marketing copywriter for a small business. Write clear, honest, specific copy. "
    "Never invent prices, discounts, statistics, testimonials or guarantees that the user did not give you. "
    "No fake urgency. Keep claims modest. Always answer with a single JSON object and nothing else."
)


def llm_enabled() -> bool:
    return bool(BASE_URL and MODEL)


def status() -> dict:
    return {"llm_enabled": llm_enabled(), "model": MODEL if llm_enabled() else None,
            "provider": _provider_name() if llm_enabled() else None}


def _provider_name() -> str:
    for key, name in (("groq", "Groq"), ("generativelanguage", "Google Gemini"), ("11434", "Ollama (local)"),
                      ("huggingface", "Hugging Face"), ("openrouter", "OpenRouter")):
        if key in BASE_URL:
            return name
    return "OpenAI-compatible API"


def _extract_json(text: str):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in model output")
    return json.loads(text[start:])


def chat_json(prompt: str, max_tokens: int = 1500) -> tuple[dict | None, str | None]:
    """Ask the configured model for a JSON object. Returns (object, None) or (None, reason)."""
    if not llm_enabled():
        return None, "no AI model configured"
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    body = {"model": MODEL, "temperature": 0.7, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    try:
        r = httpx.post(f"{BASE_URL}/chat/completions", headers=headers, json=body, timeout=TIMEOUT)
        if r.status_code != 200:
            return None, f"AI model returned HTTP {r.status_code}"
        content = r.json()["choices"][0]["message"]["content"]
        out = _extract_json(content)
        return (out, None) if isinstance(out, dict) else (None, "AI model returned an unexpected format")
    except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as e:
        log.warning("LLM call failed: %s", e)
        return None, "AI model unavailable"


def generator_label(used_llm: bool, reason: str | None) -> str:
    if used_llm:
        return f"llm:{MODEL}"
    return "template" if reason in (None, "no AI model configured") else f"template ({reason})"


def _clean(s, limit: int = 4000) -> str:
    return str(s or "").strip()[:limit]


def _str_list(v, n: int, limit: int = 300) -> list[str]:
    if not isinstance(v, list):
        return []
    return [_clean(x, limit) for x in v if str(x).strip()][:n]


# ----------------------------------------------------------------------------- content assistant
CONTENT_TYPES = {
    "email": "Marketing e-mail",
    "ad": "Ad copy",
    "product": "Product description",
    "blog": "Blog post outline",
}


def content(kind: str, p: dict) -> tuple[dict, str]:
    """p: business, product, audience_label, audience_insight, goal, tone, offer, notes."""
    if kind not in CONTENT_TYPES:
        raise ValueError(kind)
    prompt = (
        f"Write a {CONTENT_TYPES[kind].lower()} for {p['business']}.\n"
        f"Product or collection: {p['product']}\nAudience: {p['audience_label']}\n"
        f"What our uplift model measured for this audience: {p['audience_insight']}\n"
        f"Goal: {p['goal']}\nTone: {p['tone']}\nOffer (use exactly, or none if empty): {p.get('offer') or 'none'}\n"
        f"Extra notes from the marketer: {p.get('notes') or 'none'}\n"
        'Return JSON: {"title": headline or subject line, "body": the main text (use \\n for new lines), '
        '"variants": [2 alternative headlines or subject lines], "cta": call to action, "hashtags": [up to 5, only for ad copy]}'
    )
    out, reason = chat_json(prompt)
    if out:
        return {"title": _clean(out.get("title"), 200), "body": _clean(out.get("body")),
                "variants": _str_list(out.get("variants"), 3, 200), "cta": _clean(out.get("cta"), 120),
                "hashtags": _str_list(out.get("hashtags"), 5, 40)}, generator_label(True, None)
    return _content_template(kind, p), generator_label(False, reason)


def _offer_line(p: dict) -> str:
    return f" {p['offer'].strip().rstrip('.')}." if p.get("offer") else ""


def _content_template(kind: str, p: dict) -> dict:
    biz, prod, aud, goal = p["business"], p["product"], p["audience_label"].lower(), p["goal"].lower()
    offer = _offer_line(p)
    if kind == "email":
        return {
            "title": f"New in our {prod}: picked for you",
            "body": (f"Hi there,\n\nWe have just refreshed our {prod} and thought of you first.{offer}\n\n"
                     f"Take a look at what's new, save your favourites, and come back whenever suits you.\n\n"
                     f"Thanks for shopping with us,\nThe team at {biz}"),
            "variants": [f"Your first look at our {prod}", f"Fresh picks from {biz}"],
            "cta": f"Browse the {prod}", "hashtags": [],
        }
    if kind == "ad":
        return {
            "title": f"Now in store: our {prod}",
            "body": f"Discover our {prod} at {biz}.{offer} Chosen with {aud} in mind.",
            "variants": [f"{biz}: {prod}", f"See what's in our {prod}"],
            "cta": "Shop now", "hashtags": [f"#{re.sub(r'[^A-Za-z0-9]', '', biz)}", "#NewIn", "#ShopLocal"],
        }
    if kind == "product":
        return {
            "title": f"{prod.title()} from {biz}",
            "body": (f"Our {prod} is chosen for everyday use and easy to pair with what you already own.{offer}\n\n"
                     f"- Selected with {aud} in mind\n- Easy returns and helpful support\n- Available online and in store"),
            "variants": [f"Meet the {prod}", f"Everyday {prod}, done well"],
            "cta": "Add to cart", "hashtags": [],
        }
    return {  # blog outline
        "title": f"How to get the most from our {prod}",
        "body": (f"1. Introduction: why {aud} keep coming back\n2. What's new in the {prod} this season\n"
                 f"3. Three ways to style or use it\n4. Care and practical tips\n5. Wrap-up: {goal}{offer}"),
        "variants": [f"A short guide to the {prod}", f"{prod.title()}: what's new and how to use it"],
        "cta": f"Read more on the {biz} blog", "hashtags": [],
    }


# ----------------------------------------------------------------------------- social media planner
def social_captions(posts: list[dict], p: dict) -> tuple[list[dict], str]:
    """posts: scheduled slots (date, channel, pillar, format). Adds caption + hashtags to each."""
    slots = [{"i": i, "channel": s["channel"], "pillar": s["pillar"], "format": s["format"]} for i, s in enumerate(posts)]
    prompt = (
        f"Plan social media captions for {p['business']}. Theme: {p['theme']}. Audience: {p['audience_label']} "
        f"({p['audience_insight']}). Tone: {p['tone']}. Offer (use exactly or ignore): {p.get('offer') or 'none'}.\n"
        f"Write one caption per slot, suited to the channel and content pillar, under 60 words each, max 4 hashtags.\n"
        f"Slots: {json.dumps(slots)}\n"
        'Return JSON: {"posts": [{"i": slot number, "caption": text, "hashtags": [..]}]}'
    )
    out, reason = chat_json(prompt, max_tokens=3000)
    by_i = {}
    if out and isinstance(out.get("posts"), list):
        for x in out["posts"]:
            if isinstance(x, dict) and isinstance(x.get("i"), int):
                by_i[x["i"]] = x
    used = bool(by_i) and len(by_i) >= len(posts) * 0.8
    result = []
    for i, s in enumerate(posts):
        x = by_i.get(i) if used else None
        if x:
            result.append({**s, "caption": _clean(x.get("caption"), 600), "hashtags": _str_list(x.get("hashtags"), 4, 40)})
        else:
            result.append({**s, **_social_template(s, p)})
    return result, generator_label(used, None if used else (reason or "AI model returned incomplete posts"))


PILLAR_TEMPLATES = {
    "Product spotlight": "Spotlight: {theme}. Here is one piece we love from our latest range, and why customers pick it.{offer}",
    "Behind the scenes": "A look behind the scenes at {biz}: how we choose what goes into our {theme} range.",
    "Customer tips": "Quick tip: three easy ways to make the most of our {theme}. Which one will you try first?",
    "Offer or update": "Update from {biz}: our {theme} range has new arrivals.{offer} See what's new.",
    "Community question": "Question for you: what do you look for first in {theme}? Tell us in the comments.",
}


def _social_template(s: dict, p: dict) -> dict:
    text = PILLAR_TEMPLATES.get(s["pillar"], PILLAR_TEMPLATES["Product spotlight"]).format(
        theme=p["theme"], biz=p["business"], offer=_offer_line(p))
    tag = re.sub(r"[^A-Za-z0-9]", "", p["business"]) or "Brand"
    return {"caption": text, "hashtags": [f"#{tag}", f"#{re.sub(r'[^A-Za-z0-9]', '', p['theme'].title())[:30]}"]}


# ----------------------------------------------------------------------------- follow-up assistant
def follow_up_message(p: dict) -> tuple[dict, str]:
    """p: business, previous_line, next_line (e.g. "women's"), same_line, days_since, reason, tone."""
    prompt = (
        f"Write a short, polite follow-up marketing e-mail for {p['business']}. {p['days_since']} days ago the customer "
        f"received our e-mail about the {p['previous_line']} range and has not visited yet. This follow-up is about the "
        f"{p['next_line']} range. Why (from our uplift model): {p['reason']}. Tone: {p['tone']}. Under 90 words, one clear "
        f"call to action, include an easy way to unsubscribe.\n"
        'Return JSON: {"subject": text, "body": text with \\n for new lines}'
    )
    out, reason = chat_json(prompt, max_tokens=500)
    if out and out.get("body"):
        return {"subject": _clean(out.get("subject"), 200), "body": _clean(out.get("body"), 2000)}, generator_label(True, None)
    biz, nxt = p["business"], p["next_line"]
    if p.get("same_line"):
        subject = f"A quick reminder from {biz}"
        middle = f"Just a reminder that our {nxt} range has new arrivals this season. Have a look when you have a minute."
    else:
        subject = f"Something different from {biz}: our {nxt} range"
        middle = (f"A few days ago we wrote to you about our {p['previous_line']} range. You might also like what's new "
                  f"in our {nxt} range. Have a look when you have a minute.")
    return {"subject": subject,
            "body": (f"Hi there,\n\n{middle}\n\nThanks,\nThe team at {biz}\n\n"
                     f"Not interested? Reply STOP or use the unsubscribe link and we will not e-mail you about this again.")}, \
        generator_label(False, reason)


# ----------------------------------------------------------------------------- campaign generator
def campaign_copy(p: dict, segments: list[dict]) -> tuple[dict, str]:
    """p: business, goal, tone, offer. segments: [{id, label, email, insight}]. Returns name, tagline and per-segment copy."""
    prompt = (
        f"Create campaign copy for {p['business']}. Goal: {p['goal']}. Tone: {p['tone']}. "
        f"Offer (use exactly or none): {p.get('offer') or 'none'}.\n"
        f"Our uplift model chose these audience segments and the e-mail to send each one:\n{json.dumps(segments)}\n"
        "For each segment write a subject line, a preheader and an e-mail body under 120 words that fits the chosen e-mail.\n"
        'Return JSON: {"name": campaign name, "tagline": one line, "messages": [{"id": segment id, "subject": .., '
        '"preheader": .., "body": text with \\n}]}'
    )
    out, reason = chat_json(prompt, max_tokens=2500)
    msgs = {}
    if out and isinstance(out.get("messages"), list):
        msgs = {m.get("id"): m for m in out["messages"] if isinstance(m, dict)}
    used = bool(out) and all(s["id"] in msgs for s in segments)
    result = {"name": _clean(out.get("name"), 120) if used else f"{p['business']}: {p['goal']}",
              "tagline": _clean(out.get("tagline"), 200) if used else "The right e-mail for each customer, and none for those it would not move.",
              "messages": []}
    for s in segments:
        m = msgs.get(s["id"]) if used else None
        if m:
            result["messages"].append({"id": s["id"], "subject": _clean(m.get("subject"), 200),
                                       "preheader": _clean(m.get("preheader"), 200), "body": _clean(m.get("body"), 3000)})
        else:
            result["messages"].append({"id": s["id"], **_campaign_template(s, p)})
    return result, generator_label(used, None if used else (reason or "AI model returned incomplete copy"))


def _campaign_template(s: dict, p: dict) -> dict:
    """Template copy that adapts to the segment (bought this line, the other line, both, or neither)."""
    line = "women's" if "women" in s["email"].lower() else "men's"
    other = "men's" if line == "women's" else "women's"
    seg = s["id"].split("-")[0]  # both / womens / mens / other
    bought_line = (seg == "womens" and line == "women's") or (seg == "mens" and line == "men's")
    if seg == "both":
        subject, pre = f"New in our {line} range this season", "A first look, picked for you"
        opening = f"You have shopped both our men's and women's ranges. This time we wanted to show you what's new in our {line} range."
    elif bought_line:
        subject, pre = f"Your first look at our new {line} range", f"New arrivals in the range you shop"
        opening = f"As someone who has shopped our {line} range, here is a first look at the new arrivals."
    elif seg in ("womens", "mens"):
        subject, pre = f"Something new: our {line} range", f"A change from the {other} range"
        opening = f"You usually shop our {other} range, so here is something a little different: new arrivals in our {line} range."
    else:
        subject, pre = f"New this season in our {line} range", "Fresh picks for you"
        opening = f"Our {line} range has new arrivals this season that we think you will like."
    return {"subject": subject, "preheader": pre,
            "body": (f"Hi there,\n\n{opening}{_offer_line(p)}\n\nHave a look at what's new whenever suits you.\n\n"
                     f"Thanks,\nThe team at {p['business']}\n\nYou can unsubscribe at any time.")}
