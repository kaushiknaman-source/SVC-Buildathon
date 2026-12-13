---
title: Incremental
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: AI marketing that targets the customers a message moves
---

# Incremental: public demo

AI-powered marketing platform (SVC Buildathon 2026, Problem Statement 02, team acoustic brainrots).
It decides **who to contact and with which message** by the extra response each message causes (uplift
modelling), evaluated on a locked, held-out slice of a real randomised e-mail experiment.

Features: business dashboard, lead management with AI lead scoring, follow-up assistant, campaign planner,
AI campaign generator, content marketing assistant, social media content planner, and the model evidence
(Model lab).

This is a **read-only public demo**: customer uploads are switched off, data is shared between visitors and
resets when the Space restarts. Leads are the 12,800 anonymised held-out customers of the Hillstrom
experiment.

Source code, documentation and results: https://github.com/kaushiknaman-source/SVC-Buildathon

Optional AI writing: set the Space secrets `INCREMENTAL_LLM_BASE_URL`, `INCREMENTAL_LLM_MODEL` and
`INCREMENTAL_LLM_API_KEY` to any free OpenAI-compatible model (for example Groq or Google Gemini).
Without them, drafts come from clearly labelled templates.
