# SHL Conversational Assessment Recommender

Take-home for SHL Labs — AI Intern role.

A stateless FastAPI service that helps recruiters find the right SHL assessments through conversation. Clarifies vague requests, recommends grounded shortlists from the SHL catalog, supports refinement and comparison, and refuses anything off-topic.

## Architecture

```
data/catalog.json       <- scraped SHL Individual Test Solutions
        ↓
app/catalog.py          <- TF-IDF index + re-ranking
        ↓
app/agent.py            <- single LLM call per turn (intent + grounded names)
        ↓
app/main.py             <- FastAPI: /health, /chat
        ↓
                         schema validation + hallucination filter
```

**Why TF-IDF instead of embeddings?** Deterministic, instant cold-start, no API quota, and assessment descriptions are keyword-dense — TF-IDF + light re-ranking matches semantic search at a fraction of the complexity. The interface in `catalog.search()` is swap-ready if you want to upgrade.

**Why one LLM call per turn?** Latency budget is 30 s. A multi-call agent loop wastes that. The single call gets full history + retrieved candidates + strict schema instructions, and picks one of four intents: CLARIFY / RECOMMEND / COMPARE / REFUSE.

**Hallucination defense.** Three layers:
1. Prompt instructs the LLM to only name items from "RETRIEVED CANDIDATES".
2. JSON-mode forces structured output.
3. `_sanitize_recommendations()` in `main.py` drops any name that's not in the catalog. URL and test_type are always taken from the catalog, never the model.

## Setup

```bash
# 1. Install
pip install -r requirements.txt

# 2. Get a free Groq API key (https://console.groq.com)
export GROQ_API_KEY=gsk_...

# 3. Scrape the SHL catalog (one-time)
python scripts/scrape_catalog.py
# This writes data/catalog.json. Without it, the app falls back to a 10-item seed catalog.

# 4. Run locally
uvicorn app.main:app --reload --port 8000
```

## API

### `GET /health`
```json
{"status": "ok"}
```

### `POST /chat`
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```
Response:
```json
{
  "reply": "Got it. Here are 5 assessments that fit a mid-level Java dev with stakeholder needs.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r",       "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

`recommendations` is `[]` while clarifying or refusing; 1–10 items when committed.
`end_of_conversation` is true only when the task is complete.

## Evaluation

Place the 10 conversation traces from the assignment in `./traces/` and run:
```bash
uvicorn app.main:app --port 8000 &
python scripts/eval_traces.py --traces ./traces --api http://localhost:8000
```
Reports per-trace Recall@10 and schema-pass rate.

## Tests
```bash
pytest tests/
```

## Deploy (Render free tier)

1. Push to GitHub.
2. Render → New Web Service → connect repo → it picks up `render.yaml`.
3. Add `GROQ_API_KEY` env var.
4. Endpoint goes live at `https://<service>.onrender.com`. First `/health` may cold-start ~60 s.

For Railway/Fly: `Procfile` covers it.

## What I'd improve with more time

- Replace TF-IDF with hybrid (BM25 + bge-small embeddings) once catalog hits 500+ items.
- Add a tiny query-rewriting step that normalizes job descriptions to canonical role+seniority before retrieval.
- Cache the LLM response on identical message histories (the evaluator may replay).
- Add probe-style integration tests for each behavior (off-topic, vague turn 1, refinement, compare).
