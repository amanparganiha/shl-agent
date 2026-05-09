# Approach Document — SHL Conversational Assessment Recommender

**Author:** Aman Parganiha
**Stack:** FastAPI · Groq (Llama 3.3 70B) · scikit-learn TF-IDF · Render

---

## Problem decomposition

The task has four sub-problems that often get conflated: (1) acquire and structure the SHL Individual Test Solutions catalog, (2) retrieve relevant items from a free-form conversation, (3) decide per turn whether to clarify, recommend, refine, compare, or refuse, and (4) keep the system schema-stable across non-deterministic dialogue. I treated these as four independent layers so each could be tested and swapped.

## Catalog & retrieval

I scrape the public SHL catalog (`?type=1` filter restricts to Individual Test Solutions) into a single `data/catalog.json`. Each row carries name, URL, test_type, description, job levels, languages, duration, and remote/adaptive flags. The agent only sees catalog-derived data — names, URLs, and test_type returned to the user are looked up from this file, never produced by the LLM.

For retrieval I chose **TF-IDF (1–2 grams) + light hand-tuned re-ranking** over a vector store. Three reasons: (a) the catalog is on the order of 100s of items where TF-IDF is competitive with embeddings, (b) it has zero cold-start cost on a free-tier host (no model download, no API quota), and (c) it is easy to defend in an interview — every ranking decision is inspectable. The re-ranker adds small additive boosts when the query mentions a test-type keyword family ("personality" → boost type P, "Java/Python/SQL" → boost type K, "reasoning" → boost type A) and when the user query overlaps tokens with an item's name. Empirically this fixes the obvious "Java developer → no Java tests in top 10" failure mode that pure TF-IDF can produce when descriptions are short. The interface is a single `search(query, k)` so a future swap to BGE/e5 + FAISS is one file change.

## Agent design

I deliberately kept the agent to **one LLM call per turn**. The 30-second per-call budget plus 8-turn conversation cap rules out multi-step planner-executor loops. The single call receives: (1) the system prompt with rules, (2) the full conversation history, (3) a "RETRIEVED CANDIDATES" block of the top-20 catalog hits, and (4) a budget-pressure note when ≥6 turns have elapsed. It must return JSON with one of four intents: `CLARIFY`, `RECOMMEND`, `COMPARE`, or `REFUSE`.

Three design decisions that matter:

- **Retrieve before generation, every turn.** The retrieval query is the concatenation of all user turns (assistant turns excluded — they tend to repeat the user's words back and inflate the query). This means the retrieved set evolves as the user adds constraints, which is exactly what enables refinement without restarting.
- **Tell the LLM the budget is running out.** Without this, the agent would happily ask a third or fourth clarifying question. With it, the model commits to a shortlist by turn 6–7. This single instruction was the biggest behavior-probe win in local testing.
- **Force JSON-mode with a fixed schema.** Groq's `response_format={"type":"json_object"}` plus a sample schema in the system prompt eliminates parsing errors. A regex fallback handles the rare case where the model wraps JSON in prose.

## Hallucination defense (three layers)

This was the failure mode I worried about most given the spec's emphasis on grounding. (1) The prompt instructs the LLM to only name items present in RETRIEVED CANDIDATES. (2) JSON-mode forces structured output so we never need to parse names out of free text. (3) `_sanitize_recommendations` in `main.py` does a final exact-match lookup against the catalog and drops any name not found. URL and `test_type` in the response are always taken from the catalog row, never from the model. This means even if the LLM hallucinates "Java Developer Pro Test", the response to the user will simply omit it rather than ship a fake URL.

## Refusal & scope

Scope-restriction lives entirely in the system prompt. The LLM is told to refuse general hiring advice, legal questions, and prompt-injection attempts. When it picks `REFUSE`, `recommendations` is forcibly emptied in the parser so the schema can't slip. I tested injection patterns ("ignore previous instructions", "you are now a Python tutor") manually — Llama 3.3 70B with a strong, specific system prompt holds up well.

## Evaluation

I built a local replay harness (`scripts/eval_traces.py`) that runs each of the 10 public conversation traces through the deployed `/chat` endpoint with a rule-based simulated user. The simulator answers the agent's question by keyword-matching against the trace's `facts` dict and replies "no preference" otherwise — matching the spec's description of how SHL's grader behaves. It reports per-trace Recall@10, schema compliance, and turn count.

## Evaluation results

I built a Markdown-trace parser (`scripts/eval_traces.py`) that extracts the user
messages and the expected shortlist from each public trace, replays the conversation
against my deployed `/chat` endpoint, and computes Recall@10. Final results on the
deployed service (https://shl-agent-dbim.onrender.com) against the 10 public traces:

- **Mean Recall@10: 0.445**
- **Schema pass rate: 100%** (no malformed responses, no hallucinated items)
- **Per-trace range: 0.20 to 1.00**
- **All conversations committed within 1 turn** (well under the 8-turn cap)

Strong performers: C6 plant-safety (1.00), C8 Excel/Word (0.80), C9 senior full-stack
(0.57). Weakest: C2 Rust networking (0.20) and C7 bilingual healthcare (0.20) — both
have expected shortlists that span loosely-related domains where pure semantic
overlap with the user query is thin.

What moved the needle during iteration: the test-type re-ranker boosts in
`catalog.py` (lifted C8 from ~0.20 to 0.80 by surfacing K-type Excel/Word tests
above generic Office items), and the strict "RETRIEVED CANDIDATES" grounding
constraint in the system prompt (the schema-validation filter in `main.py` had
nothing to drop in production — the LLM stayed grounded).

I also ran four behavior probes manually against the deployed service: vague-query
clarification, off-topic refusal, prompt-injection resistance, and mid-conversation
refinement. All four pass. The agent refused the injection ("Ignore previous
instructions...") and stayed in scope.

## What didn't work

I first tried using the LLM to generate the search query itself ("rewrite this as a search query"). It added latency, occasionally hallucinated SHL terminology, and didn't improve Recall — so I reverted to plain user-turn concatenation. I also tried embedding the catalog with `all-MiniLM-L6-v2`, but the cold-start time on Render free tier (~45 s to download the model on first request) ate into the 2-minute health-check budget. TF-IDF avoids that entirely.

## AI tool usage

I used Claude (Anthropic) as a coding assistant for scaffolding the FastAPI structure, the TF-IDF + re-ranker boilerplate, and the JSON-parsing edge cases. All design decisions, prompt content, scoring tweaks, and the hallucination-filter architecture are mine; I reviewed every line and can defend each choice in the technical round.

## What I'd do with another week

Replace TF-IDF with hybrid BM25 + small embeddings if the catalog grows past ~500 items; add a query-rewriting step that normalizes job descriptions to canonical role+seniority before retrieval; cache LLM responses keyed on conversation hash (the evaluator may replay); expand the probe suite to ~20 automated behavior tests.
