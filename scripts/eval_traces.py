"""
Local evaluation harness for SHL public conversation traces (Markdown format).

Each trace file (C1.md, C2.md, ...) contains:
  - User turns (the persona's messages)
  - Agent turns (an example "good" agent's responses + final shortlist)

We use the trace as a *spec for a simulated user*:
  - Take the user's actual messages from the trace as the script
  - Use the agent's final-turn shortlist as the expected_shortlist for Recall@10
  - On each turn, send the trace's next user message to OUR /chat endpoint
  - When OUR agent returns recommendations, score Recall@10

Why this approximates SHL's grader:
  SHL's evaluator uses an LLM to simulate the user. We use the recorded human user.
  Both feed the same kind of input to your agent.

Usage:
    # Server running on :8000
    python scripts/eval_traces.py --traces ./traces --api http://localhost:8000
    python scripts/eval_traces.py --traces ./traces -v   # verbose

Output:
    [C1.md] turns=3 schema_ok=True recall@10=0.67 fuzzy=1.00
    ...
    Mean Recall@10 (exact): 0.71
    Mean Recall@10 (fuzzy): 0.85
    Schema pass rate:        100.00%
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

USER_HEADER = re.compile(r"\*\*User\*\*", re.I)
AGENT_HEADER = re.compile(r"\*\*Agent\*\*", re.I)
TURN_HEADER = re.compile(r"^###\s+Turn\s+\d+", re.I | re.M)
QUOTE_LINE = re.compile(r"^>\s?(.*)$")
TABLE_ROW = re.compile(r"^\|(.+)\|\s*$")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def parse_trace(text: str) -> Tuple[List[str], List[str]]:
    """
    Parse a trace .md file.
    Returns (user_messages, expected_shortlist_from_final_table).
    """
    parts = TURN_HEADER.split(text)

    user_messages: List[str] = []
    last_table_names: List[str] = []

    for chunk in parts:
        user_match = USER_HEADER.search(chunk)
        agent_match = AGENT_HEADER.search(chunk)

        if user_match:
            start = user_match.end()
            end = agent_match.start() if agent_match else len(chunk)
            user_text = _extract_quoted(chunk[start:end])
            if user_text:
                user_messages.append(user_text)

        if agent_match:
            names = _extract_table_names(chunk[agent_match.end():])
            if names:
                last_table_names = names  # most recent table wins

    return user_messages, last_table_names


def _extract_quoted(block: str) -> str:
    """User messages are formatted as `> ...` blockquotes."""
    lines: List[str] = []
    for line in block.splitlines():
        m = QUOTE_LINE.match(line.strip())
        if m:
            lines.append(m.group(1).strip())
        elif lines and line.strip() == "":
            break
    return " ".join(lines).strip()


def _extract_table_names(block: str) -> List[str]:
    """Extract assessment names from any markdown tables in the agent block."""
    rows: List[List[str]] = []
    for line in block.splitlines():
        m = TABLE_ROW.match(line)
        if m:
            rows.append([c.strip() for c in m.group(1).split("|")])

    if not rows:
        return []

    names: List[str] = []
    for row in rows:
        # Skip separator rows like | --- | --- |
        if all(set(c) <= set("-: ") for c in row if c):
            continue
        # Find numeric index cell, then take next cell as the name
        for i, cell in enumerate(row):
            if cell.strip().isdigit() and i + 1 < len(row):
                raw = row[i + 1].strip()
                # Strip [name](url) markdown link if present
                raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", raw)
                if raw:
                    names.append(raw)
                break
    return names


def recall_at_k(predicted: List[str], expected: List[str], k: int = 10) -> float:
    if not expected:
        return 0.0
    pred = {_norm(p) for p in predicted[:k]}
    hits = sum(1 for e in expected if _norm(e) in pred)
    return hits / len(expected)


def fuzzy_recall_at_k(predicted: List[str], expected: List[str], k: int = 10) -> float:
    """Forgiving: substring match either direction (handles small naming variations)."""
    if not expected:
        return 0.0
    pred = [_norm(p) for p in predicted[:k]]
    hits = 0
    for e in expected:
        en = _norm(e)
        if any(en == p or en in p or p in en for p in pred):
            hits += 1
    return hits / len(expected)


def run_trace(user_messages: List[str], expected: List[str],
              api: str, max_turns: int = 8) -> Dict[str, Any]:
    """Replay the trace's user messages against our /chat endpoint."""
    if not user_messages:
        return {"error": "no user messages parsed", "recall@10": 0.0,
                "fuzzy_recall@10": 0.0, "schema_ok": False, "turns_used": 0,
                "recommended": [], "expected": expected}

    history: List[Dict[str, str]] = []
    final_recs: List[str] = []
    schema_ok = True
    turns_used = 0
    user_idx = 0

    for turn in range(max_turns):
        if user_idx < len(user_messages):
            history.append({"role": "user", "content": user_messages[user_idx]})
            user_idx += 1
        else:
            # Out of script — push the agent to commit
            history.append({"role": "user", "content": "No further preference. Please give recommendations."})

        try:
            r = requests.post(f"{api}/chat", json={"messages": history}, timeout=30)
            r.raise_for_status()
            resp = r.json()
        except Exception as e:
            return {"error": str(e), "recall@10": 0.0, "fuzzy_recall@10": 0.0,
                    "schema_ok": False, "turns_used": turn + 1,
                    "recommended": [], "expected": expected}

        if not all(k in resp for k in ("reply", "recommendations", "end_of_conversation")):
            schema_ok = False
            break

        recs = resp["recommendations"]
        turns_used = turn + 1

        if recs:
            final_recs = [r["name"] for r in recs]
            break

        if resp.get("end_of_conversation"):
            break

        history.append({"role": "assistant", "content": resp["reply"]})

    return {
        "schema_ok": schema_ok,
        "turns_used": turns_used,
        "recommended": final_recs,
        "expected": expected,
        "recall@10": recall_at_k(final_recs, expected, 10),
        "fuzzy_recall@10": fuzzy_recall_at_k(final_recs, expected, 10),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="Folder with C*.md trace files")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    traces_dir = Path(args.traces)
    if not traces_dir.exists():
        print(f"Traces dir not found: {traces_dir}", file=sys.stderr)
        sys.exit(1)

    files = sorted(traces_dir.glob("*.md"))
    if not files:
        print("No .md traces found.", file=sys.stderr)
        sys.exit(1)

    results = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        user_msgs, expected = parse_trace(text)

        if args.verbose:
            print(f"\n--- {f.name} ---")
            print(f"  parsed {len(user_msgs)} user msgs, {len(expected)} expected items")
            print(f"  expected: {expected}")
            print(f"  first user msg: {user_msgs[0][:120] if user_msgs else '(none)'}")

        res = run_trace(user_msgs, expected, args.api)
        results.append({"trace": f.name, **res})

        if args.verbose:
            print(f"  recommended: {res.get('recommended', [])}")
        print(f"[{f.name}] turns={res.get('turns_used')} "
              f"schema_ok={res.get('schema_ok')} "
              f"recall@10={res.get('recall@10', 0):.2f} "
              f"fuzzy={res.get('fuzzy_recall@10', 0):.2f}"
              + (f"  ERROR: {res['error']}" if res.get("error") else ""))

    n = len(results)
    mean_recall = sum(r.get("recall@10", 0) for r in results) / n
    mean_fuzzy = sum(r.get("fuzzy_recall@10", 0) for r in results) / n
    schema_pass = sum(1 for r in results if r.get("schema_ok")) / n
    print()
    print(f"Mean Recall@10 (exact): {mean_recall:.3f}")
    print(f"Mean Recall@10 (fuzzy): {mean_fuzzy:.3f}")
    print(f"Schema pass rate:        {schema_pass:.2%}")


if __name__ == "__main__":
    main()
