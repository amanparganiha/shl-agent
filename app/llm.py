"""
Groq LLM client.

Why Groq:
- Free tier, very fast inference (~500 tok/s) — fits the 30-second per-call budget.
- JSON-mode supported on Llama 3.3 70B Versatile.
- OpenAI-compatible SDK shape, simple to swap.

If the API key is missing or the call fails, we fall back to a stub so the schema
is never broken.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List

log = logging.getLogger("shl-agent.llm")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "20"))
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "2"))

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not GROQ_API_KEY:
        log.warning("GROQ_API_KEY not set — LLM calls will use stub fallback")
        return None
    try:
        from groq import Groq
        _client = Groq(api_key=GROQ_API_KEY, timeout=GROQ_TIMEOUT)
        return _client
    except ImportError:
        log.error("groq package not installed; pip install groq")
        return None


def call_llm_json(messages: List[Dict[str, str]]) -> str:
    """Call the LLM and return raw text (expected JSON). Empty string on hard failure."""
    client = _get_client()
    if client is None:
        return _stub_response()

    last_err = None
    for attempt in range(GROQ_MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            log.warning("LLM call failed (attempt %d/%d): %s",
                        attempt + 1, GROQ_MAX_RETRIES + 1, e)
            if attempt < GROQ_MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
    log.error("LLM gave up: %s", last_err)
    return ""


def _stub_response() -> str:
    """Local fallback: lets API run without secrets, always schema-valid."""
    return json.dumps({
        "intent": "CLARIFY",
        "reply": "(stub — no API key set) What role are you hiring for?",
        "recommendations": [],
        "end_of_conversation": False,
    })
