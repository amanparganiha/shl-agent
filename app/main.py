"""
SHL Conversational Assessment Recommender - FastAPI service.

Endpoints:
  GET  /health   -> readiness probe
  POST /chat     -> stateless agent turn

The schema is non-negotiable per assignment spec.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import run_agent_turn
from app.catalog import CatalogStore

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("shl-agent")

# ---------- Schemas (must match spec exactly) ----------

class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str  # K/P/A/B/C/D/E/S — SHL test-type codes


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# ---------- App lifecycle ----------

CATALOG: Optional[CatalogStore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global CATALOG
    log.info("Loading SHL catalog and building index...")
    CATALOG = CatalogStore.load_default()
    log.info("Catalog ready: %d assessments indexed", len(CATALOG))
    yield


app = FastAPI(title="SHL Assessment Recommender", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "service": "SHL Assessment Recommender",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "chat": "POST /chat",
            "docs": "GET /docs"
        }
    }
# ---------- Endpoints ----------

@app.get("/health")
def health() -> dict:
    """Readiness probe. Spec: returns {'status': 'ok'} with HTTP 200."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if CATALOG is None:
        raise HTTPException(status_code=503, detail="Catalog not loaded")

    # Defensive: cap history length so we never exceed token budget.
    msgs = req.messages
    if len(msgs) > 16:
        msgs = msgs[-16:]

    try:
        result = run_agent_turn(
            messages=[m.model_dump() for m in msgs],
            catalog=CATALOG,
        )
    except Exception as e:
        # Never let the schema break, even on error.
        log.exception("Agent turn failed: %s", e)
        return ChatResponse(
            reply="I hit a temporary issue. Could you rephrase your request?",
            recommendations=[],
            end_of_conversation=False,
        )

    recs = _sanitize_recommendations(result.get("recommendations", []))

    return ChatResponse(
        reply=(result.get("reply") or "").strip() or "Could you tell me more?",
        recommendations=recs,
        end_of_conversation=bool(result.get("end_of_conversation", False)),
    )


def _sanitize_recommendations(items: list) -> List[Recommendation]:
    """
    Last line of defense against hallucination: only keep items in our catalog.
    Cap at 10 (per spec).
    """
    assert CATALOG is not None
    cleaned: List[Recommendation] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or "").strip()
        if not name:
            continue
        record = CATALOG.find_by_name(name)
        if record is None:
            log.warning("Dropping hallucinated item: %r", name)
            continue
        if record.name in seen:
            continue
        seen.add(record.name)
        cleaned.append(Recommendation(
            name=record.name,
            url=record.url,
            test_type=record.test_type or "",
        ))
        if len(cleaned) >= 10:
            break
    return cleaned
