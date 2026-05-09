"""Unit tests — run with: pytest tests/"""
from __future__ import annotations

import json
import os

# Make sure the LLM stub is used (no API calls during tests)
os.environ.pop("GROQ_API_KEY", None)

from fastapi.testclient import TestClient

from app.main import app, _sanitize_recommendations
from app.catalog import CatalogStore
import app.main as main_mod


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_chat_schema_minimum():
    with TestClient(app) as client:
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
        body = r.json()
        assert "reply" in body
        assert "recommendations" in body
        assert "end_of_conversation" in body
        assert isinstance(body["recommendations"], list)
        assert isinstance(body["end_of_conversation"], bool)


def test_chat_empty_messages_rejected():
    with TestClient(app) as client:
        r = client.post("/chat", json={"messages": []})
        assert r.status_code == 422  # pydantic validation


def test_sanitize_drops_unknown_names(monkeypatch):
    """Hallucinated items must be filtered out."""
    items = [
        {"name": "Real Item", "url": "https://x.com/real", "test_type": "K"},
    ]
    fake_store = CatalogStore.__new__(CatalogStore)
    from app.catalog import Assessment
    fake_store.items = [Assessment(**items[0])]
    fake_store._by_name = {"real item": fake_store.items[0]}
    monkeypatch.setattr(main_mod, "CATALOG", fake_store)

    cleaned = _sanitize_recommendations([
        {"name": "Real Item"},
        {"name": "Made Up Test"},  # hallucination
        {"name": "Real Item"},      # duplicate
    ])
    assert len(cleaned) == 1
    assert cleaned[0].name == "Real Item"


def test_sanitize_caps_at_ten(monkeypatch):
    from app.catalog import Assessment
    items = [Assessment(name=f"T{i}", url=f"https://x.com/{i}", test_type="K") for i in range(15)]
    fake = CatalogStore.__new__(CatalogStore)
    fake.items = items
    fake._by_name = {it.name.lower(): it for it in items}
    monkeypatch.setattr(main_mod, "CATALOG", fake)

    cleaned = _sanitize_recommendations([{"name": f"T{i}"} for i in range(15)])
    assert len(cleaned) == 10
