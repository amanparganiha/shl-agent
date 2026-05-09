"""
Catalog store + retrieval.

Why TF-IDF (not embeddings) as the primary retriever:
- Deterministic, instant cold-start, zero API quota.
- Assessment descriptions are keyword-rich (job roles, skills, levels) — TF-IDF excels.
- Easy to debug and defend in interview ("why did this rank here? — these tokens overlap").

Hand-tuned re-ranking adds small additive boosts based on intent (personality / cognitive
/ skill / SJT) and name-token overlap. For a few-hundred-item catalog, this matches
semantic search at zero cost.

If you want to upgrade later: replace `search()` internals with sentence-transformers + FAISS.
The interface stays the same.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger("shl-agent.catalog")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


@dataclass
class Assessment:
    name: str
    url: str
    test_type: str = ""                                       # primary: K/P/A/B/C/D/E/S
    test_types_all: List[str] = field(default_factory=list)   # all codes (e.g. ["A","S"])
    description: str = ""
    job_levels: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    duration_minutes: Optional[int] = None
    remote_testing: bool = False
    adaptive: bool = False

    def to_search_doc(self) -> str:
        """Composite text used for TF-IDF indexing."""
        parts = [
            self.name,
            self.name,  # double-weight name
            self._type_tokens(),
            " ".join(self.job_levels),
            self.description,
        ]
        return " ".join(p for p in parts if p)

    def _type_tokens(self) -> str:
        codes = self.test_types_all or ([self.test_type] if self.test_type else [])
        token_map = {
            "K": "knowledge skills technical coding programming",
            "P": "personality behavioral questionnaire opq motivation",
            "A": "ability aptitude cognitive reasoning verify",
            "B": "biodata background situational judgment sjt",
            "C": "competencies competency",
            "D": "development feedback 360",
            "E": "exercise simulation roleplay",
            "S": "simulation situational judgment sjt",
        }
        return " ".join(token_map.get(c, "") for c in codes if c in token_map)


class CatalogStore:
    """In-memory catalog + TF-IDF index. Loaded once at startup."""

    def __init__(self, items: List[Assessment]):
        if not items:
            raise ValueError("Catalog must be non-empty")
        self.items: List[Assessment] = items
        self._by_name: Dict[str, Assessment] = {self._norm(i.name): i for i in items}

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            max_df=0.9,
        )
        self._matrix = self._vectorizer.fit_transform(
            [i.to_search_doc() for i in items]
        )
        log.info("TF-IDF index built: %d docs, vocab=%d",
                 len(items), len(self._vectorizer.vocabulary_))

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    @classmethod
    def load_default(cls) -> "CatalogStore":
        if not DATA_PATH.exists():
            log.warning("Catalog file missing at %s; using seed catalog", DATA_PATH)
            return cls(_seed_catalog())
        try:
            raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            log.error("Failed to read %s: %s — falling back to seed", DATA_PATH, e)
            return cls(_seed_catalog())

        # Resilient loader: ignore unknown fields, coerce types, skip bad rows.
        known_fields = {f.name for f in dataclasses.fields(Assessment)}
        items: List[Assessment] = []
        skipped = 0
        for row in raw:
            try:
                clean = {k: v for k, v in row.items() if k in known_fields}
                # Coerce missing required fields
                if not clean.get("name") or not clean.get("url"):
                    skipped += 1
                    continue
                items.append(Assessment(**clean))
            except Exception as e:
                skipped += 1
                log.warning("Skipping bad catalog row: %s", e)
        if skipped:
            log.warning("Skipped %d malformed rows", skipped)
        if not items:
            log.error("No valid items loaded; using seed catalog")
            return cls(_seed_catalog())
        log.info("Loaded %d catalog items from %s", len(items), DATA_PATH)
        return cls(items)

    def find_by_name(self, name: str) -> Optional[Assessment]:
        """Exact lookup, case- and whitespace-insensitive."""
        return self._by_name.get(self._norm(name))

    def search(self, query: str, k: int = 10) -> List[Assessment]:
        """Top-k by TF-IDF + light re-ranking."""
        if not query.strip():
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        boosts = self._compute_boosts(query.lower())
        scores = sims + boosts

        order = np.argsort(-scores)
        results: List[Assessment] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            results.append(self.items[idx])
            if len(results) >= k:
                break
        return results

    def _compute_boosts(self, q_lower: str) -> np.ndarray:
        boosts = np.zeros(len(self.items))
        q_tokens = set(re.findall(r"[a-z0-9\+\#\.]+", q_lower))

        wants_personality = any(t in q_lower for t in [
            "personality", "behavior", "behaviour", "opq", "culture fit",
            "soft skill", "motivation", "values"])
        wants_cognitive = any(t in q_lower for t in [
            "cognitive", "reasoning", "aptitude", "verify",
            "numerical", "verbal", "logical", "inductive", "deductive"])
        wants_skill = any(t in q_lower for t in [
            "java", "python", "sql", "javascript", ".net", "c#", "c++",
            "coding", "developer", "engineer", "programming", "technical",
            "frontend", "backend", "fullstack", "devops"])
        wants_sjt = any(t in q_lower for t in [
            "situational", "sjt", "judgment", "judgement", "scenario"])

        for idx, item in enumerate(self.items):
            name_tokens = set(re.findall(r"[a-z0-9\+\#\.]+", item.name.lower()))
            overlap = len(q_tokens & name_tokens)
            if overlap:
                boosts[idx] += 0.15 * overlap

            type_codes = item.test_types_all or [item.test_type]
            if wants_personality and "P" in type_codes:
                boosts[idx] += 0.10
            if wants_cognitive and "A" in type_codes:
                boosts[idx] += 0.10
            if wants_skill and "K" in type_codes:
                boosts[idx] += 0.08
            if wants_sjt and ("S" in type_codes or "B" in type_codes):
                boosts[idx] += 0.10
        return boosts


# ---------- Seed catalog (dev fallback only) ----------

def _seed_catalog() -> List[Assessment]:
    base = "https://www.shl.com/solutions/products/product-catalog/view"
    return [
        Assessment(name="Java 8 (New)", url=f"{base}/java-8-new/", test_type="K",
                   description="Multiple-choice test measuring Java 8 syntax, APIs, features.",
                   job_levels=["Mid-Professional"]),
        Assessment(name="OPQ32r", url=f"{base}/opq32r/", test_type="P",
                   description="Occupational Personality Questionnaire — 32 workplace dimensions.",
                   job_levels=["Manager", "Mid-Professional"]),
        Assessment(name="Verify - Numerical Ability", url=f"{base}/verify-numerical-ability/",
                   test_type="A", description="Numerical reasoning, 20 minutes, 16 items.",
                   job_levels=["Graduate", "Mid-Professional"]),
    ]
