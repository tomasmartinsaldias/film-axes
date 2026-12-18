"""Onboarding side of the viewer portrait (D-263): the Gemini caller for `build_portrait` and the evidence trim for the request."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable

import httpx

from contracts.schemas import EvidenceFact, HistoryItem, ViewerEvidence
from ml.engine.catalog import Catalog
from ml.engine.retrato_picks import OUTSIDE_FACT_ID, rare_genre

log = logging.getLogger(__name__)

PORTRAIT_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_S = 20.0
RETRY_DELAYS_S = (2.0, 8.0)  # on 429/503 only
_CACHE: dict[str, dict] = {}  # prompt hash -> answer; in memory, so no user data is written on the server
_CACHE_MAX = 64

# Same structured output as ml/eval/portrait_run.py (D-258).
_SCHEMA = {"type": "OBJECT", "required": ["name", "description", "evidence_ids", "films", "component_names"], "properties": {
    "name": {"type": "STRING"}, "description": {"type": "STRING"},
    "evidence_ids": {"type": "ARRAY", "items": {"type": "STRING"}}, "films": {"type": "ARRAY", "items": {"type": "STRING"}},
    "component_names": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["id", "name"],
                                                    "properties": {"id": {"type": "STRING"}, "name": {"type": "STRING"}}}}}}


def _call(prompt: str, key: str) -> dict:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 4096, "responseMimeType": "application/json",
                                 "responseSchema": _SCHEMA}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{PORTRAIT_MODEL}:generateContent"
    r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=TIMEOUT_S)
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return json.loads("".join(p.get("text", "") for p in parts))


def make_generate(key: str | None, consume: Callable[[], bool] | None = None) -> Callable[[str], dict] | None:
    """Blocking `generate(prompt)` for build_portrait; None without a key (the portrait stays a template).

    Errors raise, and build_portrait falls back to the template. `consume` charges the daily LLM budget.
    """
    if not key:
        return None

    def generate(prompt: str) -> dict:
        h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if h in _CACHE:
            return _CACHE[h]
        for attempt in range(len(RETRY_DELAYS_S) + 1):
            if consume is not None and not consume():
                raise RuntimeError("daily LLM budget reached")
            try:
                out = _call(prompt, key)
                break
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in (429, 503) or attempt == len(RETRY_DELAYS_S):
                    raise
                time.sleep(RETRY_DELAYS_S[attempt])
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[h] = out
        return out

    return generate


FILMS_PER_FACT = 6  # viewer_profile shows no more
QUOTE_CHARS = 140  # viewer_profile truncates to this
# Kept whole: fit_check reads E3; the Retrato screen reads the films of E6, E7, E8 and E10.
_ALL_FILMS = ("E3.", "E6.", "E7.", "E8.", "E10.")


def _slim_fact(f: EvidenceFact) -> EvidenceFact:
    """Trim films and quotes only: `values` are read by the tools and the Retrato screen."""
    films = f.films if f.id.startswith(_ALL_FILMS) else f.films[:FILMS_PER_FACT]
    return f.model_copy(update={"films": [
        x.model_copy(update={"watched_date": None, "quote": x.quote and x.quote[:QUOTE_CHARS]}) for x in films]})


def slim_evidence(evidence: ViewerEvidence) -> ViewerEvidence:
    """What travels back and forth with every agent turn. Apply AFTER the portrait and the history view are built."""
    return evidence.model_copy(update={"facts": [_slim_fact(f) for f in evidence.facts]})


def with_outside_genre(evidence: ViewerEvidence, history: list[HistoryItem], cat: Catalog) -> ViewerEvidence:
    """Note the genre the current stage watches least: the agent only gets the evidence, not the stage's films."""
    cut = evidence.cut_date
    genre = rare_genre(cat, [h.tconst for h in history if cut is None or (h.watched_date and h.watched_date >= cut)])
    if not genre or len(evidence.facts) >= 120:
        return evidence
    fact = EvidenceFact(id=OUTSIDE_FACT_ID, kind="outside", values={"genre": genre})
    return evidence.model_copy(update={"facts": [*evidence.facts, fact]})
