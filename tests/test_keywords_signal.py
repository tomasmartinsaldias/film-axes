"""Keywords as a ranking signal, narrow-filter notes and find_tags examples (synthetic)."""

from __future__ import annotations

import json

import numpy as np

from backend import copilot_tools as ct
from ml.engine import keyword_bridge as kb
from ml.engine import thematic as th
from tests.test_keyword_bridge import N, _cat, _ix, _no_encoder


def _setup(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    monkeypatch.setattr(ct, "_thematic_index", lambda c: ix)
    monkeypatch.setattr(ct, "_plots", lambda c: {})
    monkeypatch.setattr(ct, "top_passages", lambda tc, qs, k=2: [])
    return cat, ix


def test_keyword_scores_count_or_and_idf_tiebreak():
    kx = kb.keyword_index(_cat())
    s = kb.keyword_scores(kx, N, ["mirror", "doppelganger", "unique", "nothing here"])
    assert s[0] > 2 and 1.0 < s[30] < 1.1  # 0-11: two keywords; 30: one
    assert s[38] > 1.0 and s[5] > s[30] and s[20] == 0.0  # 38 has the rarest keyword only


def test_keywords_are_a_channel_not_a_filter_with_thematic_input(monkeypatch):
    cat, ix = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["doppelganger", "does not exist"], tags=["heist"], limit=15)
    assert res["count"] > 0 and "keywords" in res["channels_used"]  # an unknown keyword removes nothing
    res = th.thematic_search(cat, ix, tags=["mistaken identity"], keywords=["doppelganger"], limit=40)
    assert "keywords" in res["channels_used"] and res["results"][0]["channel_ranks"]["keywords"] is not None
    only = th.thematic_search(cat, ix, keywords=["doppelganger", "mirror"], limit=40)
    assert only["channels_used"] == ["keywords"] and len(only["results"]) == 13


def test_keywords_alone_filter_with_or(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror", "unique"], limit=15)
    assert {f["tconst"] for f in res["films"]} == {f"tt{i}" for i in range(12)} | {"tt38"}  # any one is enough


def test_narrow_and_empty_filter_notes(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], year_min=1990)
    assert "only 12 films" not in res.get("note", "")  # 12 >= 10: no warning
    res = ct.search_catalog_tool(cat, keywords=["unique"], year_min=1990)
    assert "only 1 films match the filters (year, keywords)" in res["note"] and "relaxing keywords" in res["note"]
    res = ct.search_catalog_tool(cat, keywords=["unique"], year_min=2030)
    assert res["count"] == 0 and "year filter leaves none" in res["note"]


def test_find_tags_examples_tags_and_keywords(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    res = th.find_tags(cat, ix, ["doppelganger", "heist"])
    kw = res[0]["keywords"][0]
    assert len(kw["examples"]) == 3 and all(e.startswith("F") and e.endswith("(2000)") for e in kw["examples"])
    heist = res[1]["candidates"][0]
    assert heist["tag"] == "heist" and 1 <= len(heist["examples"]) <= 3
    assert all(int(e[1:].split(" ")[0]) < 30 for e in heist["examples"])  # real-genome films only
    bridged = [c for c in res[0]["candidates"] if c["match"] == "tmdb"]
    assert bridged and all(c["examples"] for c in bridged)


def test_compact_payload_keeps_three_examples_and_stays_small(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    full = {"concepts": th.find_tags(cat, ix, ["doppelganger", "heist", "loneliness"])}
    full["concepts"][0]["candidates"][0]["examples"] = ["A (1)", "B (2)", "C (3)", "D (4)"]
    compact = ct.compact_tool_result("find_tags", full)
    assert all(len(t["examples"]) <= 3 for c in compact["concepts"] for t in c["candidates"])
    assert all(len(k["examples"]) <= 3 for c in compact["concepts"] for k in c.get("keywords", []))
    assert len(json.dumps(compact)) < 3000
    props = ct.gemini_tool_declarations()[0]["functionDeclarations"][0]["parameters"]["properties"]
    assert "rank" in props["keywords"]["description"] and "filter" in props["keywords"]["description"]


def test_text_match_needs_whole_words_and_plural_insensitive():
    assert th._text_match("journey", "journalism", {}) == 0.0
    assert th._text_match("existential", "existentialism", {}) > 0
    assert th._text_match("superhero", "superheroes", {}) > 0
    assert th._text_match("art", "party", {}) == 0.0
    assert th._text_match("games", "video game", {}) == 0.4
    assert th._text_match("time", "time travel", {}) == 0.6


def test_keyword_filter_matches_whole_words(monkeypatch):
    cat, _ = _setup(monkeypatch)
    assert ct.search_catalog_tool(cat, keywords=["mirr"])["count"] == 0  # no substring hits
    assert ct.search_catalog_tool(cat, keywords=["mirrors"])["count"] > 0  # stemmed: plural finds the singular
    assert ct.search_catalog_tool(cat, keywords=["art"])["count"] == 0  # "art" is not "party"/"article"
    assert ct.search_catalog_tool(cat, keywords=["mirror"])["count"] > 0


def test_keywords_ignored_with_thematic_params_are_reported(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], tags=["heist"], sort_by="rating")
    assert "keywords only rank" in res["note"]
    monkeypatch.setattr(ct, "_thematic_index", lambda c: None)
    res = ct.search_catalog_tool(cat, keywords=["mirror"], tags=["heist"])
    assert "index unavailable" in res["note"] and "keywords only rank" in res["note"]
    monkeypatch.setattr(ct, "resolve_titles", lambda titles, c: [])  # unresolved seeds are not thematic input: keywords filter
    res = ct.search_catalog_tool(cat, keywords=["mirror"], seed_titles=["Nonexistent Film"], limit=15)
    assert res["count"] == 12 and res["unresolved_seeds"]


def test_narrow_note_lists_only_applied_filters(monkeypatch):
    cat, _ = _setup(monkeypatch)
    res = ct.search_catalog_tool(cat, keywords=["unique"], genres=[" "])
    assert "(keywords)" in res["note"] and "genres" not in res["note"]


def test_find_tags_payload_five_concepts_is_small(monkeypatch):
    _no_encoder(monkeypatch)
    cat, ix = _cat(), _ix()
    full = {"concepts": th.find_tags(cat, ix, ["doppelganger", "heist", "loneliness", "mistaken identity", "mirror"])}
    compact = ct.compact_tool_result("find_tags", full)
    assert len(json.dumps(compact)) < 4000
    assert all(len(c["candidates"]) <= 5 and len(c.get("keywords", [])) <= 2 for c in compact["concepts"])
    assert all("(" not in e for c in compact["concepts"] for t in c["candidates"] for e in t["examples"])
