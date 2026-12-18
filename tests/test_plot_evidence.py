"""Checks and unit tests for spoiler-safe plot_evidence extraction, compaction, and prompt rules."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import scipy.sparse as sp

from backend import copilot as cp
from backend import copilot_tools as ct
from ml.engine import plot_evidence as pe
from ml.engine import subs_passages as sp_mod
from ml.engine.catalog import Catalog


def _concept_encoder(concepts: tuple[str, ...]):
    """Deterministic unit-norm bag-of-concepts encoder for repeatable tests."""

    def _encode(texts, max_chunks=None):
        vecs = np.array(
            [[sum(t.lower().count(alias) for alias in group.split("|")) for group in concepts] for t in texts],
            dtype=np.float32,
        )
        # Keep zero-match texts orthogonal-ish with tiny epsilon only on a trailing noise dim.
        noise = np.full((len(texts), 1), 1e-3, dtype=np.float32)
        full = np.hstack([vecs, noise])
        return full / np.linalg.norm(full, axis=1, keepdims=True)

    return _encode


def test_split_and_safe_plot_sentences_cuts_last_quarter():
    plot = (
        "Two young stage magicians compete fiercely in Victorian London. "
        "Their rivalry grows into dangerous obsession with each new trick. "
        "One magician steals the other's secret notebook in Paris. "
        "Short. "
        "In the final twist, his twin brother was the double all along."
    )
    all_sents = pe.split_plot_sentences(plot)
    assert len(all_sents) == 4  # "Short." (<5 words) dropped
    safe = pe.safe_plot_sentences(plot, safe_fraction=0.75)
    assert len(safe) == 3
    assert all("twin" not in s.lower() and "double" not in s.lower() for s in safe)
    assert pe.safe_plot_sentences(None) == []
    assert pe.safe_plot_sentences("One short sentence.") == []
    two_sent_overview = (
        "Two rival magicians compete in Victorian London. "
        "Their obsession escalates into dangerous sabotage."
    )
    assert len(pe.safe_plot_sentences(two_sent_overview)) == 2


def test_plot_evidence_captures_premise_and_blocks_ending_spoiler(monkeypatch):
    pe._cache.clear()
    monkeypatch.setattr(
        "ml.engine.text_encoder_onnx.encode_texts",
        _concept_encoder(("double|twin", "illusion|magic", "obsession|rivalry")),
    )
    # 1) Twist-only double (The Prestige pattern): double is in the final 25% -> must NOT leak.
    prestige_like = (
        "Two rival magicians perform illusions in Victorian London. "
        "Their professional jealousy turns into bitter obsession. "
        "Each tries to sabotage the other's stage magic. "
        "In the ending, the secret is a twin brother acting as a double."
    )
    assert pe.top_plot_evidence(prestige_like, ["doubles and twin"]) is None
    ev_obs = pe.top_plot_evidence(prestige_like, ["obsession and magic"])
    assert ev_obs is not None and "obsession" in ev_obs["text"].lower()

    # 2) Premise-level double (Enemy / The Double pattern): double is in the first 75% -> captured!
    premise_double = (
        "A quiet college professor discovers an actor who is his exact double. "
        "He becomes obsessed with tracking his double across the city. "
        "His girlfriend grows suspicious of the strange behavior. "
        "In the final scene, a giant spider appears in the bedroom."
    )
    ev_dbl = pe.top_plot_evidence(premise_double, ["a man meets his double"])
    assert ev_dbl is not None
    assert "double" in ev_dbl["text"].lower()
    assert ev_dbl["score"] >= pe.PLOT_EVIDENCE_MIN_SCORE


def test_plot_evidence_threshold_rejects_unrelated_noise(monkeypatch):
    pe._cache.clear()
    monkeypatch.setattr(
        "ml.engine.text_encoder_onnx.encode_texts",
        _concept_encoder(("space|astronaut", "cooking|chef")),
    )
    plot = (
        "A chef opens a small restaurant in Lyon. "
        "He spends every morning selecting fresh vegetables at the market. "
        "Critics praise his simple seasonal dishes. "
        "He wins a third star in the final ceremony."
    )
    assert pe.top_plot_evidence(plot, ["astronauts lost in deep space"]) is None


def test_subs_passages_excludes_tail_spoilers_on_full_films(monkeypatch, tmp_path):
    import gzip

    sp_mod._cache.clear()
    monkeypatch.setattr(
        "ml.engine.text_encoder_onnx.encode_texts",
        _concept_encoder(("double|twin", "magic|illusion")),
    )
    # 24 sentences: sentences 0..17 (75%) talk about magic; 18..23 (last 25%) reveal the twin/double.
    lines = []
    for i in range(24):
        txt = (
            f"The stage magic and illusion number {i} amazes the crowd."
            if i < 18
            else f"He was my twin brother and secret double number {i}."
        )
        lines.append(f'<s><time id="T{i}" value="00:{i:02d}:00,000"/>{txt}</s>')
    with gzip.open(tmp_path / "tt9990001.xml.gz", "wt", encoding="utf-8") as f:
        f.write("<document>" + "".join(lines) + "</document>")

    # Querying "double twin" on a 24-line film must NOT return the final 25% spoiler lines.
    res = sp_mod.top_passages("tt9990001", ["double twin"], k=2, subs_dir=tmp_path)
    assert all("twin" not in p["text"].lower() and "double" not in p["text"].lower() for p in res)


def _mini_catalog(n: int = 6) -> Catalog:
    tconsts = [f"tt{i}" for i in range(n)]
    df = pl.DataFrame(
        {
            "tconst": tconsts,
            "title": [f"Film {i}" for i in range(n)],
            "year": [2010 + i for i in range(n)],
            "genres": [["Drama"]] * n,
            "director_names": [["Director"]] * n,
            "average_rating": [7.5] * n,
            "num_votes": [5000 - i * 100 for i in range(n)],
            "original_language": ["en"] * n,
            "overview": [f"Overview about ordinary life {i}." for i in range(n)],
        },
        schema_overrides={"average_rating": pl.Float32},
    )
    cat = Catalog(
        df=df,
        M=np.zeros((n, 7), np.float32),
        idx={t: i for i, t in enumerate(tconsts)},
        knn=sp.csr_matrix((n, n), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n, 384), np.float16),
    )
    cat._agent_plots = {
        f"tt{i}": {
            "plot": (
                f"A lonely archivist {i} finds his exact double in a rainy city. "
                "They agree to swap identities for one week. "
                "The arrangement spirals into paranoia and loss of control. "
                "At the end, only one survives the confrontation."
            ),
            "plot_source": "wikipedia",
            "themes_text": "",
        }
        for i in range(n)
    }
    return cat


def test_search_catalog_attaches_and_compacts_plot_evidence(monkeypatch):
    pe._cache.clear()
    monkeypatch.setattr(
        "ml.engine.text_encoder_onnx.encode_texts",
        _concept_encoder(("double|identities", "paranoia|control")),
    )
    monkeypatch.setattr(ct, "_thematic_index", lambda cat: SimpleNamespace(genome_real=np.ones(10, bool)))
    monkeypatch.setattr(ct, "tag_info", lambda ix, t: {"kind": "theme"})
    monkeypatch.setattr(ct, "top_passages", lambda *a, **k: [])
    monkeypatch.setattr(
        ct,
        "thematic_search",
        lambda cat, ix, **kw: {
            "channels_used": ["plot"],
            "unknown_tags": [],
            "results": [
                {"tconst": f"tt{i}", "score": 1.0, "channel_ranks": {}, "evidence": {"matched_tags": [], "seed_links": []}}
                for i in range(6)
            ],
        },
    )

    res = ct.search_catalog_tool(_mini_catalog(6), plot_description="a man meets his double", limit=6)
    # Enriched only for top PLOT_EVIDENCE_FILMS (5), 6th omitted.
    has_ev = [bool(f.get("plot_evidence")) for f in res["films"]]
    assert has_ev == [True] * ct.PLOT_EVIDENCE_FILMS + [False]

    # Distilled compaction: LLM sees plain short string, no raw score/query bloat.
    compact = ct.compact_tool_result("search_catalog", res)
    first = compact["films"][0]
    assert isinstance(first["plot_evidence"], str)
    assert len(first["plot_evidence"]) <= ct.LLM_PASSAGE_CHARS
    assert "double" in first["plot_evidence"].lower()
    assert "plot_evidence" not in compact["films"][5]


def test_plot_evidence_degrades_gracefully_on_error(monkeypatch):
    monkeypatch.setattr(ct, "top_plot_evidence", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("onnx err")))
    cat = _mini_catalog(2)
    films = [{"tconst": "tt0", "overview_short": "x"}, {"tconst": "tt1", "overview_short": "y"}]
    ct._attach_plot_evidence(cat, films, ["double"])
    assert all("plot_evidence" not in f for f in films)


def test_compact_film_deduplicates_identical_overview_and_plot_evidence():
    film = {
        "tconst": "tt0000099",
        "title": "Fallback Film",
        "year": 2020,
        "director_names": ["Dir"],
        "runtime": 100,
        "overview_short": "A quiet archivist finds his exact double in a rainy city.",
        "plot_evidence": {"text": "A quiet archivist finds his exact double in a rainy city.", "score": 0.61, "query": "double"},
    }
    compacted = ct.compact_tool_result("search_catalog", {"count": 1, "films": [film]})
    assert "plot_evidence" not in compacted["films"][0]


def test_prompt_enforces_concise_honest_no_spoiler_rules():
    prompt = cp.AGENT_ROLE_PROMPT.lower()
    assert "1 o 2 oraciones" in prompt
    assert "3 o 4 películas" in prompt
    assert "no tengo datos" in prompt
    assert "giros ni el final" in prompt
