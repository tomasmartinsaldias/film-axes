"""D-255: portrait layer 2 (compaction, validation, template) on synthetic evidence; no network, no real data."""

import json

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, EvidenceFact, EvidenceFilm, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import load_catalog
from ml.engine.viewer_portrait import (MAX_COMPACT_CHARS, build_portrait, compact_evidence, portrait_prompt,
                                       template_portrait, validate_portrait)

N = 60


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("catalog")
    pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(N)], "title": [f"Film {i}" for i in range(N)],
        "year": np.full(N, 1990, dtype=np.int16), "average_rating": [7.0] * N, "num_votes": [10_000] * N,
        **{f"ax_{a}": np.zeros(N, dtype=np.float32) for a in AXES},
    }).write_parquet(path / "catalog_7axes.parquet")
    return load_catalog(path)


def tc(i):
    return f"tt{i:07d}"


def films(*ids, rating=4.0):
    return [EvidenceFilm(tconst=tc(i), rating=rating, quote="x" * 280) for i in ids]


def fact(id_, kind, values=None, fl=(), n=10):
    return EvidenceFact(id=id_, kind=kind, values=values or {}, n=n, films=films(*fl))


def crew(pid, tier, direction="above", share=0.2, fl=(1, 2, 3), **extra):
    return fact(f"E11.crew.{pid}", "crew", {"person_id": pid, "name": None, "roles": ["director"], "tier": tier,
                                           "effect": 0.2, "direction": direction, "n": len(fl),
                                           "top_franchise_share": share, **extra}, fl, n=len(fl))


def evidence(*extra):
    base = [
        fact("E0.summary", "summary", {"n_history": 100}, n=100),
        fact("E3.favorites", "extremes", {"stage_median": 4.0}, (1, 2, 3)),
        fact("E5.taste.c0", "taste", {"sign": "likes", "r": 0.4, "tags_positive": ["talky", "bleak"], "tags_negative": ["silly"]}, (4, 5)),
        fact("E5.taste.c1", "taste", {"sign": "repels", "r": 0.3, "tags_positive": ["gore"], "tags_negative": []}, (6, 7)),
        fact("E5.choice.c0", "choice", {"direction": "toward_positive", "d": 0.4, "terms_toward": ["talky", "bleak"], "terms_away": ["silly"]}, (8, 9)),
        fact("E4.drift.decade", "drift", {"buckets": ["<1960", "1960-79"], "diff": [0.1, -0.1], "significant_buckets": ["<1960", "1960-79"],
                                          "current": [0.1] * 6, "previous": [0.2] * 6}, (10, 11)),
        crew("nm1", "firm"), crew("nm2", "hint", fl=(12, 13, 14)), crew("nm3", "probable", direction="below", fl=(15, 16)),
    ]
    return ViewerEvidence(n_history=100, facts=base + list(extra))


def raw_item(name="Item", ids=("E3.favorites",), fl=(1,), **kw):
    return {"name": name, "description": "d", "evidence_ids": list(ids), "films": [tc(i) for i in fl], **kw}


def test_compact_respects_budget_and_keeps_kinds(cat):
    big = [fact(f"E4.choice.v{i}", "choice", {"stat": "median", "payload": ["z" * 200] * 6}, range(20)) for i in range(40)]
    big += [fact(f"E8.b{i}", "obsession", {"bursts": [{"name": "n" * 50, "count": 3, "start": "a", "end": "b"}] * 8}, range(20)) for i in range(30)]
    ev = evidence(*big)
    out = compact_evidence(ev, cat)
    assert len(json.dumps(out, ensure_ascii=False)) <= MAX_COMPACT_CHARS
    assert {f.kind for f in ev.facts} <= {f["kind"] for f in out["facts"]}
    assert compact_evidence(ev, cat) == out  # deterministic
    film = next(f for f in compact_evidence(evidence(), cat)["facts"] if f["id"] == "E3.favorites")["films"][0]
    assert film["title"] == "Film 1" and film["year"] == 1990 and film["rating"] == 4.0 and "quote" not in film


def test_compact_drops_redundant_surprise(cat):
    s = fact("E6.surprises", "surprise", {"more_than_expected": []}, (1, 2, 3, 40))
    assert all(f["kind"] != "surprise" for f in compact_evidence(evidence(s), cat)["facts"])
    s2 = fact("E6.surprises", "surprise", {"more_than_expected": []}, (30, 31, 32, 1))
    assert any(f["kind"] == "surprise" for f in compact_evidence(evidence(s2), cat)["facts"])


def test_validate_discards_and_reasons():
    ev = evidence()
    raw = {"summary": "texto libre", "facets": [
        raw_item("ok", ids=("E3.favorites",), fl=(1, 2)),
        raw_item("sin id", ids=("E9.nope",)),
        raw_item("film ajena", ids=("E3.favorites",), fl=(1, 50)),
        raw_item("kind prohibido", ids=("E8.x", "E4.drift.decade")),   # drift is not allowed in facets
        raw_item("signo", ids=("E5.taste.c1",)),                        # repels-taste cited in facets
    ], "repels": [raw_item("rep", ids=("E5.taste.c1",), fl=(6,))],
        "vocabulary": ["ghost"]}
    p, discards = validate_portrait(raw, ev)
    assert p.source == "llm" and [i.name for i in p.facets] == ["ok", "film ajena"]
    assert p.facets[0].films == [tc(1), tc(2)] and p.facets[1].films == [tc(1)] and [i.name for i in p.repels] == ["rep"]
    reasons = {(d["item"], d["reason"]) for d in discards}
    assert ("sin id", "id_inexistente") in reasons and ("film ajena", "pelicula_fuera_de_hechos") in reasons
    assert ("kind prohibido", "kind_no_permitido") in reasons and ("signo", "sin_evidencia") in reasons
    assert "texto libre" not in p.summary and "ok" in p.summary and p.vocabulary == []


def test_validate_tentative_is_forced_by_code():
    ev = evidence()
    p, _ = validate_portrait({"facets": [raw_item("hint", ids=("E11.crew.nm2",), fl=(12,), tentative=False),
                                         raw_item("firm", ids=("E11.crew.nm1",), fl=(1,), tentative=True)],
                              "repels": [raw_item("prob", ids=("E11.crew.nm3",), fl=(15,))]}, ev)
    assert [(i.name, i.tentative) for i in p.facets] == [("hint", True), ("firm", False)]
    assert p.repels[0].tentative is True
    p2, d2 = validate_portrait({"repels": [raw_item("wrong way", ids=("E11.crew.nm1",))]}, ev)  # above-average person in repels
    assert not p2.repels and d2


def test_validate_vocabulary_and_strength():
    ev = evidence(fact("E9.words", "words", {"words": ["Absurdo", "ritmo"]}, (20,)))
    raw = {"vocabulary": ["absurdo", "invented", "RITMO"], "choices": [raw_item("c", ids=("E5.choice.c0", "E5.taste.c0"), fl=(8,), strength=0.5)]}
    p, _ = validate_portrait(raw, ev)
    assert p.vocabulary == ["Absurdo", "ritmo"]
    assert p.choices[0].evidence_ids == ["E5.choice.c0"]  # taste is not allowed in choices: only the choice fact survives
    p, _ = validate_portrait({"facets": [raw_item("f", ids=("E5.taste.c0", "E5.choice.c0"), fl=(4,))]}, ev)
    assert p.facets[0].evidence_ids == ["E5.taste.c0"]  # and the other way round


def test_validate_truncates_instead_of_failing():
    p, _ = validate_portrait({"facets": [{"name": "n" * 500, "description": "d" * 900, "evidence_ids": ["E3.favorites"] * 3,
                                          "films": [tc(1)] * 30, "strength": 7}]}, evidence())
    it = p.facets[0]
    assert len(it.name) <= 80 and len(it.description) <= 400 and it.strength == 1.0 and it.films == [tc(1)]
    ViewerPortrait.model_validate(p.model_dump())


def test_build_portrait_falls_back(cat):
    ev = evidence()

    def boom(prompt):
        raise RuntimeError("quota")
    assert build_portrait(ev, cat, generate=boom).source == "template"
    assert build_portrait(ev, cat, generate=lambda p: {"facets": [raw_item(ids=("nope",))]}).source == "template"
    assert build_portrait(ev, cat).source == "template"
    seen = []
    p = build_portrait(ev, cat, generate=lambda pr: seen.append(pr) or {"facets": [raw_item("ok")]})
    assert p.source == "llm" and "E3.favorites" in seen[0] and "Film 1" in seen[0]


def test_template_wording_and_contract(cat):
    ev = evidence(
        fact("E5.taste.summary", "taste", {"n_facets": 0}, n=50),
        fact("E4.choice.decade", "choice", {"buckets": ["<1960", "2010-19"], "diff": [0.1, -0.2], "significant_buckets": ["<1960", "2010-19"]}, (1, 2)),
        crew("nm4", "firm", share=0.8, top_franchise="Misión X"))
    p = template_portrait(ev, cat)
    ViewerPortrait.model_validate(p.model_dump())
    text = json.dumps(p.model_dump(), ensure_ascii=False).lower()
    assert "no te gusta" not in text and "a diferencia de" not in text
    assert p.source == "template" and p.summary and len(p.summary) <= 800
    assert any("igual de populares y de la misma época" in i.description for i in p.choices)
    assert any("te gusta parejo" in i.description for i in p.facets)
    tent = {i.evidence_ids[0]: i for i in p.facets + p.repels if i.evidence_ids[0].startswith("E11")}
    assert tent["E11.crew.nm2"].tentative and "parece que" in tent["E11.crew.nm2"].description.lower()
    assert tent["E11.crew.nm3"].tentative and tent["E11.crew.nm3"] in p.repels
    assert not tent["E11.crew.nm1"].tentative
    fr = tent["E11.crew.nm4"]
    assert "Misión X" in fr.name and "franquicia" in fr.description
    assert [i.name for i in p.blind_spots] == ["Ves menos cine de 2010-19"]


def test_prompt_has_evidence_and_no_cases(cat):
    pr = portrait_prompt(compact_evidence(evidence(), cat))
    assert "E3.favorites" in pr and "evidence_ids" in pr
