"""D-255: portrait layer 2 (compaction, validation, template) on synthetic evidence; no network, no real data."""

import json

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, EvidenceFact, EvidenceFilm, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import load_catalog
from ml.engine.viewer_portrait import (MAX_COMPACT_CHARS, build_portrait, compact_evidence, portrait_prompt,
                                       portrait_items, template_portrait, validate_portrait)

N = 60


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("catalog")
    pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(N)], "title": [f"Film {i}" for i in range(N)],
        "year": np.where(np.arange(N) < 40, 1990, 2005).astype(np.int16), "average_rating": [7.0] * N, "num_votes": [10_000] * N,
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
    assert [i.name for i in p.blind_spots] == ["Ves menos cine de los 2010"]




def _by(items, prefix):
    return next(i for i in items if i.name.startswith(prefix))


def test_decade_items_carry_only_films_of_their_range(cat):
    dec = fact("E4.choice.decade", "choice", {"buckets": ["<1960", "1980-99", "2000-09"], "diff": [0.1, 0.2, -0.2],
                                              "significant_buckets": ["<1960", "1980-99", "2000-09"]}, (1, 2, 45, 46))
    p = template_portrait(evidence(dec), cat)
    assert _by(p.choices, "Ves más cine anterior a 1960").films == []
    assert _by(p.choices, "Ves más cine de 1980 a 1999").films == [tc(1), tc(2)]
    assert p.blind_spots[0].name == "Ves menos cine de los 2000" and p.blind_spots[0].films == [tc(45), tc(46)]
    vp = fact("E4.choice.votes_pct", "choice", {"significant": True, "diff": 0.3}, (1, 2))
    assert _by(template_portrait(evidence(vp), cat).choices, "Películas muy vistas").films == []


def test_summary_is_faithful_and_second_person(cat):
    ev = evidence(fact("E5.taste.summary", "taste", {"n_facets": 0}, n=50))
    p = template_portrait(ev, cat)
    sm = p.summary
    assert "Le gusta" not in sm and sm.startswith("Dentro de lo que elegís ver, te gusta parejo.")
    firm, tent = sm.split("A confirmar:")
    assert "nm1" in firm and "nm2" not in firm and "nm3" not in firm and "Gusto parejo" not in firm
    assert "nm2" in tent and "nm3" in tent


def test_sections_ordered_by_strength_tentative_last(cat):
    p = template_portrait(evidence(), cat)
    keys = [(i.tentative, i.strength is None, -(i.strength or 0)) for i in p.facets]
    assert keys == sorted(keys) and any(i.tentative for i in p.facets)


def test_below_consensus_is_a_repel_and_agreement_change_is_drift(cat):
    gaps = [{"tconst": tc(1), "title": "Film 1", "rating": 3.0}]
    ag = {"current": {"spearman": 0.4, "n": 50}, "previous": {"spearman": 0.63, "n": 50}, "change": {"value": -0.23, "significant": True}}
    ev = evidence(fact("E7.above_consensus", "consensus", {"gaps": gaps}, (1,)), fact("E7.below_consensus", "consensus", {"gaps": gaps}, (1,)),
                  fact("E7.agreement_by_stage", "consensus", ag, (2,)))
    p = template_portrait(ev, cat)
    assert [i.evidence_ids for i in p.repels if i.evidence_ids[0].startswith("E7")] == [["E7.below_consensus"]]
    assert [i.evidence_ids for i in p.facets if i.evidence_ids[0].startswith("E7")] == [["E7.above_consensus"]]
    assert p.drift.away[0].name == "Coincidís menos con IMDb" and "0.63" in p.drift.away[0].description
    ag["change"]["significant"] = False
    assert not [i for i in template_portrait(evidence(fact("E7.agreement_by_stage", "consensus", ag, (2,))), cat).drift.away if "IMDb" in i.name]


def test_director_burst_inside_franchise_burst_is_dropped(cat):
    bursts = [{"type": "collection", "name": "Saga", "count": 3, "start": "a", "end": "b", "tconsts": [tc(1), tc(2), tc(3)]},
              {"type": "director", "name": "Dir", "count": 4, "start": "a", "end": "b", "tconsts": [tc(1), tc(2), tc(40), tc(41)]},
              {"type": "director", "name": "Otro", "count": 2, "start": "a", "end": "b", "tconsts": [tc(7), tc(8)]}]
    p = template_portrait(evidence(fact("E8.bursts", "obsession", {"bursts": bursts}, (1, 2, 3))), cat)
    assert [i.name for i in p.choices if i.name.startswith("Maratón")] == ["Maratón: Saga", "Maratón: Otro"]


def test_prompt_does_not_claim_popularity_baseline_for_all_choice(cat):
    pr = portrait_prompt(portrait_items(evidence(), cat))
    assert "en los demás contra el catálogo en general" in pr


def _bursts_fact():
    bursts = [{"type": "collection", "name": "Vieja", "count": 3, "start": "2022-01-01", "end": "2022-01-20", "in_current_stage": False,
               "tconsts": [tc(20), tc(21), tc(22)]},
              {"type": "collection", "name": "Nueva", "count": 3, "start": "2026-01-01", "end": "2026-01-20", "in_current_stage": True,
               "tconsts": [tc(30), tc(31), tc(32)]}]
    return fact("E8.bursts", "obsession", {"bursts": bursts}, (20, 21, 22, 30, 31, 32))


def test_old_stage_burst_is_left_out_of_compact_and_template(cat):
    ev = evidence(_bursts_fact())
    names = [i.name for i in template_portrait(ev, cat).choices]
    assert "Maratón: Nueva" in names and "Maratón: Vieja" not in names
    c = next(f for f in compact_evidence(ev, cat)["facts"] if f["id"] == "E8.bursts")
    assert [b["name"] for b in c["values"]["bursts"]] == ["Nueva"]
    assert {x["tconst"] for x in c["films"]} == {tc(30), tc(31), tc(32)}



def _llm(ev, cat, **over):
    """A well-behaved LLM answer for every template item, with per-item overrides."""
    items = portrait_items(ev, cat)
    out = {i["id"]: {"name": "N " + i["borrador"]["name"][:20], "description": "Texto del modelo sobre " + i["id"]} for i in items}
    out.update(over)
    return items, out


def test_llm_rewrites_fixed_template_items_and_code_marks_tentative(cat):
    ev = evidence()
    items, raw = _llm(ev, cat)
    p, d = validate_portrait(raw, ev, cat)
    t = template_portrait(ev, cat)
    assert d == [] and p.source == "llm" and p.summary
    assert [i.evidence_ids for i in p.facets] == [i.evidence_ids for i in t.facets]  # same items, same order
    assert [i.tentative for i in p.facets] == [i.tentative for i in t.facets] and any(i.tentative for i in p.facets)
    assert all(i.description.startswith("Texto del modelo") for i in p.facets + p.choices)
    assert p.vocabulary == t.vocabulary
    ViewerPortrait.model_validate(p.model_dump())


def test_omitted_item_keeps_template_text(cat):
    ev = evidence()
    items, raw = _llm(ev, cat)
    gone = next(i["id"] for i in items if i["id"].startswith("facets.E11.crew.nm2"))
    del raw[gone]
    p, d = validate_portrait(raw, ev, cat)
    t = template_portrait(ev, cat)
    assert d == [{"item_id": gone, "reason": "no_devuelto"}]
    kept = next(i for i in p.facets if i.evidence_ids == ["E11.crew.nm2"])
    assert kept.description == next(i for i in t.facets if i.evidence_ids == ["E11.crew.nm2"]).description and kept.tentative
    assert len(p.facets) == len(t.facets)  # coverage: nothing lost


def test_foreign_film_title_sends_item_back_to_template(cat):
    ev = evidence()
    items, raw = _llm(ev, cat)
    iid = "facets.E3.favorites"
    raw[iid] = {"name": "Favoritas", "description": "Te marcaron Film 1 y también Film 8."}  # Film 8 is in the package but not among this item's films
    ok = "facets.E11.crew.nm1"
    raw[ok] = {"name": "Equipo", "description": "Sube tus notas en Film 1, Film 2 y Film 3."}  # its own films
    p, d = validate_portrait(raw, ev, cat)
    assert {"item_id": iid, "reason": "titulo_ajeno", "detail": "Film 8"} in d
    fav = next(i for i in p.facets if i.evidence_ids == ["E3.favorites"])
    assert fav.description.startswith("Tus notas más altas")  # template text
    assert next(i for i in p.facets if i.evidence_ids == ["E11.crew.nm1"]).description.startswith("Sube tus notas")


def test_extra_item_ignored_and_firm_item_cannot_hedge(cat):
    ev = evidence()
    items, raw = _llm(ev, cat)
    raw["facets.E9.inventado"] = {"name": "x", "description": "y"}
    raw["facets.E11.crew.nm1"] = {"name": "Equipo", "description": "Parece que sube tus notas."}  # firm: must be affirmed
    raw["facets.E11.crew.nm2"] = {"name": "Otro", "description": "Parece que sube tus notas. ¿Es así?"}  # tentative: fine
    p, d = validate_portrait(raw, ev, cat)
    reasons = {(x["item_id"], x["reason"]) for x in d}
    assert ("facets.E9.inventado", "item_extra") in reasons and ("facets.E11.crew.nm1", "tono_incorrecto") in reasons
    assert len(p.facets) == len(template_portrait(ev, cat).facets)
    assert next(i for i in p.facets if i.evidence_ids == ["E11.crew.nm2"]).name == "Otro"


def test_invalid_and_overlong_text(cat):
    ev = evidence()
    items, raw = _llm(ev, cat)
    raw["facets.E3.favorites"] = {"name": "n" * 500, "description": "d" * 900}
    raw["repels.E5.taste.c1"] = {"name": "", "description": "x"}
    p, d = validate_portrait(raw, ev, cat)
    fav = next(i for i in p.facets if i.evidence_ids == ["E3.favorites"])
    assert len(fav.name) <= 80 and len(fav.description) <= 400
    assert [x for x in d if x["reason"] == "item_invalido"] == [{"item_id": "repels.E5.taste.c1", "reason": "item_invalido"}]
    q, _ = validate_portrait([{"id": i["id"], "name": "a", "description": "b"} for i in items], ev, cat)  # list form (structured output)
    assert q.source == "llm"


def test_build_portrait_flow_and_fallbacks(cat):
    ev = evidence()

    def boom(prompt):
        raise RuntimeError("quota")
    assert build_portrait(ev, cat, generate=boom).source == "template"
    assert build_portrait(ev, cat, generate=lambda p: {"nada": {}}).source == "template"
    assert build_portrait(ev, cat).source == "template"
    seen = []
    items, raw = _llm(ev, cat)
    p = build_portrait(ev, cat, generate=lambda pr: seen.append(pr) or raw)
    assert p.source == "llm" and "facets.E3.favorites" in seen[0] and "Film 1" in seen[0] and '"tentative": true' in seen[0]


def test_item_ids_are_stable_and_unique(cat):
    ev = evidence(fact("E4.choice.decade", "choice", {"buckets": ["<1960", "1980-99"], "diff": [0.1, 0.2],
                                                       "significant_buckets": ["<1960", "1980-99"]}, (1, 2)))
    ids = [i["id"] for i in portrait_items(ev, cat)]
    assert len(ids) == len(set(ids)) and "facets.E11.crew.nm1" in ids and "choices.E4.choice.decade#2" in ids
    assert ids == [i["id"] for i in portrait_items(ev, cat)]
