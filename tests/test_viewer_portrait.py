"""D-255: portrait layer 2 (compaction, validation, template) on synthetic evidence; no network, no real data."""

import json

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, EvidenceFact, EvidenceFilm, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import load_catalog
from ml.engine.viewer_portrait import (MAX_COMPACT_CHARS, build_portrait, compact_evidence,
                                       archetype_input, archetype_prompt, template_portrait, validate_archetype)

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


def rich_evidence():
    return evidence(
        fact("E5.choice.c5", "choice", {"terms_toward": ["memory loss", "tricky"], "terms_away": ["silly"], "direction": "toward_positive", "d": 0.4}, (20, 21)),
        fact("E9.words", "words", {"words": ["absurdo", "ritmo"]}, (22,)),
        fact("E4.drift.decade", "drift", {"buckets": ["<1960"], "diff": [0.1], "significant_buckets": ["<1960"]}, (23,)),
        crew("nm4", "firm", share=0.8, top_franchise="Misión X", fl=(24, 25)))


def good_answer(**over):
    a = {"name": "Espectador de giros", "description": "Te mueven las tramas con memoria y engaño, como Film 20 y Film 21.",
         "evidence_ids": ["E5.choice.c5", "E3.favorites"], "films": [tc(20), tc(1)],
         "component_names": [{"id": "E5.choice.c5", "name": "Intriga y memoria"}, {"id": "E5.taste.c0", "name": "Atmósfera densa"}]}
    a.update(over)
    return a


def test_archetype_input_is_firm_evidence_only(cat):
    inp = archetype_input(rich_evidence(), cat)
    ids = [p["id"] for p in inp["piezas"]]
    assert "E3.favorites" in ids and "E5.choice.c5" in ids and "E5.taste.c0" in ids and "E9.words" in ids
    assert "E11.crew.nm1" in ids and "E11.crew.nm4" in ids          # firm only: nm2 (hint) and nm3 (probable) stay out
    assert "E11.crew.nm2" not in ids and "E11.crew.nm3" not in ids and not any(i.startswith("E4.") for i in ids)
    assert next(p for p in inp["piezas"] if p["id"] == "E11.crew.nm4")["franquicia"] == "Misión X"
    assert "franquicia" not in next(p for p in inp["piezas"] if p["id"] == "E11.crew.nm1")  # share 0.2 < 0.5
    assert "Film 20" in archetype_prompt(inp) and "E5.choice.c5" in archetype_prompt(inp)


def test_valid_archetype_and_component_names(cat):
    ev = rich_evidence()
    p, d = validate_archetype(good_answer(), ev, cat)
    t = template_portrait(ev, cat)
    assert d == [] and p.source == "llm" and p.archetype.name == "Espectador de giros" and p.archetype.tentative is False
    assert [i.evidence_ids for i in p.facets] == [i.evidence_ids for i in t.facets]  # the rest is the template's
    assert next(i for i in p.choices if i.evidence_ids == ["E5.choice.c5"]).name == "Intriga y memoria"
    assert next(i for i in p.facets if i.evidence_ids == ["E5.taste.c0"]).name == "Atmósfera densa"
    assert p.summary and "Intriga y memoria" in p.summary
    ViewerPortrait.model_validate(p.model_dump())


@pytest.mark.parametrize("over,reason", [
    ({"films": [tc(1), tc(50)]}, "pelicula_fuera_del_input"),                       # film not in any piece
    ({"evidence_ids": ["E5.choice.c5", "E4.drift.decade"]}, "id_inexistente"),       # drift is not in the input
    ({"evidence_ids": ["E11.crew.nm2"]}, "id_inexistente"),                          # hint never reaches the LLM
    ({"description": "Te gustó Film 30, que no está en lo que se le pasó."}, "titulo_ajeno"),  # in the package, not the input
    ({"description": "Te mueven los giros (tt0000055)."}, "id_en_texto"),  # tt not in the input: not repaired
    ({"evidence_ids": []}, "sin_evidencia"), ({"name": ""}, "arquetipo_invalido")])
def test_bad_archetype_leaves_portrait_untouched(cat, over, reason):
    ev = rich_evidence(); ev = ev.model_copy(update={"facts": ev.facts + [fact("E7.above_consensus", "consensus", {"gaps": [{"tconst": tc(30), "title": "Film 30", "rating": 3.0}]}, (30,))]})
    t = template_portrait(ev, cat)
    p, d = validate_archetype(good_answer(**over), ev, cat)
    assert p == t and p.archetype is None and p.source == "template" and d[0]["reason"] == reason


def test_invalid_component_name_is_dropped_alone(cat):
    ev = rich_evidence()
    p, d = validate_archetype(good_answer(component_names=[{"id": "E5.choice.c5", "name": "Intriga"}, {"id": "E3.favorites", "name": "Mal"}, {"id": "zzz", "name": "x"}]), ev, cat)
    assert p.archetype is not None and [x["reason"] for x in d] == ["nombre_de_componente_invalido"] * 2
    assert next(i for i in p.choices if i.evidence_ids == ["E5.choice.c5"]).name == "Intriga"


def test_build_portrait_flow_and_fallbacks(cat):
    ev = rich_evidence()
    t = template_portrait(ev, cat)

    def boom(prompt):
        raise RuntimeError("quota")
    assert build_portrait(ev, cat, generate=boom) == t and build_portrait(ev, cat) == t
    assert build_portrait(ev, cat, generate=lambda p: {"name": "x"}) == t
    seen = []
    p = build_portrait(ev, cat, generate=lambda pr: seen.append(pr) or good_answer())
    assert p.archetype and "E3.favorites" in seen[0] and "E11.crew.nm2" not in seen[0]


def test_summary_and_choice_names_dedupe(cat):
    ev = evidence(crew("nm4", "firm", share=0.8, top_franchise="Misión X", fl=(24, 25)), crew("nm5", "firm", share=0.8, top_franchise="Misión X", fl=(24, 26)))
    assert template_portrait(ev, cat).summary.count("Franquicia Misión X") == 1


def test_watchlist_type_items_by_tier(cat):
    wt = lambda k, **v: fact(f"E10.type.c{k}", "watchlist", {"terms_toward": ["slow burn", "noir"], "terms_away": ["silly"], "d": 0.3, **v}, (40 + k, 41 + k))  # noqa: E731
    ev = evidence(wt(0, tier="firm"), wt(1, tier="probable"), wt(2), wt(3, tier="firm", label_mismatch=True))
    p = template_portrait(ev, cat)
    by = {i.evidence_ids[0]: i for i in p.choices if i.evidence_ids[0].startswith("E10.type")}
    assert not by["E10.type.c0"].tentative and by["E10.type.c0"].description.startswith("Agregás más películas del tipo slow burn, noir y menos del tipo silly")
    assert by["E10.type.c1"].tentative and by["E10.type.c1"].description.startswith("Parece que agregás más") and "¿Es así?" in by["E10.type.c1"].description
    assert not by["E10.type.c2"].tentative  # no tier = firm
    assert "slow burn" not in by["E10.type.c3"].description and "slow burn" not in by["E10.type.c3"].name and by["E10.type.c3"].films
    ids = [x["id"] for x in archetype_input(ev, cat)["piezas"]]
    assert "E10.type.c0" in ids and "E10.type.c2" in ids and "E10.type.c1" not in ids
    assert "tags" not in next(x for x in archetype_input(ev, cat)["piezas"] if x["id"] == "E10.type.c3")
    template_portrait(evidence(), cat)  # no watchlist kind: still fine


def _named(pid, name, tier, fl, **kw):
    f = crew(pid, tier, share=0.8, top_franchise="Misión X", fl=fl, **kw)
    return f.model_copy(update={"values": {**f.values, "name": name}})


def test_people_of_one_franchise_are_one_item(cat):
    a, b = _named("nmA", "Ana", "firm", (24, 25)), _named("nmB", "Beto", "firm", (24, 26))
    ev = evidence(a, b)
    its = [i for i in template_portrait(ev, cat).facets if i.name == "Franquicia Misión X"]
    assert len(its) == 1 and its[0].evidence_ids == ["E11.crew.nmA", "E11.crew.nmB"] and not its[0].tentative
    assert "Ana y Beto" in its[0].description and "casi todas sus películas son de la franquicia Misión X" in its[0].description
    assert its[0].films == [tc(24), tc(25), tc(26)]
    title = cat.df["title"][cat.idx[tc(24)]]  # shared by both people: named once in the text
    assert its[0].description.count(f"{title} (") == 1
    mixed = [i for i in template_portrait(evidence(a, _named("nmC", "Cleo", "probable", (24, 27))), cat).facets if i.name == "Franquicia Misión X"][0]
    both = [i for i in template_portrait(evidence(_named("nmC", "Cleo", "probable", (24, 27)), _named("nmD", "Dani", "hint", (24, 28))), cat).facets
            if i.name == "Franquicia Misión X"][0]
    assert not mixed.tentative and both.tentative and both.description.startswith("Parece que")
    other = template_portrait(evidence(a, _named("nmE", "Eli", "firm", (24, 29), direction="below")), cat)  # opposite direction: not merged
    assert sum(i.name.startswith("Franquicia") for i in other.facets + other.repels) == 2


def test_summary_starts_with_archetype_and_skips_meta_items(cat):
    ev = rich_evidence()
    base = template_portrait(ev, cat).summary
    for meta in ("Tus notas más altas", "Tus notas más bajas", "Lo que escribís", "consenso"):
        assert meta not in base
    p, _ = validate_archetype(good_answer(), ev, cat)
    assert p.summary.startswith("Espectador de giros.") and "Intriga y memoria" in p.summary
    assert p.summary.index("A confirmar") > p.summary.index("Elegís ver")


def test_ids_in_prose_are_sanitized_before_validation(cat):
    ev = rich_evidence()
    p, d = validate_archetype(good_answer(
        name="Rasgo (E5.choice.c5)",
        description=f"Te mueven Film 20 ({tc(20)}) y {tc(21)}, además de (E5.choice.c5: {tc(1)}) y E3.favorites."), ev, cat)
    assert d == [] and p.archetype is not None
    assert p.archetype.name == "Rasgo"
    assert p.archetype.description == "Te mueven Film 20 y Film 21, además de (Film 1) y."
    q, d2 = validate_archetype(good_answer(description=f"Te mueven {tc(20)} y {tc(58)}."), ev, cat)  # tt58 is not in the input
    assert q.archetype is None and d2[0]["reason"] == "id_en_texto"


def test_summary_lists_every_tentative_name_or_counts_the_rest(cat):
    def _named(pid, name, tier, fl, **kw):
        f = crew(pid, tier, share=0.1, fl=fl)
        return f.model_copy(update={"values": {**f.values, "name": name}})
    many = [_named(f"np{i}", f"Persona {i}", "hint", (24, 25)) for i in range(6)]
    base = evidence(*many)
    sm = template_portrait(base, cat).summary
    assert all(f"Persona {i}" in sm for i in range(6)) and "más" not in sm.split("A confirmar")[1]
    long = [_named(f"nx{i}", f"P{i} nombre larguísimo " + "x" * 60, "hint", (24, 25)) for i in range(12)]
    sm = template_portrait(evidence(*long), cat).summary
    assert len(sm) <= 800 and "…y " in sm and sm.endswith(" más.")


def test_validation_bug_is_logged_and_never_breaks_the_portrait(cat, monkeypatch, caplog):
    import ml.engine.viewer_portrait as vp
    ev = rich_evidence()
    monkeypatch.setattr(vp, "validate_archetype", lambda *a, **k: 1 / 0)
    with caplog.at_level("ERROR"):
        p = vp.build_portrait(ev, cat, generate=lambda pr: good_answer())
    assert p == template_portrait(ev, cat) and p.archetype is None and "validate_archetype failed" in caplog.text
