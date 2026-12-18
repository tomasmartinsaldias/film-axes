from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.viewer_evidence import crew
from ml.engine.viewer_evidence.crew import _candidates, _person_step, crew_facts

N, N_DIR, PER = 400, 20, 15
D0 = date(2024, 1, 1)


def tt(i):
    return f"tt{i:07d}"


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("crew")
    rng = np.random.default_rng(3)
    dirs = [[f"nm{i % N_DIR:07d}"] if i < N_DIR * PER else [] for i in range(N)]
    pl.DataFrame({
        "tconst": [tt(i) for i in range(N)], "year": (1950 + np.arange(N) % 70).tolist(),
        "runtime_minutes": (80 + np.arange(N) % 60).tolist(),
        "average_rating": np.round(rng.uniform(4, 9, N), 1).tolist(), "num_votes": (1000 + rng.integers(0, 100000, N)).tolist(),
        "director_ids": dirs, "director_names": [[f"Dir {d[0][-2:]}"] if d else [] for d in dirs],
        **{f"ax_{a}": np.zeros(N, dtype=np.float32) for a in AXES},
    }).write_parquet(path / "catalog_7axes.parquet")
    return load_catalog(path)


def extras(groups=None):
    groups = groups or {}
    return pl.DataFrame({"tconst": list(groups), "collection": list(groups.values())},
                        schema={"tconst": pl.Utf8, "collection": pl.Utf8})


def history(planted: bool, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k, i in enumerate(rng.permutation(N_DIR * PER)[:240]):
        base = 1.0 + 4.0 * ((i % N_DIR) / (N_DIR - 1)) if planted else 3.0
        r = float(np.clip(np.round((base + rng.normal(0, 0.4 if planted else 1.2)) * 2) / 2, 0.5, 5))
        out.append(HistoryItem(tt(int(i)), r, D0 + timedelta(days=k), None))
    return out


def test_gate_fails_on_random_ratings(cat):
    facts = crew_facts(history(False), cat, stage_start=None, extras=extras(), n_perm_gate=40, n_perm=100)
    assert [f.id for f in facts] == ["E11.insufficient"]
    assert facts[0].values["reason"] == "crew_not_predictive" and "gate_p" in facts[0].values


def test_too_few_films(cat):
    facts = crew_facts(history(True)[:30], cat, stage_start=None, extras=extras())
    assert facts[0].id == "E11.insufficient" and facts[0].values["reason"] == "too_few_films"


def test_planted_directors_are_reported_with_wording_keys_only(cat):
    facts = crew_facts(history(True), cat, stage_start=None, extras=extras(), n_perm_gate=40, n_perm=300, n_placebo=3)
    summ = next(f for f in facts if f.id == "E11.summary")
    people = [f for f in facts if f.id.startswith("E11.crew.")]
    by_tier = summ.values["n_by_tier"]
    assert people and summ.values["n_reported"] == sum(by_tier.values()) >= len(people)
    assert {"placebo_share", "placebo_mean_by_tier"} <= set(summ.values)
    assert {f.values["direction"] for f in people} == {"above", "below"}
    for f in people:
        assert f.kind == "crew" and f.values["name"].startswith("Dir ") and f.films and f.values["roles"] == ["director"]
        assert "no te gusta" not in str(f.values).lower()
    assert facts == crew_facts(history(True), cat, stage_start=None, extras=extras(), n_perm_gate=40, n_perm=300, n_placebo=3)


def test_person_inside_one_franchise_is_excluded(cat):
    rows = np.arange(N_DIR * PER)
    own = np.arange(len(rows))  # every film its own unit
    assert any(c["person_id"] == "nm0000003" for c in _candidates(cat, rows, own))
    one = own.copy()
    one[np.flatnonzero(rows % N_DIR == 3)] = 10_000  # all films of nm0000003 in one collection
    assert not any(c["person_id"] == "nm0000003" for c in _candidates(cat, rows, one))


def test_consistency_filter_excludes_mixed_person(monkeypatch):
    y = np.concatenate([np.full(4, 1.0), np.full(4, 0.49), np.full(4, 0.99), np.linspace(0.0, 0.45, 40), np.linspace(0.51, 0.98, 40)])
    mixed = {"person_id": "mixed", "roles": ["director"], "ix": np.arange(8)}      # 4 high, 4 just below the median
    steady = {"person_id": "steady", "roles": ["director"], "ix": np.arange(8, 12)}  # 4 films far above
    got = {c["person_id"] for c in _person_step([mixed, steady], y, np.random.default_rng(0), 400)}
    assert got == {"steady"}
    monkeypatch.setattr(crew, "MIN_CONSISTENCY", 0.0)
    assert "mixed" in {c["person_id"] for c in _person_step([mixed, steady], y, np.random.default_rng(0), 400)}


def test_gate_fails_closed_on_non_finite_statistics(monkeypatch):
    rng = np.random.default_rng(0)
    A, ctrl, units = np.zeros((60, 60)), rng.normal(size=(60, 2)), np.arange(60)
    rho, p = crew._gate(A, ctrl, np.full(60, 0.5), units, rng, 20)  # constant y: Spearman undefined
    assert np.isnan(rho) and p == 1.0
    stats = iter([0.3] + [float("nan")] * 20)  # finite observed, undefined null
    monkeypatch.setattr(crew, "_gate_stat", lambda *a: next(stats))
    assert crew._gate(A, ctrl, rng.uniform(size=60), units, rng, 20) == (0.3, 1.0)


def test_effect_floor_excludes_significant_but_small_effect(monkeypatch):
    y = np.concatenate([np.full(40, 0.65), np.linspace(0.0, 1.0, 201)])  # shrunken effect 40*0.15/43 = 0.14 < 0.15
    small = {"person_id": "small", "roles": ["director"], "ix": np.arange(40)}
    assert [c["tier"] for c in _person_step([small], y, np.random.default_rng(0), 400)] == ["hint"]  # never firm
    monkeypatch.setattr(crew, "MIN_EFFECT", 0.0)
    assert [c["tier"] for c in _person_step([small], y, np.random.default_rng(0), 400)] == ["firm"]


def test_tiers_are_exclusive_with_their_thresholds():
    assert crew._tier(0.15, 0.001, 0.10) == "firm"
    assert crew._tier(-0.15, 0.001, 0.11) == "probable"
    assert crew._tier(0.15, 0.5, 0.35) == "probable"
    assert crew._tier(0.15, 0.10, 0.36) == "hint"
    assert crew._tier(-0.10, 0.10, 0.01) == "hint"  # small effect never goes above hint
    assert crew._tier(0.15, 0.11, 0.36) is None
    assert crew._tier(0.09, 0.001, 0.001) is None


def test_only_hints_are_capped_and_tiers_come_first(cat, monkeypatch):
    def fake(cands, y, rng, n_perm):
        tiers = ["hint"] * 12 + ["probable", "firm"]
        return [{**cands[i], "tier": t, "effect": 0.1 + i / 100, "p": 0.05, "q": 0.5, "above": True}
                for i, t in enumerate(tiers)]

    monkeypatch.setattr(crew, "_person_step", fake)
    facts = crew_facts(history(True), cat, stage_start=None, extras=extras(), n_perm_gate=40)
    people, summ = facts[:-1], facts[-1]
    assert [f.values["tier"] for f in people] == ["firm", "probable"] + ["hint"] * crew.MAX_HINTS
    assert [f.values["effect"] for f in people[2:]] == sorted((f.values["effect"] for f in people[2:]), reverse=True)
    assert min(f.values["effect"] for f in people[2:]) == pytest.approx(0.14)  # the 4 weakest hints are dropped
    assert summ.values["n_by_tier"] == {"firm": 1, "probable": 1, "hint": 12} and summ.values["n_reported"] == 14


def test_placebo_share_counts_firm_only(cat, monkeypatch):
    def fake(cands, y, rng, n_perm):  # every run, placebo included, finds hints and probables but no firm
        return [{**cands[i], "tier": t, "effect": 0.2, "p": 0.05, "q": 0.3, "above": True}
                for i, t in enumerate(["probable", "hint"])]

    monkeypatch.setattr(crew, "_person_step", fake)
    facts = crew_facts(history(True), cat, stage_start=None, extras=extras(), n_perm_gate=40, n_placebo=3)
    v = next(f for f in facts if f.id == "E11.summary").values
    assert v["placebo_share"] == 0 and v["placebo_mean_by_tier"] == {"firm": 0, "probable": 1, "hint": 1}


def test_person_names_empty_without_artifact(cat):
    assert cat.person_names == {}


def test_person_names_resolve_non_directors(cat, tmp_path):
    import shutil
    d = tmp_path / "art"
    shutil.copytree(cat.data_dir, d)
    pl.DataFrame({"person": ["nm0000003", "nm9999999"], "name": ["Real Name", "Composer X"]}).write_parquet(d / "person_names.parquet")
    c2 = load_catalog(d)
    assert c2.person_names["nm9999999"] == "Composer X"
    names = crew._names(c2)
    assert names["nm9999999"] == "Composer X" and names["nm0000003"] == "Real Name"  # IMDb name wins over director_names
    assert names["nm0000004"] == "Dir 04"  # falls back to director_names


def test_top_franchise_names_collection_or_none(cat):
    own = [i for i in range(N_DIR * PER) if i % N_DIR == 0][:10]  # 10 of nm0000000's films in a collection, rest loose
    facts = crew_facts(history(True), cat, stage_start=None, extras=extras({tt(i): "Saga X" for i in own}),
                       n_perm_gate=40, n_perm=300)
    people = {f.values["person_id"]: f.values for f in facts if f.id.startswith("E11.crew.")}
    assert "nm0000000" in people and "nm0000019" in people
    assert people["nm0000000"]["top_franchise"] == "Saga X" and people["nm0000000"]["top_franchise_share"] > 0.5
    assert people["nm0000019"]["top_franchise"] is None  # largest unit is a standalone film


def test_build_person_names_filters_to_catalog_crew():
    from ml.offline.build_person_names import build_person_names, catalog_people
    catalog = pl.DataFrame({"director_ids": [["nm1"]], "writer_ids": [["nm2", "nm1"]]})
    crew_roles = pl.DataFrame({"tconst": ["tt1"], "person": ["nm3"], "role": ["editor"]})
    names = pl.DataFrame({"nconst": ["nm1", "nm2", "nm3", "nm4"], "primaryName": ["A", "B", "C", "D"]}).lazy()
    out = build_person_names(names, catalog_people(catalog, crew_roles))
    assert dict(out.iter_rows()) == {"nm1": "A", "nm2": "B", "nm3": "C"}


def test_top_franchise_none_when_collection_has_one_film_of_the_person(cat):
    one = next(i for i in range(N_DIR * PER) if i % N_DIR == 19)  # a single film of nm0000019 in a collection
    facts = crew_facts(history(True), cat, stage_start=None, extras=extras({tt(one): "Saga Y"}), n_perm_gate=40, n_perm=300)
    people = {f.values["person_id"]: f.values for f in facts if f.id.startswith("E11.crew.")}
    assert "nm0000019" in people and people["nm0000019"]["top_franchise"] is None
