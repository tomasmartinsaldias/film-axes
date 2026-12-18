from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import EvidenceFact, HistoryItem
from ml.engine.viewer_evidence import choice_facts
from ml.engine.viewer_evidence.choice import MIN_N, _components
from tests.test_viewer_evidence_taste import D0, N_REAL, make_cat, no_extras, tt

K = 200


def hist(ids, start=D0):
    return [HistoryItem(tt(int(i)), 3.5, start + timedelta(days=k), None, False) for k, i in enumerate(ids)]


def run(h, cat, **kw):
    return choice_facts(h, cat, stage_start=D0, extras=no_extras(), n_boot=300, **kw)


def by_id(facts):
    return {f.id: f for f in facts}


def comp_scores(cat):
    return _components(cat)["scores"][:, 0]


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    return make_cat(tmp_path_factory.mktemp("c"), True)


@pytest.fixture
def conf(tmp_path_factory):
    """Catalog where votes grow with the latent direction (popularity confounds component 0)."""
    c = make_cat(tmp_path_factory.mktemp("conf"), True)
    rng = np.random.default_rng(5)
    votes = np.exp(7 + 1.5 * c.latent + 0.4 * rng.normal(size=len(c.latent))).astype(int) + 1000
    c.df = c.df.with_columns(pl.Series("num_votes", votes))
    return c


def test_planted_choice_is_reported_toward_positive(cat):
    s = comp_scores(cat)
    top = np.flatnonzero(np.arange(len(s)) < N_REAL)
    top = top[np.argsort(-s[top])[:300]]
    ids = np.random.default_rng(0).choice(top, 120, replace=False)
    f = by_id(run(hist(ids), cat))
    assert "E5.choice.c0" in f
    v = f["E5.choice.c0"].values
    assert v["direction"] == "toward_positive" and v["d"] >= 0.3 and v["ci"][0] > 0
    assert len(v["terms_toward"]) == 7 and len(v["terms_away"]) == 3 and 0 < len(f["E5.choice.c0"].films) <= 6
    assert f["E5.choice.summary"].values["n_reported"] <= 4


def test_negative_pole_direction(cat):
    s = comp_scores(cat)
    bot = np.argsort(s[:N_REAL])[:300]
    ids = np.random.default_rng(1).choice(bot, 120, replace=False)
    v = by_id(run(hist(ids), cat))["E5.choice.c0"].values
    assert v["direction"] == "toward_negative" and v["d"] <= -0.3


def test_random_sample_reports_nothing(cat):
    clean = 0
    for seed in range(20):
        ids = np.random.default_rng(100 + seed).choice(N_REAL, 150, replace=False)
        clean += by_id(run(hist(ids), cat, seed=seed))["E5.choice.summary"].values["n_reported"] == 0
    assert clean >= 18


def test_popularity_matching_removes_confound(conf):
    votes = conf.df["num_votes"].to_numpy()[:N_REAL]
    ids = np.argsort(-votes)[:150]  # only the most voted films
    f = by_id(run(hist(ids), conf))
    d_matched = abs(f["E5.choice.c0"].values["d"]) if "E5.choice.c0" in f else None
    s = comp_scores(conf)
    naive = abs(s[ids].mean() - s[:N_REAL].mean()) / s[:N_REAL].std()
    assert naive > 0.8  # without matching the confound is strong
    assert d_matched is None or d_matched < naive / 2
    assert "E5.choice.c0" not in f or d_matched < 0.5 * naive


def test_insufficient(cat):
    f = run(hist(np.arange(MIN_N - 1)), cat)
    assert [x.id for x in f] == ["E5.choice.insufficient"]
    assert run([], cat)[0].id == "E5.choice.insufficient"


def test_undated_and_fallback_scope(cat):
    ids = np.arange(100)
    old = hist(ids, start=D0 - timedelta(days=400))  # all before stage_start -> fallback to all dated
    assert by_id(run(old, cat))["E5.choice.summary"].values["scope"] == "all_dated"
    cur = by_id(run(hist(ids), cat))["E5.choice.summary"].values["scope"]
    assert cur == "current_stage"
    undated = [HistoryItem(h.tconst, h.rating, None, None, False) for h in old]
    assert run(undated, cat)[0].id == "E5.choice.insufficient"


def test_own_films_excluded_from_baseline(cat):
    ids = np.random.default_rng(3).choice(N_REAL, 100, replace=False)
    f = by_id(run(hist(ids), cat))
    assert f["E5.choice.summary"].values["n"] == 100  # nothing dropped: baseline cells exist without own films
    # a viewer who saw every real-genome film leaves an empty baseline: if own films were not excluded,
    # they would be matched against themselves and the result would not be insufficient
    g = run(hist(np.arange(N_REAL)), cat)
    assert g[0].id == "E5.choice.insufficient" and g[0].values["n"] == 0


def test_schema_and_caps(cat):
    s = comp_scores(cat)
    ids = np.argsort(-s[:N_REAL])[:150]
    for x in run(hist(ids), cat):
        EvidenceFact.model_validate(x.model_dump())
        assert x.kind == "choice" and len(x.films) <= 20


def test_keyword_space_does_not_silently_return_nothing(tmp_path):  # audit #202: NaN rows (<5 keywords) poisoned the mean
    from tests.test_viewer_evidence_taste import make_kw_cat
    kc = make_kw_cat(tmp_path)
    s = _components(kc, "keywords")["scores"][:, 0]
    ok = np.flatnonzero(np.isfinite(s))
    ids = ok[np.argsort(-s[ok])][:150]
    f = by_id(choice_facts(hist(ids), kc, stage_start=D0, extras=no_extras(), n_boot=300, space="keywords"))
    assert "E5.choice.c0" in f and f["E5.choice.c0"].values["direction"] == "toward_positive"
