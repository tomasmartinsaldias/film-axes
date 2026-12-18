from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, EvidenceFact, HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.viewer_evidence import taste_facts
from ml.engine.viewer_evidence import taste
from ml.engine.viewer_evidence.taste import MIN_N, _eligible, _target

N, T, N_REAL = 1500, 40, 1200
D0 = date(2024, 1, 1)


def tt(i: int) -> str:
    return f"tt{i:07d}"


def make_cat(path, genome: bool):
    rng = np.random.default_rng(1)
    M = np.zeros((N, 7), dtype=np.float32)
    pl.DataFrame({
        "tconst": [tt(i) for i in range(N)], "title": [f"Film {i}" for i in range(N)],
        "year": (1940 + (np.arange(N) * 7) % 84).tolist(), "runtime_minutes": (80 + np.arange(N) % 60).tolist(),
        "average_rating": np.round(rng.uniform(4, 9, N), 1).tolist(), "num_votes": (1000 + rng.integers(0, 100000, N)).tolist(),
        **{f"ax_{a}": M[:, k] for k, a in enumerate(AXES)},
    }).write_parquet(path / "catalog_7axes.parquet")
    cat = load_catalog(path)
    if genome:
        f = rng.normal(size=N)  # one latent direction shared by tags 0-9, the rest is noise
        Z = rng.normal(size=(N, T))
        Z[:, :10] = f[:, None] + 0.5 * Z[:, :10]
        cat.genome_z = Z.astype(np.float16)
        cat.genome_tags = tuple(f"tag{i}" for i in range(T))
        cat.genome_real = np.arange(N) < N_REAL
        cat.latent = f
    return cat


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    return make_cat(tmp_path_factory.mktemp("g"), True)


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return make_cat(tmp_path_factory.mktemp("p"), False)


def no_extras():
    return pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})


def half(x):
    return float(np.clip(np.round(x * 2) / 2, 0.5, 5))


def history(cat, n, signal, seed, ids=None, start=D0, liked=0.3):
    rng = np.random.default_rng(seed)
    ids = rng.choice(N_REAL, n, replace=False) if ids is None else ids
    out = []
    for k, i in enumerate(ids):
        mu = 3.2 + signal * 1.0 * cat.latent[i]
        out.append(HistoryItem(tt(int(i)), half(mu + rng.normal(0, 0.6)), start + timedelta(days=k), None, bool(rng.random() < liked)))
    return out


def run(h, cat, stage_start=D0, **kw):
    return taste_facts(h, cat, stage_start=stage_start, extras=no_extras(), n_boot=150, n_perm=500, **kw)


def ids(facts):
    return {f.id: f for f in facts}


def test_planted_taste_is_reported_with_right_sign(cat):
    f = ids(run(history(cat, 160, 1.0, 0), cat))
    facets = [x for k, x in f.items() if k.startswith("E5.taste.c")]
    assert facets
    top = facets[0]
    assert top.values["sign"] == "likes" and top.values["scope"] == "current_stage"
    assert sum(t in {f"tag{i}" for i in range(10)} for t in top.values["tags_positive"]) >= 6
    assert f["E5.taste.summary"].values["n_facets"] == len(facets)
    assert "E6.surprises" in f and f["E6.surprises"].kind == "surprise"


def test_negative_direction_repels(cat):
    f = ids(run(history(cat, 160, -1.0, 1), cat))
    facets = [x for k, x in f.items() if k.startswith("E5.taste.c")]
    assert facets and facets[0].values["sign"] == "repels"


def test_pure_noise_has_no_facets_in_most_seeds(cat):
    hits = sum(any(x.id.startswith("E5.taste.c") for x in run(history(cat, 150, 0.0, s), cat, seed=s)) for s in range(40))
    assert hits <= 6  # BH at q=0.10: ~10% of no-signal viewers may get a facet (12/100 measured for Spearman here); <=15% of 40


def test_heart_breaks_ties_and_unrated_heart_is_imputed(cat):
    h = [HistoryItem(tt(0), 4.0, D0, None, True), HistoryItem(tt(1), 4.0, D0, None, False),
         HistoryItem(tt(2), 3.0, D0, None, False), HistoryItem(tt(3), None, D0, None, True),
         HistoryItem(tt(4), None, D0, None, False)]
    recs = _eligible(h, cat, D0)
    assert [r["tconst"] for r in recs] == [tt(0), tt(1), tt(2), tt(3)]  # unrated, unhearted dropped
    assert recs[3]["eff"] == 4.0  # median rating of the hearted + rated films
    y = _target(recs)
    assert y[0] > y[1] > y[2] and y[3] == y[0]


def test_imputed_rating_between_half_stars_keeps_heart_order(cat):  # audit #196: 3.75 must not tie with an unhearted 4.0
    h = [HistoryItem(tt(0), 3.5, D0, None, True), HistoryItem(tt(1), 4.0, D0, None, True),
         HistoryItem(tt(2), 4.0, D0, None, False), HistoryItem(tt(3), None, D0, None, True)]
    recs = _eligible(h, cat, D0)
    assert recs[3]["eff"] == 3.75
    y = _target(recs)
    assert y[1] > y[2] > y[3] > y[0]


def test_small_current_scope_falls_back_to_all_and_ranks_within_group(cat):
    cur = history(cat, 30, 1.0, 2, ids=np.arange(30), start=D0)
    old = history(cat, 90, 1.0, 3, ids=np.arange(30, 120), start=D0 - timedelta(days=400))
    undated = [HistoryItem(h.tconst, h.rating, None, None, h.liked) for h in history(cat, 20, 1.0, 4, ids=np.arange(120, 140))]
    f = ids(run(cur + old + undated, cat, stage_start=D0))
    assert f["E5.taste.summary"].values["scope"] == "all" and f["E5.taste.summary"].values["n"] == 140
    recs = _eligible(cur + old + undated, cat, D0)
    y = _target(recs)
    for g in ("cur", "prev", "undated"):
        yy = y[[i for i, r in enumerate(recs) if r["group"] == g]]
        assert 0 < yy.min() and yy.max() <= 1 and abs(yy.mean() - 0.5) < 0.1


def test_below_min_total_only_insufficient(cat):
    f = run(history(cat, MIN_N - 5, 1.0, 5), cat)
    assert [x.id for x in f] == ["E5.taste.insufficient"] and f[0].values["n"] == MIN_N - 5


def test_imputed_genome_films_are_never_counted(cat):
    real, imputed = np.arange(70), np.arange(N_REAL, N_REAL + 80)
    f = ids(run(history(cat, 150, 1.0, 6, ids=np.concatenate([real, imputed])), cat))
    assert f["E5.taste.summary"].values["n"] == 70
    only_imputed = run(history(cat, 80, 1.0, 7, ids=imputed), cat)
    assert only_imputed[0].id == "E5.taste.insufficient" and only_imputed[0].values["n"] == 0


def make_hist():
    rng = np.random.default_rng(0)
    return [HistoryItem(tt(i), half(rng.uniform(1, 5)), D0 + timedelta(days=i), None, False) for i in range(100)]


def test_no_genome_is_insufficient_not_a_crash(plain):
    f = taste_facts(make_hist(), plain, stage_start=D0, extras=no_extras())
    assert [x.id for x in f] == ["E5.taste.insufficient"] and f[0].values["reason"] == "no_real_genome"


def test_facts_validate_serialize_and_are_deterministic(cat):
    h = history(cat, 160, 1.0, 8)
    a, b = run(h, cat, seed=3), run(h, cat, seed=3)
    assert [x.model_dump_json() for x in a] == [x.model_dump_json() for x in b]
    for x in a:
        EvidenceFact.model_validate_json(x.model_dump_json())
        assert len(x.films) <= 20


def test_runs_fast_on_200_films(cat):
    import time
    h = history(cat, 200, 1.0, 9)
    run(h, cat)  # warm the PCA cache
    t = time.time()
    taste_facts(h, cat, stage_start=D0, extras=no_extras())  # defaults n_perm=2000, n_boot=500
    assert time.time() - t < 5


def test_space_is_recorded_and_unknown_space_rejected(cat):
    f = ids(run(history(cat, 160, 1.0, 0), cat))
    assert f["E5.taste.summary"].values["space"] == "genome"
    with pytest.raises(ValueError):
        run(history(cat, 160, 1.0, 0), cat, space="nope")


@pytest.mark.parametrize("method", ["quartile", "spearman"])
def test_both_step1_methods_detect_planted_signal_and_hold_noise(cat, method):
    f = ids(run(history(cat, 160, 1.0, 0), cat, step1_method=method))
    facets = [x for k, x in f.items() if k.startswith("E5.taste.c")]
    assert facets and facets[0].values["sign"] == "likes" and facets[0].values["step1_method"] == method
    assert ("r" in facets[0].values) == (method == "spearman") and ("d" in facets[0].values) == (method == "quartile")
    assert f["E5.taste.summary"].values["step1_method"] == method
    hits = sum(any(x.id.startswith("E5.taste.c") for x in run(history(cat, 150, 0.0, s), cat, seed=s, step1_method=method))
               for s in range(40))
    assert hits <= 6  # same bound as the default-method noise test (the 20-seed <=2 bound is flaky at a ~10% null rate)




def make_kw_cat(path):
    """Catalog with tmdb_keywords: group A words for films with latent f > 0, group B otherwise, plus noise words.
    Every 10th film has only 3 keywords (below the 5-keyword floor)."""
    rng = np.random.default_rng(3)
    f = rng.normal(size=N)
    kws = []
    for i in range(N):
        n_kw = 3 if i % 10 == 0 else int(rng.integers(5, 13))
        grp = "a" if f[i] > 0 else "b"
        n_sig = n_kw // 2 + 1
        words = [f"kw_{grp}{j}" for j in rng.choice(20, min(n_sig, 20), replace=False)]
        words += [f"noise{j}" for j in rng.choice(80, n_kw - len(words), replace=False)] if n_kw > len(words) else []
        kws.append(words[:n_kw])
    M = np.zeros((N, 7), dtype=np.float32)
    pl.DataFrame({
        "tconst": [tt(i) for i in range(N)], "title": [f"Film {i}" for i in range(N)],
        "year": (1940 + (np.arange(N) * 7) % 84).tolist(), "runtime_minutes": (80 + np.arange(N) % 60).tolist(),
        "average_rating": np.round(rng.uniform(4, 9, N), 1).tolist(), "num_votes": (1000 + rng.integers(0, 100000, N)).tolist(),
        "tmdb_keywords": kws, **{f"ax_{a}": M[:, k] for k, a in enumerate(AXES)},
    }).write_parquet(path / "catalog_7axes.parquet")
    cat = load_catalog(path)
    cat.latent = f
    return cat


@pytest.fixture(scope="module")
def kwcat(tmp_path_factory):
    return make_kw_cat(tmp_path_factory.mktemp("k"))


def test_keyword_space_detects_planted_taste(kwcat):
    ids_ok = np.array([i for i in range(N) if i % 10 != 0])[:1100]
    f = ids(run(history(kwcat, 160, 1.5, 0, ids=np.random.default_rng(0).choice(ids_ok, 160, replace=False)), kwcat, space="keywords"))
    facets = [x for k, x in f.items() if k.startswith("E5.taste.c")]
    assert facets and f["E5.taste.summary"].values["space"] == "keywords"
    assert any(any(t.startswith("kw_") for t in x.values["tags_positive"]) for x in facets)


def test_keyword_space_excludes_films_below_five_keywords(kwcat):
    short = np.arange(0, 800, 10)  # every 10th film has 3 keywords
    f = run(history(kwcat, 80, 1.0, 1, ids=short), kwcat, space="keywords")
    assert f[0].id == "E5.taste.insufficient" and f[0].values["n"] == 0
    assert f[0].values["reason"] == "too_few_films_with_keywords"
    assert np.isnan(taste._components(kwcat, "keywords")["scores"][short, 0]).all()


def test_keyword_space_adds_log_count_control(kwcat, monkeypatch):
    comp = taste._components(kwcat, "keywords")
    assert comp["n_terms"].shape == (N,) and comp["scores"].shape[1] == taste.K_COMPONENTS
    seen = []
    orig = taste._analyse
    monkeypatch.setattr(taste, "_analyse", lambda S, y, ctrl, *a, **k: (seen.append(ctrl), orig(S, y, ctrl, *a, **k))[1])
    ok = np.array([i for i in range(N) if i % 10])
    h = history(kwcat, 120, 0.0, 2, ids=np.random.default_rng(2).choice(ok, 120, replace=False))
    run(h, kwcat, space="keywords")
    rows = np.array([kwcat.idx[x.tconst] for x in h])
    base = taste._control_matrix(rows, kwcat).shape[1]
    assert seen[0].shape[1] == base + 1  # decade/runtime/consensus controls plus log(1 + n_keywords)
