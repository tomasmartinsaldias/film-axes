"""Tests for D-165/D-166 off_radar symmetric bin-percentile scoring and subtitle SVD artifact."""

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from contracts.schemas import UserVector
from ml.engine.catalog import SVD_FACTORS, Catalog, _load_subs, load_catalog
from ml.engine.hybrid_scorer import axis_affinity
from ml.engine.reranker_explainer import (
    NOVELTY_WEIGHT,
    _bin_percentile,
    _off_radar,
    _rarity,
    rank_candidates,
    surprise,
)
from ml.offline.build_subs_svd import build_subs_svd, export_subs_artifact


def _make_catalog(n: int = 80, *, seed: int = 42) -> Catalog:
    rng = np.random.default_rng(seed)
    M = rng.uniform(-0.8, 0.8, size=(n, 7)).astype(np.float32)
    votes = np.geomspace(5_000, 500_000, n).astype(int).tolist()
    imdb_z = rng.normal(0.0, 1.0, size=n).astype(np.float32).tolist()
    df = pl.DataFrame(
        {
            "tconst": [f"tt{i:04d}" for i in range(n)],
            "movie_id": list(range(n)),
            "title": [f"Film {i}" for i in range(n)],
            "year": [2000 + (i % 20) for i in range(n)],
            "runtime_minutes": [100] * n,
            "genres": [["Drama"] if i % 2 == 0 else ["Comedy"] for i in range(n)],
            "director_names": [[f"Dir {i}"] for i in range(n)],
            "poster_path": [None] * n,
            "providers": [["netflix"]] * n,
            "average_rating": [7.0] * n,
            "num_votes": votes,
            "imdb_z": imdb_z,
        },
        schema_overrides={"average_rating": pl.Float32, "movie_id": pl.Int32},
    )
    svd = rng.normal(size=(n, SVD_FACTORS)).astype(np.float32)
    svd /= np.linalg.norm(svd, axis=1, keepdims=True)
    subs = rng.normal(size=(n, SVD_FACTORS)).astype(np.float32)
    subs /= np.linalg.norm(subs, axis=1, keepdims=True)
    return Catalog(
        df=df,
        M=M,
        idx={t: i for i, t in enumerate(df["tconst"])},
        knn=sp.csr_matrix((n, n), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n, 384), dtype=np.float16),
        svd=svd,
        subs=subs,
    )


def test_coldstart_never_uses_svd_or_subs_in_off_radar():
    cat = _make_catalog(80)
    seen = [f"tt{i:04d}" for i in range(60, 75)]  # 15 seen high-vote films
    anchors = seen[:6]
    user = UserVector(
        u=[0.6, 0.2, -0.3, 0.1, 0.4, -0.2, 0.0],
        source="coldstart",
        anchors_pool=anchors,
        seen=seen,
        ratings={},
    )
    mask = np.ones(cat.df.height, dtype=bool)
    mask[[cat.idx[t] for t in seen]] = False

    candidates, key = _off_radar(user, cat, mask)
    assert candidates.any()

    history = [cat.idx[t] for t in seen]
    expected_base = axis_affinity(user, cat).astype(np.float64) + NOVELTY_WEIGHT * _rarity(cat, history)
    np.testing.assert_allclose(key[candidates], expected_base[candidates], atol=1e-12)


def test_import_uses_symmetric_bin_pct_in_unit_interval():
    cat = _make_catalog(120)
    seen = [f"tt{i:04d}" for i in range(95, 115)]  # 20 high-vote films
    ratings = {t: 5.0 if i < 10 else 3.0 for i, t in enumerate(seen)}
    user = UserVector(
        u=[0.5, -0.3, 0.2, 0.4, -0.1, 0.0, 0.3],
        source="import",
        anchors_pool=seen[:5],
        seen=seen,
        ratings=ratings,
    )
    mask = np.ones(cat.df.height, dtype=bool)
    mask[[cat.idx[t] for t in seen]] = False

    candidates, key = _off_radar(user, cat, mask)
    assert candidates.sum() >= 30
    assert np.all(key[candidates] > 0.0)
    assert np.all(key[candidates] <= 1.0 + 1e-12)

    history = [cat.idx[t] for t in seen]
    key_base = axis_affinity(user, cat).astype(np.float64) + NOVELTY_WEIGHT * _rarity(cat, history)
    assert not np.allclose(key[candidates], key_base[candidates])


def test_convex_redistribution_does_not_bury_films_missing_ml_or_subs():
    cat = _make_catalog(100)
    seen = [f"tt{i:04d}" for i in range(80, 95)]
    ratings = {t: 5.0 for t in seen[:8]} | {t: 3.0 for t in seen[8:]}

    # Film tt0005 has no movie_id (and zero SVD), but top axis affinity + top subtitle alignment
    target_row = 5
    no_sig_row = 25
    cat.df = cat.df.with_columns(
        pl.when(pl.col("tconst").is_in(["tt0005", "tt0025"]))
        .then(None)
        .otherwise(pl.col("movie_id"))
        .alias("movie_id"),
        pl.when(pl.col("tconst").is_in(["tt0005", "tt0025"]))
        .then(pl.lit(1.0, dtype=pl.Float32))
        .otherwise(pl.col("imdb_z"))
        .alias("imdb_z"),
    )
    cat.svd[target_row] = 0.0
    cat.M[target_row] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Align subtitle vector of tt0005 with the loved films' centered subtitle profile
    loved_rows = [cat.idx[t] for t in seen[:8]]
    u_sub = (cat.subs[loved_rows] - cat.subs_mean).mean(axis=0)
    u_sub /= np.linalg.norm(u_sub)
    cat.subs[target_row] = u_sub
    cat.__dict__.pop("has_sub", None)
    cat.__dict__.pop("subs_mean", None)

    # Also test a film missing both SVD and subs (tt0025, in a different vote bin) with top axis affinity
    cat.svd[no_sig_row] = 0.0
    cat.subs[no_sig_row] = 0.0
    cat.M[no_sig_row] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cat.__dict__.pop("has_sub", None)
    cat.__dict__.pop("subs_mean", None)

    user = UserVector(
        u=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        source="import",
        anchors_pool=seen[:5],
        seen=seen,
        ratings=ratings,
    )
    mask = np.ones(cat.df.height, dtype=bool)
    mask[[cat.idx[t] for t in seen]] = False

    candidates, key = _off_radar(user, cat, mask)
    assert candidates[target_row]
    assert candidates[no_sig_row]
    assert key[target_row] > 0.90
    assert key[no_sig_row] > 0.90


def test_bin_percentile_handles_small_and_flat_pools():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    log_votes = np.linspace(8.0, 10.0, 10)
    pool = np.ones(10, dtype=bool)
    pct = _bin_percentile(values, pool, log_votes)
    assert pct.shape == (10,)
    assert np.all(pct > 0.0) and np.all(pct <= 1.0)

    empty = np.zeros(10, dtype=bool)
    assert np.all(_bin_percentile(values, empty, log_votes) == 0.0)


def test_mocks_fallback_without_subs_artifact():
    cat = load_catalog(Path("data/mocks"))
    assert not cat.has_sub.any()
    assert np.all(cat.subs_mean == 0.0)

    seen = cat.df["tconst"].head(15).to_list()
    user = UserVector(
        u=[0.5, 0.2, -0.3, 0.1, 0.4, -0.1, 0.2],
        source="import",
        anchors_pool=seen[:5],
        seen=seen,
        ratings={t: 4.5 for t in seen[:8]} | {t: 3.0 for t in seen[8:]},
    )
    lanes = rank_candidates(user, cat, k=5)
    assert len(lanes.off_radar) > 0
    pick = surprise(user, cat, seed=42, mode="affine")
    assert pick is not None


def test_export_subs_artifact_and_load_subs_roundtrip(tmp_path: Path):
    cache_path = tmp_path / "cache" / "subs_tfidf_svd64.npz"
    cache_path.parent.mkdir(parents=True)

    tconsts = np.array(["tt1", "tt2", "tt3"])
    raw_vecs = np.array(
        [
            [3.0, 4.0, *([0.0] * 62)],
            [1.0, 1.0, *([0.0] * 62)],
            [0.0, 2.0, *([0.0] * 62)],
        ],
        dtype=np.float32,
    )
    has_sub = np.array([True, False, True], dtype=bool)
    np.savez_compressed(cache_path, tconsts=tconsts, vectors=raw_vecs, has_sub=has_sub)

    artifacts_dir = tmp_path / "artifacts"
    out_path = export_subs_artifact(cache_path, artifacts_dir)
    assert out_path.exists()
    with np.load(out_path) as data:
        assert data["vectors"].dtype == np.float16
        assert np.all(data["vectors"][1] == 0.0)

    # Re-align in reversed/partial order via _load_subs
    idx = {"tt3": 0, "tt999": 1, "tt1": 2, "tt2": 3}
    loaded = _load_subs(artifacts_dir, idx)
    assert loaded.dtype == np.float32
    assert loaded.shape == (4, 64)
    np.testing.assert_allclose(np.linalg.norm(loaded[0]), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(loaded[2]), 1.0, atol=1e-5)
    assert np.all(loaded[1] == 0.0)
    assert np.all(loaded[3] == 0.0)


def test_build_subs_svd_exports_missing_artifact_without_force(tmp_path: Path):
    cache_path = tmp_path / "cache" / "subs_tfidf_svd64.npz"
    cache_path.parent.mkdir(parents=True)
    raw_vecs = np.array([[3.0, 4.0, *([0.0] * 62)], [0.0, 0.0, *([0.0] * 62)]], dtype=np.float32)
    np.savez_compressed(
        cache_path,
        tconsts=np.array(["tt1", "tt2"]),
        vectors=raw_vecs,
        has_sub=np.array([True, False], dtype=bool),
    )

    returned = build_subs_svd(tmp_path, force=False)
    artifact_path = tmp_path / "artifacts" / "subs_tfidf_svd64.npz"
    assert returned == cache_path
    assert artifact_path.exists()
    with np.load(artifact_path) as data:
        assert data["vectors"].dtype == np.float16
        np.testing.assert_allclose(np.linalg.norm(data["vectors"][0].astype(np.float32)), 1.0, atol=1e-3)
        assert np.all(data["vectors"][1] == 0.0)


def test_coldstart_off_radar_enforces_20k_floor_with_small_catalog_fallback():
    from ml.engine.reranker_explainer import COLDSTART_OFF_RADAR_MIN_VOTES

    cat = _make_catalog(80)
    user = UserVector(u=[0.6, 0.2, -0.3, 0.1, 0.4, -0.2, 0.0], source="coldstart", anchors_pool=[], seen=[])
    mask = np.ones(cat.df.height, dtype=bool)
    candidates, _ = _off_radar(user, cat, mask)
    assert candidates.any()
    votes = cat.df["num_votes"].to_numpy()
    assert np.all(votes[candidates] >= COLDSTART_OFF_RADAR_MIN_VOTES)

    # Fallback when no films meet COLDSTART_OFF_RADAR_MIN_VOTES
    small = _make_catalog(20)
    small.df = small.df.with_columns(pl.lit(8_000, dtype=pl.Int64).alias("num_votes"))
    small.df = small.df.with_columns(
        pl.Series("num_votes", [6_000 + 500 * i for i in range(20)])
    )
    fb_cands, _ = _off_radar(user, small, np.ones(20, dtype=bool))
    assert fb_cands.any()
    assert np.all(small.df["num_votes"].to_numpy()[fb_cands] < COLDSTART_OFF_RADAR_MIN_VOTES)


def test_coldstart_off_radar_unlocks_svd_and_subs_at_warm_threshold():
    cat = _make_catalog(120)
    seen = [f"tt{i:04d}" for i in range(95, 115)]  # 20 seen films (>= MIN_HISTORY)
    mask = np.ones(cat.df.height, dtype=bool)
    mask[[cat.idx[t] for t in seen]] = False
    history = [cat.idx[t] for t in seen]
    key_base = axis_affinity(
        UserVector(u=[0.5, -0.3, 0.2, 0.4, -0.1, 0.0, 0.3], source="coldstart", anchors_pool=[], seen=seen),
        cat,
    ).astype(np.float64) + NOVELTY_WEIGHT * _rarity(cat, history)

    # < 10 positive likes (9 likes + 2 dislikes) -> stays on pure key_base
    below_ratings = {t: 5.0 for t in seen[:9]} | {t: 0.5 for t in seen[9:11]}
    cs_below = UserVector(
        u=[0.5, -0.3, 0.2, 0.4, -0.1, 0.0, 0.3],
        source="coldstart",
        anchors_pool=seen[:5],
        seen=seen,
        ratings=below_ratings,
    )
    cands_below, key_below = _off_radar(cs_below, cat, mask)
    assert cands_below.any()
    np.testing.assert_allclose(key_below[cands_below], key_base[cands_below], atol=1e-12)

    # >= 10 positive likes (>= 3.0) -> unlocks SVD64 + subs_tfidf_svd64 just like import
    warm_ratings = {t: 5.0 for t in seen[:5]} | {t: 3.0 for t in seen[5:10]}
    cs_warm = UserVector(
        u=[0.5, -0.3, 0.2, 0.4, -0.1, 0.0, 0.3],
        source="coldstart",
        anchors_pool=seen[:5],
        seen=seen,
        ratings=warm_ratings,
    )
    imp_same = cs_warm.model_copy(update={"source": "import"})
    cands_warm, key_warm = _off_radar(cs_warm, cat, mask)
    cands_imp, key_imp = _off_radar(imp_same, cat, mask)
    assert np.array_equal(cands_warm, cands_imp)
    assert np.all(key_warm[cands_warm] > 0.0)
    assert np.all(key_warm[cands_warm] <= 1.0 + 1e-12)
    assert not np.allclose(key_warm[cands_warm], key_base[cands_warm])
    np.testing.assert_allclose(key_warm[cands_warm], key_imp[cands_imp], atol=1e-12)


def test_off_radar_incorporates_motifs_when_genome_bank_present():
    from ml.engine.reranker_explainer import OFF_RADAR_MOTIFS_WEIGHT
    from ml.engine.taste_profile import GenomeBank

    assert OFF_RADAR_MOTIFS_WEIGHT > 0.0
    cat = _make_catalog(100)
    seen = [f"tt{i:04d}" for i in range(80, 95)]
    mask = np.ones(cat.df.height, dtype=bool)
    mask[[cat.idx[t] for t in seen]] = False
    user = UserVector(
        u=[0.5, -0.3, 0.2, 0.4, -0.1, 0.0, 0.3],
        source="import",
        anchors_pool=seen[:5],
        seen=seen,
        ratings={t: 5.0 for t in seen[:5]} | {t: 2.0 for t in seen[5:10]},
    )

    setattr(cat, "_taste_genome_bank", None)
    cands_no_bank, key_no_bank = _off_radar(user, cat, mask)

    Z = np.zeros((cat.df.height, 4), dtype=np.float32)
    Z[[cat.idx[t] for t in seen[:5]], 0] = 2.0
    Z[[cat.idx[t] for t in seen[5:10]], 0] = -2.0
    Z[0, 0] = 3.0
    Z[1, 0] = -3.0
    bank = GenomeBank(
        tags=("t0", "t1", "t2", "t3"),
        Z=Z,
        pop_mean=np.zeros(4, dtype=np.float32),
        r2_imdb=np.zeros(4, dtype=np.float32),
    )
    setattr(cat, "_taste_genome_bank", bank)
    cands_bank, key_bank = _off_radar(user, cat, mask)

    assert np.array_equal(cands_no_bank, cands_bank)
    assert np.all(key_bank[cands_bank] > 0.0)
    assert np.all(key_bank[cands_bank] <= 1.0 + 1e-12)
    assert not np.allclose(key_bank[cands_bank], key_no_bank[cands_no_bank])
    assert key_bank[0] - key_no_bank[0] > key_bank[1] - key_no_bank[1]
