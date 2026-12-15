import numpy as np
import pytest

from ml.eval.stratified import BANDS, CAL_BINS, Bands, band_percentile, calibrated, calibration, percentile_by_band


def _bands(n=20):
    b = Bands.__new__(Bands)
    b.lv = np.log(np.arange(1, n + 1) * 1000.0)
    b.band = np.arange(n) % 2  # two bands, interleaved
    b.cal = np.arange(n) % CAL_BINS
    return b


def test_band_percentile_compares_only_within_the_band():
    b = _bands()
    scores = np.arange(20, dtype=float)
    cand = np.ones(20, bool)
    # film 18 is the best of band 0 except nothing above it in band 0: 9 of 10 below, itself ties (half)
    assert band_percentile(scores, cand, np.array([18]), b) == np.mean(scores[b.band == 0] < 18) + 0.5 / 10
    by = percentile_by_band(scores, cand, np.array([18, 1]), b)
    assert by.shape == (2, BANDS) and by[1, 0] == 1 and by[1, 1] == 1


def test_calibration_is_zero_for_a_matching_list_and_needs_five_relevant():
    b = _bands()
    picked = list(range(10))  # two films per cal bin
    kl, dlv = calibration(picked, np.arange(10), b)
    assert abs(kl) < 1e-9 and dlv == 0
    assert np.isnan(calibration(picked, np.arange(4), b)[0])


def test_calibrated_list_follows_the_target_mix():
    b = _bands(100)
    b.cal = (np.arange(100) // 20).astype(int)  # bin = popularity quintile
    scores = np.arange(100, dtype=float)  # the most popular score highest
    cand = np.ones(100, bool)
    target = np.array([0.5, 0.5, 0, 0, 0])
    plain = calibrated(scores, cand, target, b, lam=0.0)
    calib = calibrated(scores, cand, target, b, lam=0.9)
    assert set(b.cal[plain]) == {4}
    assert set(b.cal[calib]) <= {0, 1} and len(calib) == 10 == len(set(calib))


def test_fine_bins_split_the_base_in_equal_quantiles_and_watchlist_mix_handles_empty():
    from ml.eval.stratified import fine_bins, watchlist_mix

    b = _bands(100)
    fine = fine_bins(b, np.ones(100, bool), n=20)
    assert fine.min() == 0 and fine.max() == 19 and (np.bincount(fine) == 5).all()
    assert watchlist_mix(np.array([], dtype=int), fine, 20) is None
    mix = watchlist_mix(np.array([0, 1, 99]), fine, 20)
    assert mix.sum() == 1 and mix[0] == 2 / 3


def test_calibrated_accepts_custom_bins():
    b = _bands(100)
    cal = (np.arange(100) // 5).astype(int)  # 20 bins
    target = np.zeros(20)
    target[:2] = 0.5
    picked = calibrated(np.arange(100, dtype=float), np.ones(100, bool), target, b, lam=0.9, cal=cal)
    assert (cal[picked] <= 1).sum() >= 9  # the target bins hold 10 films: the last pick may trade off relevance


def test_calibrated_respects_the_director_cap():
    b = _bands(100)
    cal = (np.arange(100) // 5).astype(int)
    directors = [["A"] if i >= 90 else [f"d{i}"] for i in range(100)]
    picked = calibrated(np.arange(100, dtype=float), np.ones(100, bool), np.full(20, 0.05), b, lam=0.0, cal=cal,
                        directors=directors, max_per_director=2)
    assert sum(directors[r] == ["A"] for r in picked) == 2 and len(picked) == 10


def test_theme_lanes_split_two_clusters_and_respect_min_size():
    pytest.importorskip("sklearn")
    from ml.eval.stratified import THEME_MIN_LANE, theme_lanes

    rng = np.random.default_rng(0)
    pcs = np.vstack([rng.normal(-5, 0.1, (12, 3)), rng.normal(5, 0.1, (12, 3)), rng.normal(0, 0.1, (3, 3))])
    lanes = theme_lanes(np.arange(24), pcs)
    assert sorted(len(x) for x in lanes) == [12, 12]
    few = theme_lanes(np.arange(THEME_MIN_LANE + 2), pcs)  # too few loved films for two lanes: one lane
    assert len(few) == 1 and len(few[0]) == THEME_MIN_LANE + 2


def test_unit_keeps_zero_rows():
    from ml.eval.stratified import _unit

    out = _unit(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def test_theme_signals_without_loved_films_are_zero():
    from types import SimpleNamespace

    from ml.eval.stratified import theme_signals

    cat = SimpleNamespace(idx={"tt1": 0, "tt2": 1}, df=SimpleNamespace(height=3))
    items = [SimpleNamespace(tconst=t, rating=2.0, liked=False) for t in ("tt1", "tt2")]
    sp = {"t1": np.eye(3), "t3": np.eye(3), "pcs": np.eye(3)}
    out = theme_signals(SimpleNamespace(items=items), cat, np.ones(3, bool), sp)
    assert all(np.array_equal(v, np.zeros(3)) for v in out.values())


def test_svd_signal_is_bounded_and_none_without_history():
    from ml.eval.stratified import svd_signal

    V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [-1.0, 0.0]])
    cand = np.array([False, True, True, True])
    s = svd_signal(V, np.array([0]), np.array([4.0]), cand)
    assert np.isclose(np.abs(s[cand]).max(), 1.0) and s[2] == 1.0 and s[3] == -0.5
    assert svd_signal(V, np.array([], dtype=int), np.array([]), cand) is None


def test_score_with_matches_engine_score_on_its_own_signal():
    from pathlib import Path
    from types import SimpleNamespace

    from ml.engine import hybrid_scorer as hs
    from ml.engine.catalog import load_catalog
    from ml.eval.stratified import score_with

    cat = load_catalog(Path(__file__).resolve().parents[1] / "data" / "mocks")
    t = cat.df["tconst"].to_list()
    vector = hs.UserVector(u=[0.4, -0.2, 0.1, 0.0, 0.3, -0.5, 0.2], source="import", anchors_pool=t[:5], seen=t[:20])
    u = SimpleNamespace(vector=vector)
    for w2 in (0.4, 0.8):
        w = {**hs.WEIGHTS, "w2": w2}
        assert np.allclose(score_with(u, cat, w, hs.collaborative(vector, cat)), hs.score(vector, cat, weights=w))


def test_calibrated_rank_relevance_ignores_score_gaps():
    b = _bands(100)
    b.cal = (np.arange(100) // 20).astype(int)
    cand = np.ones(100, bool)
    target = np.full(5, 0.2)
    scores = np.arange(100, dtype=float)
    skewed = scores.copy()
    skewed[-3:] += 1000  # a few films far above the rest: min-max squashes everyone else to ~0
    assert calibrated(skewed, cand, target, b, lam=0.7, relevance="rank") == \
        calibrated(scores, cand, target, b, lam=0.7, relevance="rank")
    assert calibrated(skewed, cand, target, b, lam=0.0, relevance="rank")[:3] == [99, 98, 97]


def test_knn_signal_averages_the_best_neighbors_and_needs_anchors():
    import scipy.sparse as sp
    from types import SimpleNamespace

    from ml.eval.baselines import KNN_NEIGHBORS, knn_signal

    n = KNN_NEIGHBORS + 3
    knn = np.zeros((n, n))
    knn[:KNN_NEIGHBORS + 1, n - 1] = np.linspace(0.1, 0.6, KNN_NEIGHBORS + 1)  # film n-1 is a neighbor of 6 anchors
    cat = SimpleNamespace(idx={f"t{i}": i for i in range(n)}, knn=sp.csr_matrix(knn))
    anchors = [f"t{i}" for i in range(KNN_NEIGHBORS + 1)]
    s = knn_signal(SimpleNamespace(anchors_pool=anchors), cat)
    best = np.sort(knn[:KNN_NEIGHBORS + 1, n - 1])[-KNN_NEIGHBORS:]
    assert s[n - 1] == pytest.approx(best.mean()) and s.max() <= 1
    assert knn_signal(SimpleNamespace(anchors_pool=[]), cat) is None
