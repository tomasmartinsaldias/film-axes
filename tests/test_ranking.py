"""Hybrid score, lanes, "Sorprendeme" and explanations on small hand-built catalogs (doc 4 §4.3, §4.4)."""

from datetime import date

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from contracts.schemas import AXES, Filters, UserVector, WatchlistItem
from ml.engine import hybrid_scorer, reranker_explainer
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import collaborative, score
from ml.engine.reranker_explainer import explain, rank_candidates, surprise


W1, W2 = hybrid_scorer.WEIGHTS["w1"], hybrid_scorer.WEIGHTS["w2"]  # the engine's own weights (D-138)

def make_catalog(M, **columns) -> Catalog:
    """Films t0..tN-1: recommendable, average, each with its own director, unless `columns` says otherwise."""
    M = np.array(M, dtype=np.float32)
    n = len(M)
    data = {
        "tconst": [f"t{i}" for i in range(n)],
        "movie_id": list(range(n)),
        "title": [f"Film {i}" for i in range(n)],
        "year": [2000] * n,
        "runtime_minutes": [100] * n,
        "genres": [["Drama"]] * n,
        "director_names": [[f"d{i}"] for i in range(n)],
        "poster_path": [None] * n,
        "providers": [["netflix"]] * n,
        "average_rating": [7.0] * n,
        "num_votes": [10_000] * n,
        "imdb_z": [0.0] * n,
    } | columns
    return Catalog(
        df=pl.DataFrame(data, schema_overrides={"average_rating": pl.Float32, "movie_id": pl.Int32}),
        M=M,
        idx={t: i for i, t in enumerate(data["tconst"])},
        knn=sp.csr_matrix((n, n), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n, 384), dtype=np.float16),
    )


def set_knn(cat: Catalog, entries: dict[tuple[int, int], float]) -> None:
    """(film, neighbor) -> similarity."""
    rows, cols = zip(*entries)
    cat.knn = sp.csr_matrix((list(entries.values()), (rows, cols)), shape=cat.knn.shape, dtype=np.float32)


def user(u, anchors=(), seen=(), watchlist=(), ratings=None) -> UserVector:
    return UserVector(
        u=list(u),
        source="import",
        anchors_pool=list(anchors),
        seen=list(seen),
        watchlist=[WatchlistItem(tconst=t) for t in watchlist],
        ratings={} if ratings is None else dict(ratings),
    )


def vec(*values: float) -> list[float]:
    return [*values, *[0.0] * (7 - len(values))]


def sigmoid(z: float) -> float:
    return 1 / (1 + np.exp(-z))


def tconsts(cards) -> list[str]:
    return [c.film.tconst for c in cards]


def test_score_is_the_doc_formula():
    cat = make_catalog([[1.0] * 7, [1.0] * 7, [-1.0] * 7], movie_id=[1, None, 2], imdb_z=[1.0, 1.0, -1.0])
    cat.svd[2, 0] = 1.0
    cat.svd[0, 0] = 1.0
    cat.svd[1, 0] = 0.9
    scores = score(user([0.5] * 7, seen=["t2"], ratings={"t2": 4.0}), cat)
    niche = 1.0  # ||m|| / sqrt(7), since u·m/7 = 0.5 > 0.25
    assert scores[0] == pytest.approx(W1 * 0.5 + W2 * 1.0 + 0.12 * sigmoid(1) + 0.0 * niche, abs=1e-6)
    # no movie_id: w2 goes to w1 and the collaborative entry is ignored
    assert scores[1] == pytest.approx((W1 + W2) * 0.5 + 0.12 * sigmoid(1) + 0.0 * niche, abs=1e-6)
    # t2 is the input film: its own signal is zeroed (it is seen, never recommended)
    assert scores[2] == pytest.approx(W1 * -0.5 + 0.12 * sigmoid(-1), abs=1e-6)
    masked = score(user([0.5] * 7), cat, np.array([True, False, True]))
    assert masked[1] == -np.inf


def test_weights_can_be_replaced_for_ablations(monkeypatch):
    cat = make_catalog([[1.0] * 7, [1.0] * 7], movie_id=[1, None])
    u = user([0.5] * 7, anchors=["t1"], seen=["t1"])
    cat.svd[1, 0] = 1.0
    cat.svd[0, 0] = 0.4
    no_axes = {"w1": 0.0, "w2": 1.0, "w3": 0.0, "w4": 0.0}
    # w1 = 0: a film without history does not get the axes back through the redistribution
    assert score(u, cat, weights=no_axes) == pytest.approx([1.0, 0.0])
    monkeypatch.setattr(hybrid_scorer, "WEIGHTS", no_axes)
    assert score(u, cat) == pytest.approx([1.0, 0.0])


def test_collaborative_svd_bounded_fallback_and_none():
    cat = make_catalog(np.zeros((4, 7)), num_votes=[10_000, 10_000, 10_000, 100])
    cat.svd[0, 0] = 1.0
    cat.svd[1, 0] = 2.0
    cat.svd[2, 0] = -1.0
    cat.svd[3, 0] = 5.0  # below MIN_VOTES: excluded from normalization and clipped to [-1, 1]

    sig = collaborative(user(vec(), seen=["t0"], ratings={"t0": 4.0}), cat)
    assert sig is not None
    assert np.all((sig >= -1.0) & (sig <= 1.0))
    assert sig[1] == pytest.approx(1.0)
    assert sig[2] == pytest.approx(-0.5)
    assert sig[3] == pytest.approx(1.0)  # clipped from 5/2

    # empty ratings falls back to anchors_pool with weight 1.0
    sig_anchors = collaborative(user(vec(), anchors=["t0"], seen=["t0"]), cat)
    assert np.allclose(sig_anchors, sig)

    # no ratings and no anchors -> None
    assert collaborative(user(vec()), cat) is None
    # zero SVD factors -> max is 0 -> None
    cat_zero = make_catalog(np.zeros((2, 7)))
    assert collaborative(user(vec(), ratings={"t0": 5.0}), cat_zero) is None


def test_without_collaborative_signal_w2_goes_to_the_axes():
    cat = make_catalog([[1.0] * 7])
    assert score(user([0.1] * 7), cat)[0] == pytest.approx((W1 + W2) * 0.1 + 0.12 * 0.5, abs=1e-6)


def test_coldstart_weights_interpolate_with_positive_ratings():
    cat = make_catalog([[1.0] * 7] * 12, movie_id=list(range(1, 13)))
    cat.svd[:, 0] = 1.0
    cw1, cw2 = hybrid_scorer.COLDSTART_WEIGHTS["w1"], hybrid_scorer.COLDSTART_WEIGHTS["w2"]
    assert (cw1, cw2) == (0.95, 0.15)

    # (a) coldstart with n=0 positive ratings -> COLDSTART_WEIGHTS
    cs_user = UserVector(u=[0.5] * 7, source="coldstart", anchors_pool=["t1"], seen=["t1"], ratings={})
    assert score(cs_user, cat)[0] == pytest.approx(cw1 * 0.5 + cw2 * 1.0 + 0.12 * 0.5, abs=1e-6)

    # (b) coldstart with n=5 ratings >= 3.0 -> midpoint 0.5 * COLDSTART_WEIGHTS + 0.5 * WEIGHTS
    cs_mid = UserVector(
        u=[0.5] * 7,
        source="coldstart",
        anchors_pool=["t1"],
        seen=["t1"],
        ratings={f"t{i}": 4.0 for i in range(1, 6)},
    )
    mid_w = hybrid_scorer.user_weights(cs_mid)
    assert mid_w["w1"] == pytest.approx(0.5 * cw1 + 0.5 * W1, abs=1e-6)
    assert mid_w["w2"] == pytest.approx(0.5 * cw2 + 0.5 * W2, abs=1e-6)
    assert score(cs_mid, cat)[0] == pytest.approx(mid_w["w1"] * 0.5 + mid_w["w2"] * 1.0 + 0.12 * 0.5, abs=1e-6)

    # (c) coldstart with n=10 ratings >= 3.0 -> WEIGHTS
    cs_warm = UserVector(
        u=[0.5] * 7,
        source="coldstart",
        anchors_pool=["t1"],
        seen=["t1"],
        ratings={f"t{i}": 3.0 for i in range(1, 11)},
    )
    assert score(cs_warm, cat)[0] == pytest.approx(W1 * 0.5 + W2 * 1.0 + 0.12 * 0.5, abs=1e-6)

    # (d) only 0.5 dislikes in coldstart -> keeps COLDSTART_WEIGHTS and svd_inputs falls back to anchors_pool
    cs_dislike = UserVector(
        u=[0.5] * 7,
        source="coldstart",
        anchors_pool=["t1"],
        seen=["t1", "t2"],
        ratings={"t2": 0.5},
    )
    assert score(cs_dislike, cat)[0] == pytest.approx(cw1 * 0.5 + cw2 * 1.0 + 0.12 * 0.5, abs=1e-6)
    rows, vals = hybrid_scorer.svd_inputs(cs_dislike, cat)
    assert rows.tolist() == [cat.idx["t1"]]
    assert vals.tolist() == [1.0]

    # (e) import without ratings -> WEIGHTS
    imp_user = UserVector(u=[0.5] * 7, source="import", anchors_pool=["t1"], seen=["t1"], ratings={})
    assert score(imp_user, cat)[0] == pytest.approx(W1 * 0.5 + W2 * 1.0 + 0.12 * 0.5, abs=1e-6)

    # (f) explicit weights override always wins
    custom = {"w1": 0.1, "w2": 0.2, "w3": 0.0, "w4": 0.0, "w5": 0.0}
    assert score(cs_user, cat, weights=custom)[0] == pytest.approx(0.1 * 0.5 + 0.2 * 1.0, abs=1e-6)


def test_mmr_penalizes_unseen_non_english_language_repetition():
    cat = make_catalog(
        [[0.5] * 7] * 4,
        original_language=["te", "te", "en", "hi"],
        year=[2000, 2001, 2002, 2003],
    )
    ranked = np.array([0, 1, 2, 3])
    key = np.array([1.0, 0.99, 0.985, 0.0])
    # Without seen languages, second 'te' is penalized so 'en' comes before it
    picked = reranker_explainer._mmr(cat, ranked, key, k=3, seen_languages=set())
    assert picked[0] == 0
    assert picked[1] == 2  # 'en' beats second 'te' despite slightly lower key

    # With 'te' in seen_languages, no language penalty applies
    picked_seen = reranker_explainer._mmr(cat, ranked, key, k=3, seen_languages={"te"})
    assert picked_seen[:2] == [0, 1]


def test_only_voted_films_are_discovered_but_the_watchlist_is_not_filtered():
    cat = make_catalog(np.full((6, 7), 0.5), num_votes=[100, 6000, 7000, 4999, 8000, 9000])
    lanes = rank_candidates(user([0.5] * 7, watchlist=["t0"]), cat)
    assert tconsts(lanes.watchlist) == ["t0"]
    discovered = tconsts(lanes.optimal + lanes.off_radar + lanes.stretch)
    assert sorted(discovered) == ["t1", "t2", "t4", "t5"]
    assert surprise(user([0.5] * 7), make_catalog(np.zeros((2, 7)), num_votes=[100, 200])) is None


def off_radar_catalog() -> Catalog:
    """40 films to recommend with 6k..45k votes, then 10 seen ones with 26k votes (all 2000s dramas)."""
    votes = [6000 + 1000 * i for i in range(40)] + [26_000] * 10
    return make_catalog(np.tile(vec(0.5), (50, 1)), num_votes=votes, imdb_z=[-2.0] * 5 + [0.0] * 45)


def test_off_radar_is_relative_to_what_the_person_watches():
    cat = off_radar_catalog()
    seen = [f"t{i}" for i in range(40, 50)]
    mask = reranker_explainer._mask(user(vec(1), seen=seen), cat, Filters())
    candidates, _ = reranker_explainer._off_radar(user(vec(1), seen=seen), cat, mask)
    # below the person's median (26k) and above the quality floor
    assert np.flatnonzero(candidates).tolist() == list(range(5, 20))

    # fewer than 10 recognized films: D-167 targets [20k, max(q75, 40k))
    few = user(vec(1), seen=seen[:9])
    candidates, _ = reranker_explainer._off_radar(few, cat, reranker_explainer._mask(few, cat, Filters()))
    votes = cat.df["num_votes"].to_numpy()
    threshold_upper = max(float(np.quantile(votes, 0.75)), reranker_explainer.COLDSTART_OFF_RADAR_MIN_VOTES * 2)
    assert candidates.any()
    assert (votes[candidates] >= reranker_explainer.COLDSTART_OFF_RADAR_MIN_VOTES).all()
    assert (votes[candidates] < threshold_upper).all()


def test_off_radar_does_not_empty_for_a_niche_history():
    cat = make_catalog(np.tile(vec(0.5), (50, 1)), num_votes=[6000 + 1000 * i for i in range(40)] + [500] * 10)
    person = user(vec(1), seen=[f"t{i}" for i in range(40, 50)])
    candidates, _ = reranker_explainer._off_radar(person, cat, reranker_explainer._mask(person, cat, Filters()))
    # the median of the history (500) is below every recommendable film: their first quartile is used instead
    assert np.flatnonzero(candidates).tolist() == list(range(10))


def test_watchlist_gives_more_weight_to_recent_additions():
    cat = make_catalog([vec(0.5), vec(0.6), vec(-0.15), vec(-0.10)])
    person = user(vec(1))
    person.watchlist = [
        WatchlistItem(tconst="t0", added=date(2026, 12, 1)),
        WatchlistItem(tconst="t1", added=date(2020, 1, 1)),
        WatchlistItem(tconst="t2", added=date(2026, 12, 1)),
        WatchlistItem(tconst="t3"),  # no date: no bonus
    ]
    # 0.15 of recency outweighs a small score gap, also between negative scores
    assert tconsts(rank_candidates(person, cat).watchlist) == ["t0", "t2", "t1", "t3"]


def test_off_radar_prefers_unfamiliar_decades_and_genres():
    n = 30
    cat = make_catalog(
        np.tile(vec(0.5), (n, 1)),
        num_votes=[6000] * 20 + [50_000] * 10,
        year=[2000] * 10 + [1950] * 10 + [2000] * 10,
        genres=[["Drama"]] * 10 + [["Western"]] * 10 + [["Drama"]] * 10,
    )
    person = user(vec(1), seen=[f"t{i}" for i in range(20, 30)])
    _, key = reranker_explainer._off_radar(person, cat, np.ones(n, dtype=bool))
    assert key[10] > key[0]
    # D-166: key_base is converted to within-bin percentile, separating the 10 unfamiliar vs 10 familiar films by 0.5
    assert key[10] - key[0] == pytest.approx(0.5)


STRONG_U = [0.8, 0.8, 0.8, 0.8, 0.8, 0.0, 0.0]
ONE_OUT = [0.6, 0.6, -0.6, 0.0, 0.0, 0.0, 0.0]  # two supports, one break


def stretch_of(cat: Catalog, u=STRONG_U):
    person = user(u)
    scores = score(person, cat)
    candidates, key = reranker_explainer._one_step_out(person, cat, np.ones(len(cat.idx), dtype=bool), scores)
    return np.flatnonzero(candidates).tolist(), key, scores


def test_one_step_out_rule_and_order():
    films = [ONE_OUT] * 20 + [
        [0.6, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0],  # no break
        [0.6, 0.6, -0.6, -0.6, -0.6, 0.0, 0.0],  # three breaks
        [0.6, 0.0, -0.6, 0.0, 0.0, 0.0, 0.0],  # one support
    ]
    rows, key, scores = stretch_of(make_catalog(films))
    assert rows == list(range(20))
    assert key[0] - scores[0] == pytest.approx((W1 + W2) * (0.8 * 0.6) / 7, abs=1e-6)  # the break does not count against


def test_one_step_out_relaxes_supports_then_quality():
    one_support = [0.6, 0.0, -0.6, 0.0, 0.0, 0.0, 0.0]
    z = [1.0] * 10 + [0.0] * 25
    rows, _, _ = stretch_of(make_catalog([ONE_OUT] * 5 + [one_support] * 5 + [vec()] * 25, imdb_z=z))
    assert rows == list(range(10))  # one support is enough when fewer than 20 have two
    low = [1.0] * 25 + [0.0] * 5
    rows, _, _ = stretch_of(make_catalog([vec()] * 25 + [one_support] * 5, imdb_z=low))
    assert rows == list(range(25, 30))  # no quality floor left


def test_flat_profile_has_no_step_out():
    cat = make_catalog([ONE_OUT] * 5)
    assert stretch_of(cat, u=[0.1] * 7)[0] == []
    lanes = rank_candidates(user([0.1] * 7), cat)
    assert lanes.optimal and lanes.stretch == []
    assert surprise(user([0.1] * 7), cat, mode="stretch") is None


def test_surprise_stretch_says_what_it_contradicts():
    cat = make_catalog([ONE_OUT] * 3 + [[0.6] * 7] * 3)
    card = surprise(user(STRONG_U), cat, seed=3, mode="stretch")
    assert card.film.tconst in {"t0", "t1", "t2"}
    assert card.explanation.contrasts == ["traction"]


def test_surprise_caps_directors_and_is_reproducible():
    cat = make_catalog(np.tile(vec(0.5), (10, 1)), director_names=[["same"]] * 8 + [["b"], ["c"]])
    assert reranker_explainer._capped(cat, np.arange(10)) == [0, 1, 8, 9]
    picks = {surprise(user(vec(1)), cat, seed=s).film.tconst for s in range(40)}
    assert picks <= {"t0", "t1", "t8", "t9"} and len(picks) > 1
    assert surprise(user(vec(1)), cat, seed=7) == surprise(user(vec(1)), cat, seed=7)


def test_mmr_does_not_stack_one_director():
    M = [vec(0.9)] * 4 + [vec(0.8, 0.6), vec(0.8, -0.6), vec(-1)]
    cat = make_catalog(M, director_names=[["same"]] * 4 + [["b"], ["c"], ["d"]])
    optimal = tconsts(rank_candidates(user(vec(1)), cat, k=3).optimal)
    assert optimal == ["t0", "t4", "t5"]


def test_no_film_appears_twice():
    rng = np.random.default_rng(0)
    cat = make_catalog(rng.uniform(-1, 1, (200, 7)), num_votes=rng.integers(5000, 100_000, 200).tolist())
    person = user(STRONG_U, anchors=["t1"], seen=["t1"], watchlist=["t2", "t3"])
    lanes = rank_candidates(person, cat)
    listed = tconsts(lanes.watchlist + lanes.optimal + lanes.off_radar + lanes.stretch)
    assert len(listed) == len(set(listed)) == 32 and "t1" not in listed


def theme_catalog(monkeypatch) -> Catalog:
    cat = make_catalog(np.tile(vec(0.5), (8, 1)), num_votes=[10_000] * 7 + [100])
    cat.D = np.zeros((8, 384), dtype=np.float16)
    cat.D[:, 0] = 0.1
    cat.D[[5, 6, 7], 1] = 1.0
    encoded = []

    def fake(texts):
        encoded.extend(texts)
        return np.eye(384, dtype=np.float32)[[1]]

    monkeypatch.setattr(reranker_explainer, "encode_texts", fake)
    monkeypatch.setattr(reranker_explainer, "THEME_FILMS", 2)
    monkeypatch.setattr(reranker_explainer, "THEME_FILMS_OFF_RADAR", 3)
    cat.encoded = encoded
    return cat


def test_theme_narrows_the_lanes_but_not_the_watchlist(monkeypatch):
    cat = theme_catalog(monkeypatch)
    lanes = rank_candidates(user(vec(1), watchlist=["t0"]), cat, Filters(theme="a heist"))
    assert tconsts(lanes.watchlist) == ["t0"]
    # the closest recommendable films: t7 has too few votes
    assert sorted(tconsts(lanes.optimal)) == ["t5", "t6"]
    assert not set(tconsts(lanes.stretch)) - {"t5", "t6"}
    cat.M = np.tile(np.array(ONE_OUT, dtype=np.float32), (8, 1))  # films that do step out of STRONG_U
    assert surprise(user(STRONG_U), cat, Filters(theme="a heist"), mode="stretch").film.tconst in {"t5", "t6"}
    assert cat.encoded == ["a heist", "a heist"]

    masks = reranker_explainer._theme_masks(cat, Filters(theme="x"), np.ones(8, dtype=bool))
    assert [int(m.sum()) for m in masks] == [2, 3]


def test_theme_is_ignored_without_document_embeddings(monkeypatch):
    cat = theme_catalog(monkeypatch)
    cat.D = np.zeros((8, 384), dtype=np.float16)
    assert len(rank_candidates(user(vec(1)), cat, Filters(theme="a heist")).optimal) == 7
    assert cat.encoded == []


def test_explanation():
    cat = make_catalog(
        [[0.9, -0.9, 0.5] + [0.0] * 4, [0.9] * 7, vec(0.9), vec(-0.9), vec(0.8)],
        average_rating=[7.2, 7.1, 7.0, 7.0, 7.0],
    )
    person = user([0.9] * 7, anchors=["t3", "t2", "t4", "t1", "t0"])
    explanation = explain(person, "t0", cat)
    assert sum(explanation.contributions.values()) == pytest.approx(100)
    assert explanation.contrasts == [AXES[1]]
    assert [a.tconst for a in explanation.anchors] == ["t2", "t4", "t3"]
    assert explain(person, "t1", cat).consensus_deviation  # IMDb 7.1 and aligned
    cat_72 = make_catalog([[0.9] * 7], average_rating=[7.2])
    assert not explain(person.model_copy(update={"anchors_pool": []}), "t0", cat_72).consensus_deviation


def test_mild_profile_still_has_a_step_out():
    mild = [v * 0.3 for v in STRONG_U]
    films = [ONE_OUT] * 25 + [vec()] * 5
    assert stretch_of(make_catalog(films), u=mild)[0] == stretch_of(make_catalog(films))[0] != []


def test_calibration_lambda_zero_matches_top_scores():
    cat = make_catalog(np.tile(vec(0.5), (40, 1)), num_votes=[5000 + 1000 * i for i in range(40)])
    bins = reranker_explainer._popularity_bins(cat)
    scores = np.linspace(0.0, 1.0, 40)
    target = np.zeros(reranker_explainer.CALIBRATION_BINS)
    target[0] = 1.0
    picked = reranker_explainer._calibrated(cat, scores, np.ones(40, dtype=bool), target, bins, k=5, lam=0.0)
    assert picked == [39, 38, 37, 36, 35]


def test_calibration_follows_low_vote_target():
    # 80 recommendable films: seen films are in the lowest bins (alongside unseen films in those
    # same bins), while the highest-scored unseen films are in the highest-voted bins.
    n = 80
    votes = [5000 + 10_000 * i for i in range(n)]
    imdb_z = [0.0] * 70 + [3.0] * 10  # high-vote films score higher via imdb_z
    cat = make_catalog(np.tile(vec(0.5), (n, 1)), num_votes=votes, imdb_z=imdb_z)
    seen = [f"t{i}" for i in range(0, 20, 2)]  # 10 seen films across the lowest 5 bins
    person = user(vec(0.5), seen=seen)
    optimal = rank_candidates(person, cat, k=5).optimal
    bins = reranker_explainer._popularity_bins(cat)
    picked_bins = [int(bins[cat.idx[c.film.tconst]]) for c in optimal]
    assert all(b < 5 for b in picked_bins)


def test_calibration_has_no_director_cap():
    n = 40
    directors = [["auteur"] if i >= 36 else [f"d{i}"] for i in range(n)]
    cat = make_catalog(np.tile(vec(0.5), (n, 1)), director_names=directors)
    scores = np.arange(n, dtype=float)  # the 4 auteur films score highest
    picked = reranker_explainer._calibrated(cat, scores, np.ones(n, bool), np.ones(1), np.zeros(n, int), k=6, lam=0.0)
    assert sum("auteur" in directors[i] for i in picked) == 4 > reranker_explainer.MAX_PER_DIRECTOR  # D-136


def test_calibration_watchlist_blends_only_from_ten_films():
    n = 60
    votes = [5000 + 10_000 * i for i in range(n)]
    cat = make_catalog(np.tile(vec(0.5), (n, 1)), num_votes=votes)
    bins = reranker_explainer._popularity_bins(cat)
    seen = [f"t{i}" for i in range(10)]  # lowest bins
    wl_pool = [f"t{i}" for i in range(50, 60)]  # highest bins

    seen_only = reranker_explainer._target_mix(user(vec(0.5), seen=seen), cat, bins)
    below = reranker_explainer._target_mix(user(vec(0.5), seen=seen, watchlist=wl_pool[:9]), cat, bins)
    at_ten = reranker_explainer._target_mix(user(vec(0.5), seen=seen, watchlist=wl_pool), cat, bins)

    assert np.allclose(below, seen_only)
    assert not np.allclose(at_ten, seen_only)
    assert at_ten[bins[59]] > seen_only[bins[59]]


def test_calibration_falls_back_to_mmr_without_enough_history(monkeypatch):
    cat = make_catalog(np.tile(vec(0.5), (20, 1)))
    called = []
    orig_mmr = reranker_explainer._mmr

    def spy_mmr(*args, **kwargs):
        called.append(True)
        return orig_mmr(*args, **kwargs)

    monkeypatch.setattr(reranker_explainer, "_mmr", spy_mmr)
    # 9 in-catalog seen + 5 unknown tconsts -> still < MIN_HISTORY (10)
    person = user(vec(0.5), seen=[f"t{i}" for i in range(9)] + [f"missing_{i}" for i in range(5)])
    rank_candidates(person, cat, k=3)
    assert len(called) == 3  # optimal, off_radar, stretch all used _mmr


def test_no_film_appears_twice_with_calibration():
    rng = np.random.default_rng(1)
    n = 200
    cat = make_catalog(rng.uniform(-1, 1, (n, 7)), num_votes=rng.integers(5000, 100_000, n).tolist())
    seen = [f"t{i}" for i in range(15)]
    watchlist = [f"t{i}" for i in range(15, 30)]
    person = user(STRONG_U, anchors=["t1"], seen=seen, watchlist=watchlist)
    lanes = rank_candidates(person, cat)
    listed = tconsts(lanes.watchlist + lanes.optimal + lanes.off_radar + lanes.stretch)
    assert len(listed) == len(set(listed))
    assert not (set(listed) & set(seen))


def test_explanation_picks_top_svd_contributors_and_falls_back():
    cat = make_catalog([vec(0.9), vec(0.0), vec(0.9), vec(0.2), vec(0.8)])
    cat.svd[0, :2] = [1.0, 0.0]  # target film t0
    cat.svd[1, :2] = [0.6, 0.0]  # rating 5.0 -> contrib 3.0
    cat.svd[2, :2] = [0.8, 0.0]  # rating 2.0 -> contrib 1.6
    cat.svd[3, :2] = [0.5, 0.0]  # rating 4.0 -> contrib 2.0
    cat.svd[4, :2] = [-0.5, 0.0]  # negative contribution: excluded
    person = user(vec(0.9), anchors=["t2", "t3"], ratings={"t1": 5.0, "t2": 2.0, "t3": 4.0, "t4": 5.0})
    assert [a.tconst for a in explain(person, "t0", cat).anchors] == ["t1", "t3", "t2"]

    # No positive SVD contribution -> falls back to axis distance on anchors_pool
    only_neg = user(vec(0.9), anchors=["t2", "t3"], ratings={"t4": 5.0})
    assert [a.tconst for a in explain(only_neg, "t0", cat).anchors] == ["t2", "t3"]


def test_user_vector_without_ratings_still_validates():
    old = UserVector.model_validate({"u": [0.0] * 7, "source": "import", "anchors_pool": [], "seen": []})
    assert old.ratings == {}


def test_build_and_load_svd_factors(tmp_path):
    pytest.importorskip("sklearn")
    from ml.engine.catalog import load_catalog
    from ml.offline.build_svd_factors import build_svd_factors

    eval_dir = tmp_path / "eval"
    art_dir = tmp_path / "artifacts"
    eval_dir.mkdir()
    art_dir.mkdir()
    pl.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "tconst": ["t0", "t1", "t0", "t1", "t0", "t1"],
        "rating": [4.5, 3.0, 5.0, 2.5, 4.0, 3.5],
    }).write_parquet(eval_dir / "ml_ratings_train.parquet")

    cat_src = make_catalog(np.zeros((3, 7)))  # t0, t1, t2 (t2 has no ratings)
    df = cat_src.df.with_columns([pl.Series(f"ax_{a}", cat_src.M[:, k]) for k, a in enumerate(AXES)])
    df.write_parquet(art_dir / "catalog_7axes.parquet")

    factors, index = build_svd_factors(eval_dir, art_dir, art_dir, n_components=2)
    assert factors.shape == (2, 2) and factors.dtype == np.float32
    assert index == ["t0", "t1"]
    loaded = load_catalog(art_dir)
    assert loaded.svd.shape == (3, 2)
    assert np.allclose(loaded.svd[0], factors[0])
    assert np.allclose(loaded.svd[1], factors[1])
    assert np.allclose(loaded.svd[2], 0.0)



def test_svd_signal_never_scores_its_own_inputs():
    cat = make_catalog(np.zeros((4, 7)))
    cat.svd = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    cat.df = cat.df.with_columns(pl.lit(10_000).alias("num_votes"))
    user = UserVector(u=[0.0] * 7, source="coldstart", anchors_pool=[cat.df["tconst"][0]], seen=[])
    s = hybrid_scorer.collaborative(user, cat)
    assert s[0] == 0.0 and s[1] == 1.0


def test_low_rated_film_does_not_explain():
    from ml.engine.reranker_explainer import _nearest_anchors

    cat = make_catalog(np.zeros((3, 7)))
    cat.svd = np.array([[1.0, 0.0], [1.0, 0.0], [0.8, 0.2]], dtype=np.float32)
    t = cat.df["tconst"].to_list()
    user = UserVector(u=[0.0] * 7, source="import", anchors_pool=[], seen=t[:2], ratings={t[0]: 1.0, t[1]: 4.5})
    assert _nearest_anchors(user, cat, t[2]) == [t[1]]


def test_new_releases_candidates_and_optimal_restriction():
    # t0: pre-2023 no-ML (excluded from optimal and new_releases)
    # t1: pre-2023 with ML (eligible for optimal)
    # t2: 2023 no-ML with 2000 votes (eligible for new_releases, not optimal since <5000)
    # t3: 2024 no-ML with 999 votes (excluded from both)
    # t4: 2024 with ML, seen (excluded from all)
    # t5: 2025 no-ML with 10_000 votes, in watchlist (excluded from optimal & new_releases)
    # t6: 2025 no-ML with 10_000 votes (D-181: excluded from optimal, goes to new_releases)
    # t7: 2023 with ML and 10_000 votes (D-181: excluded from optimal, goes to new_releases)
    cat = make_catalog(
        np.full((8, 7), 0.5),
        movie_id=[None, 1, None, None, 2, None, None, 3],
        year=[2020, 2020, 2023, 2024, 2024, 2025, 2025, 2023],
        num_votes=[10_000, 10_000, 2000, 999, 10_000, 10_000, 10_000, 10_000],
    )
    lanes = rank_candidates(user([0.5] * 7, seen=["t4"], watchlist=["t5"]), cat, k=10)
    opt = set(tconsts(lanes.optimal))
    rel = set(tconsts(lanes.new_releases))
    assert opt == {"t1"}
    assert rel == {"t2", "t6", "t7"}
    assert "t0" not in opt | rel
    assert "t3" not in opt | rel
    assert "t4" not in opt | rel
    assert "t5" not in opt | rel


def test_optimal_excludes_new_releases_and_preserves_new_releases_size(monkeypatch):
    from ml.engine import reranker_explainer as re

    # 4 pre-2023 ML films + 5 2023+ films (with and without ML)
    cat = make_catalog(
        np.full((9, 7), 0.6),
        movie_id=[1, 2, 3, 4, 5, None, None, 6, None],
        year=[2018, 2019, 2020, 2021, 2023, 2023, 2024, 2024, 2025],
        num_votes=[50_000] * 9,
    )
    u = user([0.6] * 7, ratings={"t0": 5.0})

    monkeypatch.setattr(re, "OPTIMAL_EXCLUDES_NEW_RELEASES", True)
    lanes_b = rank_candidates(u, cat, k=3)
    assert all(c.film.year < re.NEW_RELEASES_MIN_YEAR for c in lanes_b.optimal)
    assert len(lanes_b.new_releases) == 3

    monkeypatch.setattr(re, "OPTIMAL_EXCLUDES_NEW_RELEASES", False)
    lanes_a = rank_candidates(u, cat, k=3)
    assert len(lanes_a.new_releases) == 3


def test_optimal_keeps_new_releases_when_filters_ask_for_recent_years():
    from contracts.schemas import Filters

    cat = make_catalog(
        np.full((6, 7), 0.6),
        movie_id=[1, 2, 3, 4, None, None],
        year=[2018, 2019, 2023, 2024, 2024, 2025],
        num_votes=[50_000] * 6,
    )
    lanes = rank_candidates(user([0.6] * 7, ratings={"t0": 5.0}), cat, Filters(year_min=2024), k=3)
    assert lanes.optimal, "optimal must not go empty when the session asks for 2024+"
    assert all(c.film.year >= 2024 for c in lanes.optimal)


def test_new_releases_svd_weight_redistribution():
    from ml.engine.reranker_explainer import _new_releases_scores

    # t0: seen input; t1, t3: with movie_id; t2: without movie_id (tied with t1 on votes, quality, axes, fam)
    cat = make_catalog(
        np.zeros((4, 7)),
        movie_id=[1, 2, None, 3],
        year=[2024, 2024, 2024, 2024],
        num_votes=[10_000, 20_000, 20_000, 30_000],
        imdb_z=[0.0, 0.5, 0.5, 1.0],
    )
    cat.svd = np.array([[1.0, 0.0], [-0.5, 0.0], [0.9, 0.0], [1.0, 0.0]], dtype=np.float32)
    u = user(vec(), seen=["t0"], ratings={"t0": 5.0})
    rows = np.array([1, 2, 3])
    s = _new_releases_scores(u, cat, rows)
    # t1 has lowest SVD (-0.5 -> p_svd=1/3), so t2 (no ML, 0.20 redistributed) beats t1
    assert s[1] > s[0]
    # Without user SVD signal, all three get 0.20 redistributed (divided by 0.80)
    s_no_svd = _new_releases_scores(user(vec(), seen=["t0"]), cat, rows)
    assert s_no_svd[1] == pytest.approx(s_no_svd[0])
    # t3 is top on votes (3/3), quality (3/3), tied on fam (2/3) & axes (2/3) -> (0.3*1 + 0.3*(2/3) + 0.15*1 + 0.05*(2/3)) / 0.80
    expected_top = (0.30 * 1.0 + 0.30 * (2 / 3) + 0.15 * 1.0 + 0.05 * (2 / 3)) / 0.80
    assert s_no_svd[2] == pytest.approx(expected_top)


def test_new_releases_explanation_from_credits():
    cat = make_catalog(
        np.zeros((5, 7)),
        year=[2020, 2021, 2024, 2024, 2024],
        num_votes=[10_000, 10_000, 2000, 2000, 2000],
        director_ids=[["d_a"], ["d_b"], ["d_a"], ["d_x"], ["d_y"]],
        writer_ids=[["w_x"], ["w_b"], ["w_b"], ["w_x"], ["w_y"]],
    )
    cat.crew_roles = pl.DataFrame({
        "tconst": ["t0", "t1", "t3"],
        "person": ["comp_1", "comp_1", "comp_1"],
        "role": ["composer", "composer", "composer"],
    })
    # User saw t0 (d_a, comp_1) and t1 (d_b, w_b, comp_1)
    # For t2: d_a has 1 seen (t0), w_b has 1 seen (t1) -> tie broken by director > writer
    # For t3: comp_1 has 2 seen (t0, t1) -> composer wins
    # For t4: nobody seen -> year only
    u = user(vec(), seen=["t0", "t1"], ratings={"t0": 3.0, "t1": 5.0})
    lanes = rank_candidates(u, cat, k=10)
    by_tc = {c.film.tconst: c.explanation.release for c in lanes.new_releases}
    assert by_tc["t2"].year == 2024 and by_tc["t2"].role == "director" and by_tc["t2"].person == "d2"  # director: name, not id (D-150)
    assert by_tc["t2"].via is not None and by_tc["t2"].via.tconst == "t0"
    assert by_tc["t3"].role == "composer" and by_tc["t3"].person == "comp_1"
    assert by_tc["t3"].via is not None and by_tc["t3"].via.tconst == "t1"  # higher rated than t0
    assert by_tc["t4"].year == 2024 and by_tc["t4"].role is None and by_tc["t4"].via is None
