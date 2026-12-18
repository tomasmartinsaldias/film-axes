from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem, ViewerEvidence, WatchlistItem
from ml.engine.catalog import load_catalog
from ml.engine.viewer_evidence import build_evidence

N = 700
D0 = date(2024, 1, 1)


def tt(i: int) -> str:
    return f"tt{i:07d}"


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("cat")
    rng = np.random.default_rng(1)
    M = np.zeros((N, 7), dtype=np.float32)
    director = [f"nm{i // 10:03d}" for i in range(N)]  # films 0-9 share nm000, 10-19 nm001, ...
    pl.DataFrame({
        "tconst": [tt(i) for i in range(N)],
        "title": [f"Film {i}" for i in range(N)],
        "year": (1940 + (np.arange(N) * 7) % 84).tolist(),
        "runtime_minutes": (80 + np.arange(N) % 60).tolist(),
        "original_language": ["en" if i % 3 else "fr" for i in range(N)],
        "average_rating": np.round(rng.uniform(4, 9, N), 1).tolist(),
        "num_votes": (1000 + rng.integers(0, 100000, N)).tolist(),
        "director_ids": [[d] for d in director],
        "director_names": [[f"Dir {d}"] for d in director],
        "writer_ids": [[f"wr{i // 10:03d}"] for i in range(N)],
        **{f"ax_{a}": M[:, k] for k, a in enumerate(AXES)},
    }).write_parquet(path / "catalog_7axes.parquet")
    return load_catalog(path)


def no_extras():
    return pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})


def hist(n=60, seed=0, start=D0, step=10, **kw):
    rng = np.random.default_rng(seed)
    return [HistoryItem(tt(i), float(rng.integers(1, 11)) / 2, start + timedelta(days=step * i), kw.get("review"),
                        bool(rng.integers(0, 2)), None, False, kw.get("tags", ())) for i in range(n)]


def by_id(ev):
    return {f.id: f for f in ev.facts}


def run(h, w=(), cat=None, **kw):
    return build_evidence(h, list(w), cat, extras=kw.pop("extras", no_extras()), n_boot=200, **kw)


def test_validates_serializes_and_is_deterministic(cat):
    h = hist(120)
    a, b = run(h, cat=cat, seed=3), run(h, cat=cat, seed=3)
    ViewerEvidence.model_validate_json(a.model_dump_json())
    assert a.model_dump_json() == b.model_dump_json()
    assert {"E0.summary", "E1.calibration.current", "E3.favorites", "E4.choice.decade"} <= set(by_id(a))


def test_fallback_vs_explicit_cut(cat):
    h = hist(120)  # ~1190 days
    fb = by_id(run(h, cat=cat))["E0.summary"].values
    assert fb["stage_rule"] == "fallback_18m" and fb["ref_date"] == h[-1].watched_date.isoformat()
    ev = run(h, cat=cat, cut=D0 + timedelta(days=600))
    s = by_id(ev)["E0.summary"].values
    assert s["stage_rule"] == "cut" and ev.cut_date == D0 + timedelta(days=600)
    assert s["n_current"] + s["n_previous"] == 120 and s["n_current"] == 60


def test_as_of_truncates_history_and_watchlist(cat):
    h = hist(120)
    cutoff = D0 + timedelta(days=500)
    wl = [WatchlistItem(tconst=tt(200), added=D0), WatchlistItem(tconst=tt(201), added=cutoff + timedelta(days=5)), WatchlistItem(tconst=tt(202), added=None)]
    ev = run(h, wl, cat=cat, as_of=cutoff)
    s = by_id(ev)["E0.summary"].values
    assert ev.n_history == 51 and s["ref_date"] == cutoff.isoformat()


def test_e1_shift_sign(cat):
    old = [HistoryItem(tt(i), 3.0, D0 + timedelta(days=i), None) for i in range(40)]
    new = [HistoryItem(tt(100 + i), 4.5, date(2024, 12, 1) + timedelta(days=i), None) for i in range(40)]
    f = by_id(run(old + new, cat=cat, cut=date(2024, 12, 1)))["E1.calibration.shift"]
    assert f.values["diff"] == 1.5 and f.ci[0] > 0 and f.values["significant"]


def test_e1_skips_previous_when_small(cat):
    h = hist(30, step=40)  # most films in the last 18 months, few previous
    ev = run(h, cat=cat, cut=D0 + timedelta(days=400))
    assert "E1.calibration.previous" not in by_id(ev)


def test_e3_rejections_strictly_below_median(cat):
    h = [HistoryItem(tt(i), 3.0, D0 + timedelta(days=i), None) for i in range(12)]
    ev = by_id(run(h, cat=cat))
    assert "E3.favorites" not in ev and "E3.rejections" not in ev  # all equal to the median: no extremes
    h[0] = HistoryItem(tt(0), 1.0, D0, None)
    rej = by_id(run(h, cat=cat))["E3.rejections"]
    assert [f.tconst for f in rej.films] == [tt(0)] and all(f.rating < 3 for f in rej.films)


def test_e3_needs_ten_rated(cat):
    assert "E3.favorites" not in by_id(run(hist(9), cat=cat))


def test_e7_detects_planted_gap(cat):
    df = cat.df
    pop = [i for i in range(N) if df["num_votes"][i] >= 5000]
    best = max(pop, key=lambda i: df["average_rating"][i])
    worst = min(pop, key=lambda i: df["average_rating"][i])
    mid = [i for i in pop if i not in (best, worst)][:20]
    h = [HistoryItem(tt(i), 3.0, D0 + timedelta(days=k), None) for k, i in enumerate(mid)]
    h += [HistoryItem(tt(best), 0.5, D0 + timedelta(days=30), None), HistoryItem(tt(worst), 5.0, D0 + timedelta(days=31), None)]
    ev = by_id(run(h, cat=cat))
    assert ev["E7.below_consensus"].values["gaps"][0]["tconst"] == tt(best)
    assert ev["E7.above_consensus"].values["gaps"][0]["tconst"] == tt(worst)
    assert ev["E7.agreement"].values["informational"] and ev["E7.agreement"].ci is not None


def test_e8_burst_and_spread(cat):
    close = [HistoryItem(tt(i), 4.0, D0 + timedelta(days=10 * i), None) for i in range(3)]  # director nm000, 20 days
    spread = [HistoryItem(tt(10 + i), 4.0, D0 + timedelta(days=100 + 45 * i), None) for i in range(3)]  # nm001, 90 days
    rew = [HistoryItem(tt(300), 4.0, D0, None, rewatch=True)]
    ev = by_id(run(close + spread + rew, cat=cat))
    bursts = ev["E8.bursts"].values["bursts"]
    assert len(bursts) == 1 and bursts[0]["type"] == "director" and bursts[0]["count"] == 3
    assert bursts[0]["name"] == "Dir nm000"
    assert ev["E8.rewatches"].values["count"] == 1


def test_e8_collection_burst(cat):
    h = [HistoryItem(tt(100 + 10 * i), 4.0, D0 + timedelta(days=3 * i), None) for i in range(4)]
    extras = pl.DataFrame({"tconst": [x.tconst for x in h], "collection": ["Saga"] * 4})
    b = by_id(run(h, cat=cat, extras=extras))["E8.bursts"].values["bursts"]
    assert b[0]["type"] == "collection" and b[0]["name"] == "Saga" and b[0]["count"] == 4


def test_e10_threshold(cat):
    h = hist(30)
    ref = h[-1].watched_date
    for n, present in ((10, False), (40, True)):
        wl = [WatchlistItem(tconst=tt(300 + i), added=ref - timedelta(days=i)) for i in range(n)]
        assert ("E10.recent_adds" in by_id(run(h, wl, cat=cat))) is present


def test_e10_rabbit_hole(cat):
    h = [HistoryItem(tt(0), 4.0, D0, None)]
    wl = [WatchlistItem(tconst=tt(300 + i), added=D0 + timedelta(days=200 + i)) for i in range(35)]
    wl += [WatchlistItem(tconst=tt(5), added=D0 + timedelta(days=2)), WatchlistItem(tconst=tt(400), added=D0 + timedelta(days=2))]  # tt5 shares nm000
    h.append(HistoryItem(tt(500), 4.0, D0 + timedelta(days=240), None))
    f = by_id(run(h, wl, cat=cat))["E10.rabbit_holes"]
    assert f.values["examples"][0] == {"watched": tt(0), "added": [tt(5)]}


def test_own_letterboxd_tags_are_not_evidence(cat):  # D-235: only one of 8 exporters tags, so tags never become facts
    h = [HistoryItem(x.tconst, x.rating, x.watched_date, None, tags=("a",)) for x in hist(50)]
    assert not any(f.kind == "own_tags" or f.id.startswith("E11") for f in run(h, cat=cat).facts)


def test_quote_and_film_cap(cat):
    h = hist(60, review="x" * 400)
    for f in run(h, cat=cat).facts:
        assert len(f.films) <= 20 and all(len(x.quote or "") <= 280 for x in f.films)


def test_edge_cases(cat):
    assert run([], cat=cat).n_history == 0
    unrated = [HistoryItem(tt(i), None, D0 + timedelta(days=i), None) for i in range(40)]
    run(unrated, cat=cat)
    run(hist(5), cat=cat)
    run(hist(40), [WatchlistItem(tconst=tt(1), added=None)], cat=cat, as_of=D0 + timedelta(days=100))
    undated = [HistoryItem(tt(i), 3.0, None, None) for i in range(30)]
    assert run(undated, cat=cat).n_history == 30
    run(hist(50), cat=cat, cut=date(2030, 1, 1))  # empty current stage


def test_large_random_history_within_contract(cat):
    rng = np.random.default_rng(7)
    h = [HistoryItem(tt(i), float(rng.integers(1, 11)) / 2 if rng.random() < 0.8 else None,
                     D0 + timedelta(days=int(rng.integers(0, 1500))), "r" * 150 if rng.random() < 0.3 else None,
                     bool(rng.random() < 0.3), None, bool(rng.random() < 0.05), ("t1",) if rng.random() < 0.4 else ())
         for i in range(600)]
    wl = [WatchlistItem(tconst=tt(i), added=D0 + timedelta(days=int(rng.integers(1000, 1500)))) for i in range(600, 700)]
    ev = run(h, wl, cat=cat)
    assert len(ev.facts) <= 120
    ViewerEvidence.model_validate_json(ev.model_dump_json())


def test_logged_only_films_do_not_enter_stages_but_respect_time_machine(cat):
    diary = [HistoryItem(f"tt{i:07d}", 4.0, D0 + timedelta(days=i), None) for i in range(12)]
    backfill = [HistoryItem(f"tt{i:07d}", 2.0, None, None, logged_date=D0 + timedelta(days=11)) for i in range(12, 40)]
    ev = run(diary + backfill, cat=cat)
    s = next(f for f in ev.facts if f.id == "E0.summary").values
    assert s["n_current"] == 12 and s["n_without_diary_date"] == 28 and s["n_history"] == 40
    early = run(diary + backfill, cat=cat, as_of=D0 + timedelta(days=5))
    assert next(f for f in early.facts if f.id == "E0.summary").values["n_history"] == 6


def test_time_machine_keeps_films_watched_again_later(cat):
    h = [HistoryItem(tt(i), 3.0, D0 + timedelta(days=i), None) for i in range(10)]
    h.append(HistoryItem(tt(50), 5.0, D0 + timedelta(days=900), None, logged_date=D0, rewatch=True))
    ev = run(h, cat=cat, as_of=D0 + timedelta(days=30))
    s = by_id(ev)["E0.summary"].values
    assert s["n_history"] == 11 and s["n_dated"] == 10 and "E8.rewatches" not in by_id(ev)


def test_calibration_shift_needs_enough_rated_films(cat):
    prev = [HistoryItem(tt(i), 4.0 if i < 2 else None, D0 + timedelta(days=i), None) for i in range(25)]
    cur = [HistoryItem(tt(100 + i), 3.0, D0 + timedelta(days=400 + i), None) for i in range(30)]
    assert "E1.calibration.shift" not in by_id(run(prev + cur, cat=cat, cut=D0 + timedelta(days=400)))


def test_bursts_do_not_chain_past_30_days(cat):
    from ml.engine.viewer_evidence.base import _bursts
    items = [(D0 + timedelta(days=14 * k), {"tconst": tt(k)}) for k in range(10)]
    for films, start, end in _bursts(items):
        assert (end - start).days <= 30


def _stage_hist(cat, n_prev, n_cur, n_undated=0, seed=3):
    df = cat.df
    pop = [i for i in range(N) if df["num_votes"][i] >= 5000]
    rng = np.random.default_rng(seed)
    pick = rng.permutation(pop)[: n_prev + n_cur + n_undated]
    cut = D0 + timedelta(days=1000)
    h = []
    for k, i in enumerate(pick):
        imdb = df["average_rating"][int(i)]
        if k < n_prev:  # previous stage tracks IMDb
            r, d = float(np.clip(np.round(imdb - 4) / 2 + 0.5, 0.5, 5)), cut - timedelta(days=1 + k)
        elif k < n_prev + n_cur:  # current stage unrelated to IMDb
            r, d = float(rng.integers(1, 11)) / 2, cut + timedelta(days=k)
        else:
            r, d = float(rng.integers(1, 11)) / 2, None
        h.append(HistoryItem(tt(int(i)), r, d, None))
    return h, cut


def test_e7_by_stage_detects_drop_in_agreement(cat):
    h, cut = _stage_hist(cat, 60, 60)
    v = by_id(run(h, cat=cat, cut=cut))["E7.agreement_by_stage"].values
    assert v["previous"]["spearman"] > 0.8 and abs(v["current"]["spearman"]) < 0.4
    assert v["change"]["value"] < -0.4 and v["change"]["significant"] is True
    assert v["change"]["ci"][1] < 0 and v["previous"]["n"] >= 20 and v["current"]["ci"] is not None


def test_e7_by_stage_small_group_is_skipped_and_has_no_change(cat):
    h, cut = _stage_hist(cat, 60, 12, n_undated=25)
    v = by_id(run(h, cat=cat, cut=cut))["E7.agreement_by_stage"].values
    assert "current" not in v and v["skipped"] == {"current": 12}
    assert "previous" in v and "undated" in v and "change" not in v


def test_e7_by_stage_deterministic_and_keeps_agreement(cat):
    h, cut = _stage_hist(cat, 40, 40)
    a = by_id(run(h, cat=cat, cut=cut, seed=5))
    b = by_id(run(h, cat=cat, cut=cut, seed=5))
    assert a["E7.agreement_by_stage"].model_dump() == b["E7.agreement_by_stage"].model_dump() if hasattr(a["E7.agreement_by_stage"], "model_dump") else a["E7.agreement_by_stage"] == b["E7.agreement_by_stage"]
    assert "E7.agreement" in a


def test_e8_bursts_flag_current_stage_and_as_of_brings_old_ones_back(cat):
    close = [HistoryItem(tt(i), 4.0, D0 + timedelta(days=10 * i), None) for i in range(3)]  # director nm000, early
    late = [HistoryItem(tt(200), 4.0, D0 + timedelta(days=900), None), HistoryItem(tt(300), 4.0, D0 + timedelta(days=5), None, rewatch=True),
            HistoryItem(tt(301), 4.0, D0 + timedelta(days=901), None, rewatch=True)]
    ev = by_id(run(close + late, cat=cat))
    assert ev["E8.bursts"].values["bursts"][0]["in_current_stage"] is False
    assert ev["E8.rewatches"].values["count"] == 2 and ev["E8.rewatches"].values["count_current_stage"] == 1
    early = by_id(run(close + late, cat=cat, as_of=D0 + timedelta(days=30)))
    assert early["E8.bursts"].values["bursts"][0]["in_current_stage"] is True
    cur = [HistoryItem(tt(10 + i), 4.0, D0 + timedelta(days=880 + 5 * i), None) for i in range(3)]  # nm001, recent
    flags = {b["name"]: b["in_current_stage"] for b in by_id(run(close + cur, cat=cat))["E8.bursts"].values["bursts"]}
    assert flags == {"Dir nm000": False, "Dir nm001": True}
