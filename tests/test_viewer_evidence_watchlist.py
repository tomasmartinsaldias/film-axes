from datetime import date, timedelta

import numpy as np

from contracts.schemas import WatchlistItem
from ml.engine.viewer_evidence import watchlist as wl
from ml.engine.viewer_evidence.taste import _components
from tests.test_viewer_evidence_taste import N_REAL, make_cat, tt

AS_OF = date(2024, 12, 31)


def adds(ids_old, ids_new, per_day=1):
    out = []
    for k, i in enumerate(ids_old):
        out.append(WatchlistItem(tconst=tt(int(i)), added=date(2022, 1, 1) + timedelta(days=k // per_day)))
    for k, i in enumerate(ids_new):
        out.append(WatchlistItem(tconst=tt(int(i)), added=date(2024, 3, 1) + timedelta(days=k // per_day)))
    return out


def split(rng, n_old, pool, n_new):
    """Disjoint old and new ids (a repeated film would be deduplicated)."""
    new = rng.choice(pool, n_new, replace=False)
    rest = np.setdiff1d(np.arange(N_REAL), new)
    return rng.choice(rest, n_old, replace=False), new


def facts(w, cat, **kw):
    return {f.id: f for f in wl.watchlist_type_facts(w, cat, ref=AS_OF, seed=0, **kw)}


def test_insufficient_recent(tmp_path):
    cat = make_cat(tmp_path, True)
    rng = np.random.default_rng(0)
    f = facts(adds(*split(rng, 150, np.arange(N_REAL), 10)), cat)
    assert list(f) == ["E10.type_insufficient"] and f["E10.type_insufficient"].values["n_recent"] == 10


def test_planted_shift_is_detected(tmp_path):
    cat = make_cat(tmp_path, True)
    s = _components(cat)["scores"][:, 0]
    rng = np.random.default_rng(1)
    top = np.argsort(-s[:N_REAL])[:300]
    f = facts(adds(*split(rng, 200, top, 60)), cat, n_perm=500, n_placebo=20)
    c0 = f["E10.type.c0"]
    assert c0.values["direction"] == "toward_positive" and c0.values["d"] >= 0.15 and not c0.values["label_mismatch"]
    assert len(c0.values["terms_toward"]) == 7 and 0 < len(c0.films) <= 5
    assert f["E10.type_summary"].values["n_reported"] >= 1


def test_null_reports_nothing(tmp_path):
    cat = make_cat(tmp_path, True)
    n = nf = 0
    for seed in range(6):
        rng = np.random.default_rng(10 + seed)
        ids = rng.choice(N_REAL, 260, replace=False)
        f = {x.id: x for x in wl.watchlist_type_facts(adds(ids[:200], ids[200:]), cat, ref=AS_OF, seed=seed, n_perm=500, n_placebo=20)}
        v = f["E10.type_summary"].values
        if seed == 0:
            assert v["n_by_tier"] == {"firm": 0, "probable": 0}  # fixed seed: the null reports nothing
        nf += v["n_by_tier"]["firm"] > 0
        n += sum(v["n_by_tier"].values()) > 0
    assert nf <= 1 and n <= 3  # firm + probable stays a low rate under the null (observed 2/6 on these seeds)


def test_same_day_adds_move_together(tmp_path):
    cat = make_cat(tmp_path, True)
    s = _components(cat)["scores"][:, 0]
    rng = np.random.default_rng(2)
    top = np.argsort(-s[:N_REAL])[:300]
    # 60 recent adds in only 3 days: with day-level permutation the evidence is far weaker than with 60 independent days
    w_days = adds(*split(rng, 200, top, 60), per_day=20)
    a = wl.analyse(w_days, cat, ref=AS_OF, seed=0, n_perm=500, n_placebo=0)
    b = wl.analyse(adds([int(x.tconst[2:]) for x in w_days[:200]], [int(x.tconst[2:]) for x in w_days[200:]], per_day=1),
                   cat, ref=AS_OF, seed=0, n_perm=500, n_placebo=0)
    qa = {c["component"]: c["q"] for c in a["components"]}
    qb = {c["component"]: c["q"] for c in b["components"]}
    assert 0 in qb and qb[0] < qa.get(0, 1.0)  # same films; clumped days cannot reach the significance of spread days


def test_window_anchors_on_ref_and_counts_later_adds(tmp_path):
    cat = make_cat(tmp_path, True)
    rng = np.random.default_rng(3)
    old, new = split(rng, 100, np.arange(N_REAL), 40)
    w = [WatchlistItem(tconst=tt(int(i)), added=date(2022, 1, 1) + timedelta(days=k)) for k, i in enumerate(old)]
    w += [WatchlistItem(tconst=tt(int(i)), added=date(2024, 1, 1) + timedelta(days=k)) for k, i in enumerate(new[:20])]
    w += [WatchlistItem(tconst=tt(int(i)), added=date(2025, 3, 1) + timedelta(days=k)) for k, i in enumerate(new[20:])]  # after the diary
    diary = date(2024, 12, 31)
    a = wl.analyse(w, cat, ref=diary, seed=0, n_perm=50, n_placebo=0)
    assert a["n_recent"] == 40 and a["start"] == date(2023, 12, 31)  # later adds count; window ends at no upper bound
    b = wl.analyse(w, cat, ref=None, seed=0, n_perm=50, n_placebo=0)  # anchored on the last add instead: window moves forward
    assert b["n_recent"] < 40


def test_pipeline_anchors_on_diary_and_as_of_trims_later_adds(tmp_path):
    from contracts.schemas import HistoryItem
    from ml.engine import review_words
    from ml.engine.viewer_evidence import build_viewer_evidence
    from tests.test_viewer_evidence_taste import N, no_extras
    cat = make_cat(tmp_path, True)
    rng = np.random.default_rng(4)
    ids = rng.choice(N_REAL, 340, replace=False)
    hist = [HistoryItem(tt(int(i)), 3.5, date(2024, 1, 1) + timedelta(days=k), None, False) for k, i in enumerate(ids[:200])]  # diary ends 2024-07-18
    wl_ids = ids[200:]
    w = [WatchlistItem(tconst=tt(int(i)), added=date(2022, 1, 1) + timedelta(days=k)) for k, i in enumerate(wl_ids[:80])]
    w += [WatchlistItem(tconst=tt(int(i)), added=date(2023, 9, 1) + timedelta(days=k)) for k, i in enumerate(wl_ids[80:110])]  # inside diary window
    w += [WatchlistItem(tconst=tt(int(i)), added=date(2024, 9, 1) + timedelta(days=k)) for k, i in enumerate(wl_ids[110:])]  # after the last diary entry
    w += [WatchlistItem(tconst=tt(N - 1), added=date(2024, 2, 1))]  # no genome (index >= N_REAL)
    kw = dict(extras=no_extras(), review_background=review_words.ReviewBackground(), n_boot=30)
    ev = build_viewer_evidence(hist, w, cat, **kw)
    ids_ = {f.id: f for f in ev.facts}
    meta = ids_.get("E10.type_summary") or ids_["E10.type_insufficient"]
    assert meta.values["n_recent"] == 30 + 30  # diary ref 2024-07-18 -> window from 2023-07-18; later adds counted
    ev2 = build_viewer_evidence(hist, w, cat, as_of=date(2024, 7, 18), **kw)
    meta2 = {f.id: f for f in ev2.facts}.get("E10.type_summary") or {f.id: f for f in ev2.facts}["E10.type_insufficient"]
    assert meta2.values["n_recent"] == 30  # adds after as_of are trimmed
    if "recent_since" in meta2.values:
        assert meta2.values["recent_since"] == "2023-07-18" and meta2.values["n_no_genome"] == 1


def test_tiers_by_q():
    d = np.array([0.3])
    for q, firm, prob in ((0.05, 1, 0), (0.15, 0, 1), (0.25, 0, 0)):
        _, f, p = wl._report(d, np.array([q]))
        assert (len(f), len(p)) == (firm, prob)
    _, f, p = wl._report(np.array([0.10]), np.array([0.05]))  # |d| below 0.15 is never reported
    assert len(f) == len(p) == 0


def test_facts_carry_tier_and_summary_counts(tmp_path):
    cat = make_cat(tmp_path, True)
    s = _components(cat)["scores"][:, 0]
    rng = np.random.default_rng(1)
    top = np.argsort(-s[:N_REAL])[:300]
    f = facts(adds(*split(rng, 200, top, 60)), cat, n_perm=500, n_placebo=20)
    assert f["E10.type.c0"].values["tier"] == "firm"
    v = f["E10.type_summary"].values
    assert v["n_by_tier"]["firm"] >= 1 and set(v["placebo_mean_by_tier"]) == {"firm", "probable"}
    assert isinstance(f["E10.type.c0"].values["evidence_weak"], bool)


def test_ranking_puts_probable_after_firm_and_cap():
    d = np.array([0.2, 0.9, 0.3, 0.5, 0.25, 0.4, 0.35, 0.6])
    firm, probable = np.array([0, 2]), np.array([1, 3, 4, 5, 6, 7])
    order = wl._ranked(d, firm, probable)
    assert order.tolist() == [2, 0, 1, 7, 3, 5, 6, 4]  # firm by |d|, then probable by |d|, even if larger
    assert len(order[:wl.MAX_COMPONENTS]) == 6 and set(order[:2]) == {0, 2}
