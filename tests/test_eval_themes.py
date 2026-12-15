from datetime import date

import numpy as np
import pytest

from contracts.schemas import HistoryItem
from ml.eval.themes import Profile, compare, lanes, loved_mask, theme_score


def _item(rating, liked=False):
    return HistoryItem(tconst="tt1", rating=rating, watched_date=date(2024, 1, 1), review=None, liked=liked)


def test_loved_mask_uses_own_scale_and_hearts():
    items = [_item(5.0), _item(4.5), _item(4.0), _item(3.0), _item(3.0), _item(2.0), _item(2.0), _item(None, liked=True), _item(None)]
    assert loved_mask(items).tolist() == [True, True, False, False, False, False, False, True, False]  # p80 < 4.5
    generous = [_item(5.0)] * 8 + [_item(4.5), _item(4.5)]  # p80 = 5: 4.5 no longer counts
    assert loved_mask(generous).tolist() == [True] * 8 + [False, False]


def test_lanes_split_separate_groups_and_respect_minimum():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal([1, 0, 0], 0.05, (10, 3)))
    b = np.abs(rng.normal([0, 0, 1], 0.05, (10, 3)))
    labels = lanes(np.vstack([a, b]))
    assert len(set(labels[:10])) == 1 and len(set(labels[10:])) == 1 and labels[0] != labels[10]
    assert set(lanes(a[:6])) == {0}  # fewer than 2 x MIN_PER_LANE: one lane


def test_theme_scores_rank_the_loved_theme_first():
    pytest.importorskip("sklearn")  # carriles fits a GMM
    T = np.eye(3, dtype=np.float32)
    p = Profile(rows=np.array([0, 1]), w=np.ones(2), loved=np.array([True, False]))
    cand = np.ones(3, bool)
    for kind in ("perfil", "carriles", "item"):
        s, _ = theme_score(kind, p, T, cand)
        assert s.argmax() == 0


def test_compare_needs_gain_ci_and_long_tail():
    old = np.array([[0, 4, 1, 0]] * 20, dtype=float)
    new = old + [0, 1, 0, 0]
    assert compare({"n": new, "o": old}, "n", "o")["wins"]
    new_tail = new - [0, 0, 1, 0]
    assert not compare({"n": new_tail, "o": old}, "n", "o")["wins"]


def test_celebrities_hide_the_future_and_use_the_own_bar(tmp_path):
    import polars as pl

    from ml.eval.themes import celebrities

    n = 60
    films = [f"tt{i:03d}" for i in range(n + 2)]
    rows = [("a", films[i], 3.0 if i < 30 else 5.0 if i % 2 else 4.5, f"2024-01-{1 + i // 3:02d}") for i in range(n)]
    rows += [("a", films[n], None, "2023-12-01"),  # unrated before the cut: seen
             ("a", films[n + 1], None, "2024-12-31")]  # unrated after the cut: not in the profile
    rows += [("b", films[i], 4.0, "2024-01-01") for i in range(10)]  # under 50 ratings: out
    path = tmp_path / "e.parquet"
    pl.DataFrame(rows, schema=["username", "tconst", "rating", "date"], orient="row").write_parquet(path)

    class Cat:
        idx = {t: i for i, t in enumerate(films)}

    people = celebrities(Cat(), np.ones(len(films), bool), path)
    assert [p.name for p in people] == ["a"]
    p = people[0]
    profile = {h.tconst for h in p.items}
    hidden = set(films[48:n])  # last 20 % of 60 rated entries by date
    assert not profile & hidden and films[n] in profile and films[n + 1] not in profile
    assert not p.cand[[Cat.idx[t] for t in profile]].any()
    # own p80 is 5.0 (>= 4.5), so only hidden 5-star films are relevant
    assert p.relevant == {Cat.idx[films[i]] for i in range(48, n) if i % 2}
