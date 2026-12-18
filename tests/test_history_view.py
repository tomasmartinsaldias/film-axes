"""D-262: history view (timeline, epochs, changes) on a synthetic history; no network, no real data."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, EvidenceFact, HistoryItem, ViewerHistoryView
from ml.engine import review_words
from ml.engine.history_view import build_history_view
from ml.engine.viewer_evidence import build_evidence, build_viewer_evidence

N = 400
CUT = date(2024, 1, 1)


def tt(i: int) -> str:
    return f"tt{i:07d}"


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    path = tmp_path_factory.mktemp("cat")
    rng = np.random.default_rng(1)
    pl.DataFrame({
        "tconst": [tt(i) for i in range(N)],
        "title": [f"Film {i}" for i in range(N)],
        "year": [1950 + i % 30 if i < 200 else 1995 + i % 25 for i in range(N)],
        "runtime_minutes": (80 + np.arange(N) % 60).tolist(),
        "average_rating": np.round(rng.uniform(4, 9, N), 1).tolist(),
        "num_votes": (6000 + rng.integers(0, 100000, N)).tolist(),
        "director_ids": [[f"nm{i // 10:03d}"] for i in range(N)],
        "director_names": [[f"Dir {i // 10}"] for i in range(N)],
        **{f"ax_{a}": np.zeros(N, dtype=np.float32) for a in AXES},
    }).write_parquet(path / "catalog_7axes.parquet")
    return load_catalog_from(path)


def load_catalog_from(path):
    from ml.engine.catalog import load_catalog
    return load_catalog(path)


EXTRAS = pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})


def item(i, when, rating, liked=False, rewatch=False):
    return HistoryItem(tt(i), rating, when, None, liked, None, rewatch)


def history(n_before=80, n_since=80, undated=5):
    """Low ratings of old films before CUT, high ratings of recent films after it."""
    rng = np.random.default_rng(0)
    out = [item(i, CUT - timedelta(days=4 * (n_before - i)), float(rng.choice([2.0, 2.5, 3.0, 3.5])), rewatch=i < 3)
           for i in range(n_before)]
    out += [item(200 + i, CUT + timedelta(days=4 * i), float(rng.choice([3.5, 4.0, 4.5, 5.0])), True, i < 3)
            for i in range(n_since)]
    return out + [item(390 + i, None, 4.0) for i in range(undated)]


def view(h, cat, **kw):
    return build_history_view(h, cat, extras=EXTRAS, review_background=review_words.ReviewBackground(), n_boot=200, **kw)


def with_cut(h, cat):
    return build_evidence(h, [], cat, cut=CUT, extras=EXTRAS, n_boot=200)


def epoch_films(e):
    p = e.portrait
    return {t for i in p.facets + p.repels + p.choices + p.blind_spots for t in i.films}


def test_epochs_hold_only_their_window(cat):
    h = history()
    v = view(h, cat, evidence=with_cut(h, cat))
    ViewerHistoryView.model_validate_json(v.model_dump_json())
    assert v.cut_date == CUT and [e.key for e in v.epochs] == ["before", "since"]
    assert v.n_dated == 160 and v.n_undated == 5
    before, since = v.epochs
    assert before.end < CUT <= since.start
    old, new = {tt(i) for i in range(80)}, {tt(200 + i) for i in range(80)}
    assert epoch_films(before) and epoch_films(before) <= old
    assert epoch_films(since) and epoch_films(since) <= new
    assert before.stats.n == since.stats.n == 80
    assert before.stats.mean_rating < since.stats.mean_rating
    assert before.stats.share_liked == 0 and since.stats.share_liked == 1
    assert "etapa anterior" in str(before.portrait.facets) and "etapa actual" not in str(before.portrait)
    assert set(v.films) >= epoch_films(before) | epoch_films(since)


def test_timeline_by_year(cat):
    h = history()
    v = view(h, cat, evidence=with_cut(h, cat))
    assert [y.year for y in v.timeline] == sorted({x.watched_date.year for x in h if x.watched_date})
    assert sum(y.n for y in v.timeline) == 160
    for y in v.timeline:
        assert len(y.films) <= 6 and all({x.tconst: x for x in h}[t].watched_date.year == y.year for t in y.films)


def test_changes_compare_by_name(cat):
    h = history()
    v = view(h, cat, evidence=with_cut(h, cat))
    by = {c.section: c for c in v.changes}
    for c in by.values():
        assert not set(c.appeared) & set(c.gone)
    generic = {"Tus notas más altas", "Tus notas más bajas"}
    assert all(not generic & set(c.appeared + c.gone + c.kept) for c in by.values())


def test_current_epoch_drops_facts_that_used_the_whole_history(cat):
    h = history()
    ev = with_cut(h, cat)
    leaked = [EvidenceFact(id="E5.choice.c0", kind="choice", values={"scope": "all_dated", "terms_toward": ["x"], "d": 0.5}),
              EvidenceFact(id="E5.choice.summary", kind="choice", values={"scope": "all_dated"})]
    v = view(h, cat, evidence=ev.model_copy(update={"facts": [*ev.facts, *leaked]}))
    since = v.epochs[1]
    assert not any(i.evidence_ids[0] == "E5.choice.c0" for i in since.portrait.choices)
    assert "choice" in since.not_enough_data


def test_detects_the_cut_without_evidence(cat):
    h = history(120, 120)
    built = build_viewer_evidence(h, [], cat, extras=EXTRAS, review_background=review_words.ReviewBackground(), n_boot=200)
    assert built.cut_date is not None
    v = view(h, cat)
    assert v.cut_date == built.cut_date
    assert v.epochs[0].end < built.cut_date <= v.epochs[1].start


def test_without_cut_only_the_timeline(cat):
    h = [item(i, date(2023, 1, 1) + timedelta(days=i), 3.0) for i in range(30)]
    v = view(h, cat)
    assert v.cut_date is None and not v.epochs and not v.changes and v.timeline


def test_empty_history(cat):
    v = view([], cat)
    assert not v.timeline and not v.epochs and not v.films


def test_films_map_covers_the_current_evidence_ids(cat):
    from contracts.schemas import EvidenceFact, EvidenceFilm, ViewerEvidence

    a, b, c = [str(t) for t in cat.df["tconst"].head(3)]
    facts = [EvidenceFact(id="E8.bursts", kind="obsession", values={"bursts": [{"tconsts": [a, "tt9999999"]}]}),
             EvidenceFact(id="E10.rabbit_holes", kind="watchlist", films=[EvidenceFilm(tconst=b)]),
             EvidenceFact(id="E5.choice.c0", kind="choice", films=[EvidenceFilm(tconst=c)])]
    view = build_history_view([], cat, evidence=ViewerEvidence(n_history=0, facts=facts))
    assert set(view.films) == {a, b, c}
