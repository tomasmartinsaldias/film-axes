import io
import zipfile
from datetime import date

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history

N = 40
HEADER = "Date,Name,Year,Letterboxd URI"


@pytest.fixture
def cat(tmp_path):
    """Films 0-19 are +1 on the first axis and 20-39 are -1; all share the same IMDb rating."""
    M = np.zeros((N, 7), dtype=np.float32)
    M[:20, 0], M[20:, 0] = 1, -1
    pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(N)],
        "average_rating": [7.0] * N,
        "num_votes": [1000 + i for i in range(N)],
        **{f"ax_{axis}": M[:, k] for k, axis in enumerate(AXES)},
    }).write_parquet(tmp_path / "catalog_7axes.parquet")
    lookup = [(f"film {i}", 2000, f"tt{i:07d}", "primary") for i in range(N)]
    lookup += [("twin", 2000, "tt0000001", "aka"), ("twin", 2000, "tt0000002", "primary")]
    pl.DataFrame(lookup, schema=["title_norm", "year", "tconst", "source"], orient="row").write_parquet(
        tmp_path / "title_lookup.parquet")
    return load_catalog(tmp_path)


def export(**files: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, rows in files.items():
            path = "likes/films.csv" if name == "likes" else f"{name}.csv"
            extra = {"ratings": ",Rating", "diary": ",Rating,Watched Date", "reviews": ",Rating,Review"}.get(name, "")
            archive.writestr(path, "\n".join([HEADER + extra, *rows]))
    return buffer.getvalue()


def row(i: int, *extra, year=2000) -> str:
    return ",".join(["2024-01-01", f"Film {i}", str(year), "uri", *map(str, extra)])


def history(ratings: dict[int, float | None], hearts=()) -> list[HistoryItem]:
    return [HistoryItem(f"tt{i:07d}", r, None, None, i in hearts) for i, r in ratings.items()]


def test_merges_files_matches_by_year_and_reports_the_rest(cat):
    raw = export(
        watched=[row(1), row(2, year=2001), row(3, year=2002), row(99)],
        ratings=[row(1, 4.5)],
        diary=[row(1, 3.0, "2023-05-01"), row(1, 4.0, "2024-05-01")],
        reviews=[row(2, "", "muy buena")],
        watchlist=[row(5), row(98), "2024-01-01,Twin,2000,uri"],
        likes=[row(1)],
    )
    items, watchlist, stats = parse_letterboxd_zip(raw, cat)
    by_id = {h.tconst: h for h in items}

    assert set(by_id) == {"tt0000001", "tt0000002"}  # year ± 1 matches, ± 2 does not
    first = by_id["tt0000001"]
    assert (first.rating, first.watched_date, first.liked) == (4.5, date(2024, 5, 1), True)
    assert by_id["tt0000002"].review == "muy buena"
    assert [w.tconst for w in watchlist] == ["tt0000005", "tt0000002"]  # primary title beats the aka
    assert stats.matched == 4 and stats.unmatched == 3
    assert stats.unmatched_watchlist == ["Film 98 (2000)"]


def test_ignores_deleted_folders_and_rejects_bad_files(cat):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("watched.csv", f"{HEADER}\n{row(1)}")
        archive.writestr("deleted/diary.csv", f"{HEADER}\n{row(2)}")
    assert [h.tconst for h in parse_letterboxd_zip(buffer.getvalue(), cat)[0]] == ["tt0000001"]
    with pytest.raises(ValueError):
        parse_letterboxd_zip(b"plain text", cat)
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("notes.txt", "x")
    with pytest.raises(ValueError):
        parse_letterboxd_zip(empty.getvalue(), cat)


def test_stars_point_towards_what_was_rated_higher(cat):
    items = history({**{i: 4.5 for i in range(10)}, **{i: 2.0 for i in range(20, 30)}})
    user = user_from_history(items, [], cat)
    assert user.u[0] > 0.9 and user.u[1:] == [0.0] * 6
    assert set(user.anchors_pool) <= {f"tt{i:07d}" for i in range(10)}


def test_unrated_films_are_not_read_as_dislikes(cat):
    """An intermittent rater: only the rated films carry contrast."""
    rated = {**{i: 4.5 for i in range(10)}, **{i: 2.0 for i in range(20, 30)}}
    with_unrated = {**rated, **{i: None for i in range(10, 20)}}
    a = user_from_history(history(rated), [], cat)
    b = user_from_history(history(with_unrated), [], cat)
    assert a.u[0] == pytest.approx(b.u[0])


def test_hearts_only_reads_the_missing_heart(cat):
    items = history({i: None for i in range(N)}, hearts=range(20, 32))
    user = user_from_history(items, [], cat)
    assert user.u[0] < -0.9
    assert set(user.anchors_pool) == {f"tt{i:07d}" for i in range(20, 32)}


def test_without_contrast_the_choice_of_films_decides(cat):
    items = history({i: 4.0 for i in range(5)})
    with pytest.raises(ValueError):
        user_from_history(items, [], cat)
    cat.pop_mean = np.zeros(7)
    assert user_from_history(items, [], cat).u[0] > 0.9
