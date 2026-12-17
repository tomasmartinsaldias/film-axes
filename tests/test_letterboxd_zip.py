import io
import zipfile
from datetime import date

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, HistoryItem
from ml.engine.catalog import load_catalog
from ml.engine.letterboxd_parser import (
    _contrast_reliability,
    _heart_habit,
    parse_letterboxd_zip,
    user_from_history,
)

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


def test_the_heart_is_compared_with_the_habit_of_that_time(cat):
    """Early on every film gets a heart and later none does: neither stretch says anything."""
    early = [HistoryItem(f"tt{i:07d}", None, None, None, True, date(2020, 1, 1)) for i in range(20)]
    late = [HistoryItem(f"tt{i:07d}", None, None, None, False, date(2024, 1, 1)) for i in range(20, 40)]
    with pytest.raises(ValueError):
        user_from_history(early * 3 + late * 3, [], cat)
    assert user_from_history([HistoryItem(h.tconst, None, None, None, h.liked) for h in early + late], [], cat).u[0] > 0.9


def test_weak_contrast_gives_way_to_the_choice_gradually(cat):
    """Films of the first pole are chosen; the hearts inside them lean to the second axis pole."""
    cat.pop_mean = np.array([1.0, 0.25, 0, 0, 0, 0, 0])  # the choice says nothing: same as people
    cat.M[:5, 1] = 1
    chosen = {i: None for i in range(20)}
    values = [user_from_history(history(chosen, hearts=range(n)), [], cat).u[1] for n in range(6)]
    assert values[0] == 0 and all(a < b for a, b in zip(values, values[1:]))
    assert values[1] < 0.15  # one heart barely counts


def test_one_heart_among_many_films_is_weak_evidence():
    signed = np.array([0.5] + [-0.0005] * 1000)
    assert _contrast_reliability(signed) == pytest.approx(0.1)
    assert _contrast_reliability(np.array([1.0] * 10 + [-1.0] * 10)) == 1


def test_a_bulk_import_does_not_define_the_habit_of_later_films():
    bulk = [HistoryItem(f"a{i}", None, None, None, False, date(2020, 1, 1)) for i in range(1000)]
    later = [HistoryItem(f"b{i}", None, None, None, True, date(2021, 1, 1 + i)) for i in range(20)]
    share = _heart_habit(bulk + later)
    assert share[-20:] == pytest.approx([0.4] * 20) and share[0] == 0


def test_log_date_is_the_first_one_and_undated_films_use_the_overall_habit(cat):
    raw = export(watched=["2023-03-01,Film 1,2000,uri"], ratings=["2024-07-01,Film 1,2000,uri,4.0"], likes=[row(1)])
    assert parse_letterboxd_zip(raw, cat)[0][0].logged_date == date(2023, 3, 1)
    items = [HistoryItem("a", None, None, None, True, date(2020, 1, 1)), HistoryItem("b", None, None, None, False),
             HistoryItem("c", None, None, None, False, date(2020, 1, 2))]
    assert _heart_habit(items) == pytest.approx([0.5, 1 / 3, 0.5])


def test_without_contrast_the_choice_of_films_decides(cat):
    items = history({i: 4.0 for i in range(5)})
    with pytest.raises(ValueError):
        user_from_history(items, [], cat)
    cat.pop_mean = np.zeros(7)
    assert user_from_history(items, [], cat).u[0] > 0.9


def test_folders_that_reuse_file_names_do_not_replace_the_real_files(cat):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("reviews.csv", f"{HEADER},Rating,Review\n{row(1, 4.0, 'mine')}")
        archive.writestr("watchlist.csv", f"{HEADER}\n{row(5)}")
        archive.writestr("likes/reviews.csv", "Date,Content\n2024-01-01,someone else")
        archive.writestr("lists/watchlist.csv", "Position,Name\n1,A list")
    items, watchlist, _ = parse_letterboxd_zip(buffer.getvalue(), cat)
    assert [h.review for h in items] == ["mine"] and [w.tconst for w in watchlist] == ["tt0000005"]


def test_unreadable_members_are_a_value_error(cat):
    with pytest.raises(ValueError):
        parse_letterboxd_zip(export(watched=["x" * 200_000]), cat)
    raw = bytearray(export(watched=[row(1)]))
    raw[raw.index(b"Film 1")] ^= 0xFF  # stored member whose checksum no longer matches
    with pytest.raises(ValueError):
        parse_letterboxd_zip(bytes(raw), cat)


def test_heart_bonus_recency_and_choice_signal(cat):
    stars = {**{i: 3.0 for i in range(10)}, **{i: 3.0 for i in range(20, 30)}}
    assert user_from_history(history(stars, hearts=range(10)), [], cat).u[0] > 0.9

    dated = [HistoryItem(f"tt{i:07d}", 4.5 if i < 10 else 2.0, date(2024, 1, 1), None) for i in [*range(10), *range(20, 30)]]
    recent = [HistoryItem(f"tt{i:07d}", 4.5, date(2014, 1, 1), None) for i in range(30, 40)]
    assert user_from_history(dated + recent, [], cat).u[0] > user_from_history(
        dated + [HistoryItem(h.tconst, 4.5, date(2024, 1, 1), None) for h in recent], [], cat).u[0]

    items = history({**{i: 4.5 for i in range(10)}, **{i: 2.0 for i in range(20, 30)}})
    contrast = user_from_history(items, [], cat).u[0]
    cat.pop_mean = np.array([1.0, 0, 0, 0, 0, 0, 0])  # the person chooses less of the first pole than people do
    assert user_from_history(items, [], cat).u[0] == pytest.approx(0.75 * contrast + 0.25 * np.tanh(2.5 * -1.0))


def test_anchors_are_completed_when_few_films_stand_out(cat):
    cat.pop_mean = np.zeros(7)
    user = user_from_history(history({i: 4.0 for i in range(12)}, hearts=[11]), [], cat)
    assert len(user.anchors_pool) >= 3 and "tt0000011" in user.anchors_pool


def test_unrated_films_are_compared_with_other_unrated_films(cat):
    """Hearts are common among rated films and absent among unrated ones: the latter stay neutral."""
    rated = {**{i: 4.5 for i in range(10)}, **{i: 2.0 for i in range(20, 30)}}
    base = user_from_history(history(rated, hearts=range(10)), [], cat)
    more = user_from_history(history({**rated, **{i: None for i in range(30, 40)}}, hearts=range(10)), [], cat)
    assert more.u[0] == pytest.approx(base.u[0])


def diary_export(*diary_lines: str, **files: list[str]) -> bytes:
    """Export whose diary has Rewatch and Tags columns; each diary line is a full CSV row."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("diary.csv", "\n".join(["Date,Name,Year,Letterboxd URI,Rating,Rewatch,Tags,Watched Date", *diary_lines]))
        for name, rows in files.items():
            archive.writestr("likes/films.csv" if name == "likes" else f"{name}.csv", "\n".join([HEADER, *rows]))
    return buffer.getvalue()


def diary_row(i: int, rewatch="", tags="", rating="4", name=None) -> str:
    quoted = '"' + tags.replace('"', '""') + '"' if tags else ""
    return f"2024-01-01,{name or f'Film {i}'},2000,uri,{rating},{rewatch},{quoted},2024-01-02"


def by_id(items):
    return {h.tconst: h for h in items}


def test_rewatch_from_diary_flag(cat):
    items, _, _ = parse_letterboxd_zip(diary_export(diary_row(1, rewatch="Yes"), diary_row(2, rewatch="yes"), diary_row(3)), cat)
    got = by_id(items)
    assert got["tt0000001"].rewatch and got["tt0000002"].rewatch
    assert not got["tt0000003"].rewatch


def test_rewatch_from_two_diary_rows_but_not_from_one(cat):
    items, _, _ = parse_letterboxd_zip(diary_export(diary_row(1), diary_row(1), diary_row(2)), cat)
    got = by_id(items)
    assert got["tt0000001"].rewatch and not got["tt0000002"].rewatch


def test_tags_are_stripped_and_deduplicated_across_rows(cat):
    rows = [diary_row(1, tags=" b ,a, ,b"), diary_row(1, tags="a, c")]
    items, _, _ = parse_letterboxd_zip(diary_export(*rows), cat)
    assert by_id(items)["tt0000001"].tags == ("b", "a", "c")


def test_tags_with_quotes_and_commas_inside_a_csv_field(cat):
    items, _, _ = parse_letterboxd_zip(diary_export(diary_row(1, tags='say "hi", other tag')), cat)
    assert by_id(items)["tt0000001"].tags == ('say "hi"', "other tag")


def test_films_without_diary_rows_get_defaults(cat):
    items, _, _ = parse_letterboxd_zip(diary_export(diary_row(1), watched=[row(2)], likes=[row(3)]), cat)
    got = by_id(items)
    assert got["tt0000002"].rewatch is False and got["tt0000002"].tags == ()
    assert got["tt0000003"].rewatch is False and got["tt0000003"].tags == ()


def test_two_export_keys_for_one_tconst_merge_rewatch_and_tags(cat):
    # "Film 5" (2000) and "Film 5" (2001) are different keys matching the same tconst
    rows = [diary_row(5, rewatch="Yes", tags="x, y"),
            "2024-01-01,Film 5,2001,uri,4,,\"y, z\",2024-01-02"]
    items, _, _ = parse_letterboxd_zip(diary_export(*rows), cat)
    item = by_id(items)["tt0000005"]
    assert item.rewatch and set(item.tags) == {"x", "y", "z"} and len(item.tags) == 3
