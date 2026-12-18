"""D-244: film text / proper-name filters and film / franchise counting units of review_words (synthetic data)."""

from contracts.schemas import HistoryItem
from ml.engine.review_words import ReviewBackground, ReviewFilter, distinctive_word_forms

BG = ReviewBackground(sources={"other": {"lang": {"es": {f"relleno{i}": 3 for i in range(10)}, "en": {}}}})


def _item(n, review, tconst=None):
    return HistoryItem(tconst=tconst or f"tt{n:07d}", rating=5.0, watched_date=None, review=review, liked=True)


def _words(items, **kw):
    return {w for w, _ in distinctive_word_forms(items, BG, k=30, **kw)}


def _items(word, n=6, tconsts=None):
    return [_item(i, f"Una escena de {word} que nos deja pensando.", tconsts[i] if tconsts else None) for i in range(n)]


def test_default_matches_explicit_review_unit():
    items = _items("cuchillo")
    assert _words(items) == _words(items, unit="review") and "cuchillo" in _words(items)


def test_film_text_drops_word_only_for_its_own_film():
    items = _items("cuchillo")
    film_text = {items[0].tconst: "Un cuchillo en la cocina", items[1].tconst: "otra cosa"}
    # 6 reviews, one drops the word: 5 units left, still >= 3
    flt = ReviewFilter("es", [h.review for h in items], film_text)
    assert flt.tokens(items[0].tconst, items[0].review).count("cuchillo") == 0
    assert "cuchillo" in flt.tokens(items[1].tconst, items[1].review)
    assert "cuchillo" in _words(items, film_text=film_text)
    all_own = {h.tconst: "cuchillo" for h in items[:4]}  # 2 units left < 3
    assert "cuchillo" not in _words(items, film_text=all_own)


def test_film_text_matches_after_fold_and_title():
    flt = ReviewFilter("es", [], {"tt1": "Los cuchillos"})
    assert flt.tokens("tt1", "cuchillo") == []


def test_proper_name_dropped_when_capitalized_mid_sentence_only():
    names = frozenset({"kubrick", "black"})
    reviews = ["Me gusta mucho Kubrick y su cine.", "Y luego Kubrick hizo otra.", "Un black humor muy negro.",
               "Es el black humor de siempre, y un Black Mirror."]
    flt = ReviewFilter("es", reviews, None, names)
    assert "kubrick" in flt.dropped_names
    assert "black" not in flt.dropped_names  # 1 of 3 occurrences capitalized mid-sentence
    assert flt.tokens("tt1", "Kubrick black") == ["black"]


def test_sentence_initial_capital_does_not_count_as_name():
    flt = ReviewFilter("es", ["Black es un color.", "Black cat.", "Un black cat."], None, frozenset({"black"}))
    assert flt.dropped_names == frozenset()


def test_names_filter_in_distinctive_words():
    items = [_item(i, "Gran trabajo de Kubrick con la camara.") for i in range(6)]
    assert "kubrick" in _words(items)
    assert "kubrick" not in _words(items, proper_names=frozenset({"kubrick"}))


def test_franchise_unit_collapses_films_of_a_collection():
    items = _items("primates", n=6)
    coll = {items[i].tconst: "saga" for i in range(4)}  # 4 films of one saga + 2 loose = 3 units
    assert "primates" in _words(items, unit="franchise", collection=coll)
    coll = {items[i].tconst: "saga" for i in range(6)}  # one unit only
    assert "primates" not in _words(items, unit="franchise", collection=coll)
    assert "primates" in _words(items, unit="film", collection=coll)


def test_film_unit_collapses_repeated_reviews_of_one_tconst():
    items = _items("cuchillo", n=6, tconsts=["tt1", "tt1", "tt1", "tt1", "tt2", "tt3"])
    assert "cuchillo" in _words(items, unit="film")  # 3 units
    items = _items("cuchillo", n=6, tconsts=["tt1", "tt1", "tt1", "tt1", "tt2", "tt2"])
    assert "cuchillo" not in _words(items, unit="film")
    assert "cuchillo" in _words(items)


def test_aka_title_in_other_language_dropped_for_its_own_film_only():
    from types import SimpleNamespace

    import polars as pl

    from ml.engine.review_words import build_film_context

    df = pl.DataFrame({"tconst": ["tt1", "tt2"], "title": ["Planet of the Apes", "Other"]})
    lookup = pl.DataFrame({"title_norm": ["el planeta de los simios"], "year": [1968], "tconst": ["tt1"],
                           "source": ["aka"]})
    cat = SimpleNamespace(df=df, data_dir=None, cast_by_tconst={}, lookup=lookup)
    film_text, _, _ = build_film_context(cat)
    flt = ReviewFilter("es", [], film_text)
    assert "simios" not in flt.tokens("tt1", "los simios")
    assert "simios" in flt.tokens("tt2", "los simios")
