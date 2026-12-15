from collections import Counter
from datetime import date
from pathlib import Path

from contracts.schemas import HistoryItem
from ml.engine.review_words import (
    STOPWORDS,
    ReviewBackground,
    detect_language,
    distinctive_words,
    load_background,
    log_odds,
    quote,
    reviews_fingerprint,
    tokenize,
)
from ml.offline.build_review_background import build_background

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


def _item(
    idx: int,
    rating: float | None,
    review: str | None,
    liked: bool = False,
    watched_date: date | None = None,
) -> HistoryItem:
    return HistoryItem(tconst=f"tt{idx:07d}", rating=rating, watched_date=watched_date, review=review, liked=liked)


def test_tokenize_cleans_noise_and_preserves_enie():
    text = (
        "<blockquote>Una escena &amp; sueño de <i>otoño</i> y acción!</blockquote> "
        "Ver https://youtu.be/abc123 o www.youtube.com/watch?v=xyz "
        "<a href=\"https://letterboxd.com\"><strong>spoiler</strong></a>"
    )
    tokens = tokenize(text)
    assert "sueño" in tokens
    assert "otoño" in tokens
    assert "accion" in tokens
    for noise in ("blockquote", "youtu", "youtube", "https", "www", "href", "strong", "spoiler", "letterboxd", "una"):
        assert noise not in tokens


def test_detect_language():
    assert detect_language("La película tiene una mirada sobre la vida y el tiempo en la ciudad.") == "es"
    assert detect_language("The movie has a great sense of time and character in the city.") == "en"
    assert detect_language("cine arte") == "es"


def test_log_odds_ranks_overrepresented_first():
    target = Counter({"esperanza": 10, "escena": 4, "raro": 1})
    bg = Counter({"esperanza": 3, "escena": 50, "historia": 100})
    z = log_odds(target, bg, min_count=3)
    assert "raro" not in z
    ranked = sorted(z, key=lambda w: -z[w])
    assert ranked[0] == "esperanza"
    assert z["esperanza"] > z["escena"]


def test_distinctive_words_requires_five_target_reviews():
    bg = load_background(MOCKS_DIR)
    items = [_item(i, 5.0, "Una mirada con esperanza y poesía sobre el alma.") for i in range(4)]
    assert distinctive_words(items, bg) == []


def test_distinctive_words_author_style_correction():
    bg = load_background(MOCKS_DIR)
    loved = [
        _item(i, 5.0, "La película transmite esperanza, poesía y una mirada luminosa.")
        for i in range(6)
    ]
    # User uses "luminosa" as a tic in every single non-loved review too
    others = [
        _item(100 + i, 2.5, "La película resulta aburrida, lenta y luminosa en su ritmo.")
        for i in range(12)
    ]
    words = distinctive_words(loved + others, bg, k=10)
    assert "esperanza" in words
    assert "poesia" in words
    assert "luminosa" not in words


def test_distinctive_words_empty_other_tokens_does_not_wipe_results():
    bg = load_background(MOCKS_DIR)
    loved = [_item(i, 5.0, "La película transmite esperanza y poesía.") for i in range(6)]
    others = [_item(100 + i, 2.5, "ok 5/5") for i in range(12)]
    words = distinctive_words(loved + others, bg, k=10)
    assert "esperanza" in words


def test_distinctive_words_uses_80th_percentile_and_heart():
    bg = load_background(MOCKS_DIR)
    # 10 films rated 4.5 and 5 films rated 5.0 -> 80th percentile > 4.5, so 4.5 is NOT loved unless hearted
    items = [_item(i, 4.5, "La película tiene montaje rápido.") for i in range(10)]
    items += [_item(20 + i, 5.0, "La película tiene esperanza y poesía.") for i in range(4)]
    assert distinctive_words(items, bg) == []

    # Hearting one 4.5 review brings target count to 5
    items[0] = _item(0, 4.5, "La película tiene esperanza y poesía.", liked=True)
    words = distinctive_words(items, bg, k=10)
    assert "esperanza" in words


def test_quote_centers_trims_and_lists_present_words():
    long_review = (
        "Al principio la historia parece convencional y bastante predecible en su planteo inicial "
        "pero luego de la primera mitad aparece una mirada poética que transforma por completo "
        "el sentido de cada escena y deja una sensación de esperanza duradera en el espectador "
        "hasta el último plano de la película."
    )
    frag, present = quote(long_review, ["esperanza", "mirada", "ausente"], max_chars=120)
    assert len(frag) <= 120
    assert frag.startswith("…")
    assert frag.endswith("…")
    assert "mirada" in frag.lower()
    assert "mirada" in present
    assert "ausente" not in present

    fallback, present_none = quote(long_review, ["inexistente"], max_chars=80)
    assert len(fallback) <= 80
    assert fallback.startswith("Al principio")
    assert fallback.endswith("…")
    assert present_none == []


def test_load_background_missing_returns_empty(tmp_path):
    empty = load_background(tmp_path)
    assert not empty
    assert empty.counts("es") == Counter()
    bg = load_background(MOCKS_DIR)
    assert bg
    assert bg.counts("es")["cine"] > 0


def test_build_background_filters_min_df(tmp_path):
    critic_dir = tmp_path / "critics" / "test_critic"
    critic_dir.mkdir(parents=True)
    (critic_dir / "reviews.csv").write_text(
        "Date,Name,Year,Letterboxd URI,Rating,Review\n"
        "2024-01-01,Film A,2024,https://example.com/a,4.0,Great cinema with luminous framing and unique pacing.\n"
        "2024-01-02,Film B,2024,https://example.com/b,4.0,Luminous cinema with strong dialogue.\n",
        encoding="utf-8",
    )
    payload = build_background(tmp_path / "critics", exports_dir=None, cat=None, min_df=2)
    critics = payload["sources"]["critics"]
    assert critics["docs"] == {"es": 0, "en": 2}
    assert critics["lang"]["en"]["cinema"] == 2
    assert critics["lang"]["en"]["luminous"] == 2
    assert "framing" not in critics["lang"]["en"]


def test_reviews_fingerprint_is_stable_and_order_independent():
    r1 = ["  Una película luminosa. ", None, "", "Otra mirada poética."]
    r2 = ["Otra mirada poética.", "Una película luminosa."]
    r3 = ["Una película diferente.", "Otra mirada poética."]
    assert reviews_fingerprint(r1) == reviews_fingerprint(r2)
    assert reviews_fingerprint(r1) != reviews_fingerprint(r3)


def test_static_stopwords_loaded():
    for w in ("aunque", "because", "alla", "aca", "hacerlo", "modo", "vemos", "salio", "notar", "know", "mismas", "mismos", "querido"):
        assert w in STOPWORDS
    assert tokenize("Aunque vemos alla el modo de hacerlo, know?") == []


def test_distinctive_words_excludes_author_from_background():
    items = [
        _item(i, 5.0, "La película tiene albedrío, mirada e historia.")
        for i in range(6)
    ]
    author_fp = reviews_fingerprint(h.review for h in items)
    bg = ReviewBackground(
        sources={
            author_fp: {
                "lang": {"es": {"albedrio": 100, "mirada": 2, "historia": 2}, "en": {}},
                "docs": {"es": 100, "en": 0},
            },
            "other_source": {
                "lang": {"es": {"albedrio": 1, "mirada": 5, "historia": 50}, "en": {}},
                "docs": {"es": 100, "en": 0},
            },
        }
    )
    # With author excluded, "albedrio" is rare in other_source -> stands out
    words_excluded = distinctive_words(items, bg, k=5)
    assert "albedrio" in words_excluded

    # If the same counts lived under a different fingerprint (not excluded), "albedrio" has z < 0
    bg_not_excluded = ReviewBackground(
        sources={
            "not_the_author": bg.sources[author_fp],
            "other_source": bg.sources["other_source"],
        }
    )
    words_included = distinctive_words(items, bg_not_excluded, k=5)
    assert "albedrio" not in words_included


def test_distinctive_words_recency_window_and_fallback():
    bg = load_background(MOCKS_DIR)
    # 15 recent loved reviews (within 36 months of 2026-06-01) + 6 old loved reviews (> 36 months)
    recent = [
        _item(i, 5.0, "La película transmite esperanza y una mirada luminosa.", watched_date=date(2025, 1, 1))
        for i in range(15)
    ]
    old = [
        _item(50 + i, 5.0, "La película tiene nostalgia y melancolía profunda.", watched_date=date(2020, 1, 1))
        for i in range(6)
    ]
    # Latest diary entry sets the 36-month anchor
    anchor = [_item(99, 3.0, "La película estuvo correcta.", watched_date=date(2026, 6, 1))]

    words_recent = distinctive_words(recent + old + anchor, bg, k=10)
    assert "esperanza" in words_recent
    assert "melancolia" not in words_recent

    # With < 15 recent loved reviews (10 recent + 6 old), fallback uses all loved reviews
    words_fallback = distinctive_words(recent[:10] + old + anchor, bg, k=10)
    assert "melancolia" in words_fallback
    assert "esperanza" in words_fallback
