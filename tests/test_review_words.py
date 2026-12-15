from collections import Counter
from pathlib import Path

from contracts.schemas import HistoryItem
from ml.engine.review_words import (
    detect_language,
    distinctive_words,
    load_background,
    log_odds,
    quote,
    tokenize,
)
from ml.offline.build_review_background import build_background

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


def _item(idx: int, rating: float | None, review: str | None, liked: bool = False) -> HistoryItem:
    return HistoryItem(tconst=f"tt{idx:07d}", rating=rating, watched_date=None, review=review, liked=liked)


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
    assert load_background(tmp_path) == {}
    assert load_background(MOCKS_DIR)["es"]["cine"] > 0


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
    assert payload["docs"] == {"es": 0, "en": 2}
    assert payload["en"]["cinema"] == 2
    assert payload["en"]["luminous"] == 2
    assert "framing" not in payload["en"]
