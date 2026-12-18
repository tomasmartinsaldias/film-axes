"""Evidence package with the stage cut detected from the history itself (E2 wired into E0)."""

import weakref
from datetime import date

import polars as pl

from contracts.schemas import EvidenceFact, EvidenceFilm, HistoryItem, ViewerEvidence, WatchlistItem
from ml.engine import review_words
from ml.engine.catalog import Catalog
from ml.engine.viewer_evidence.base import build_evidence, history_as_of
from ml.engine.viewer_evidence.choice import choice_facts
from ml.engine.viewer_evidence.crew import crew_facts
from ml.engine.viewer_evidence.cut import cut_fact, detect_cut
from ml.engine.viewer_evidence.taste import taste_facts
from ml.engine.viewer_evidence.watchlist import watchlist_type_facts


_CONTEXT_CACHE: dict[int, tuple[weakref.ref, tuple]] = {}


def _film_context(cat: Catalog) -> tuple:
    """build_film_context scans the whole catalog (~36k films): once per catalog object."""
    hit = _CONTEXT_CACHE.get(id(cat))
    if hit is not None and hit[0]() is cat:
        return hit[1]
    out = review_words.build_film_context(cat)
    _CONTEXT_CACHE[id(cat)] = (weakref.ref(cat, lambda _r, k=id(cat): _CONTEXT_CACHE.pop(k, None)), out)
    return out


def words_facts(past: list[HistoryItem], cat: Catalog, background: "review_words.ReviewBackground | None") -> list[EvidenceFact]:
    """E9 (D-247): distinctive words of the viewer's loved reviews, unit = film."""
    if background is None:
        background = review_words.load_background(cat.data_dir) if cat.data_dir else review_words.ReviewBackground()
    if not background:
        return [EvidenceFact(id="E9.insufficient", kind="words", values={"reason": "no_review_background"})]
    film_text, proper_names, collection = _film_context(cat)
    voice = review_words.review_voice(past, background, unit="film", film_text=film_text,
                                      proper_names=proper_names, collection=collection)
    if voice is None:
        return [EvidenceFact(id="E9.insufficient", kind="words", values={"reason": "too_few_loved_reviews"})]
    by_tconst = {h.tconst: h for h in past}
    films = [EvidenceFilm(tconst=q.tconst, rating=by_tconst[q.tconst].rating if q.tconst in by_tconst else None,
                          watched_date=by_tconst[q.tconst].watched_date if q.tconst in by_tconst else None, quote=q.text)
             for q in voice.quotes]
    values = {"words": voice.words, "unit": "film", "quotes": [{"tconst": q.tconst, "words": q.words} for q in voice.quotes]}  # text lives in films[].quote
    return [EvidenceFact(id="E9.words", kind="words", values=values, n=len(voice.words), films=films)]


def build_viewer_evidence(history: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog, *,
                          as_of: date | None = None, extras: pl.DataFrame | None = None,
                          seed: int = 0, n_boot: int = 1000,
                          review_background: "review_words.ReviewBackground | None" = None) -> ViewerEvidence:
    past = history_as_of(history, as_of)  # detect_cut never sees diary dates after as_of
    result = detect_cut(past, cat, seed=seed)
    ev = build_evidence(history, watchlist, cat, cut=result.cut_date if result.accepted else None,
                        as_of=as_of, extras=extras, seed=seed, n_boot=n_boot)
    start = ev.facts[0].values.get("stage_start")  # same stage as the descriptive facts (cut or 18-month fallback)
    stage = date.fromisoformat(start) if start else None
    taste = taste_facts(past, cat, stage_start=stage, extras=extras, seed=seed, n_boot=min(n_boot, 500))
    choice = choice_facts(past, cat, stage_start=stage, extras=extras, seed=seed, n_boot=n_boot)
    words = words_facts(past, cat, review_background)  # before taste/choice so the 120 cap never drops it
    crew = crew_facts(past, cat, stage_start=stage, extras=extras, seed=seed)  # E11 (D-250), before taste/choice like E9
    ref = as_of or max((h.watched_date for h in past if h.watched_date), default=None)  # same anchor as E0/E10 in build_evidence
    wl_items = [w for w in watchlist if w.added is not None and w.added <= as_of] if as_of else watchlist
    wl_type = watchlist_type_facts(wl_items, cat, ref=ref, seed=seed)  # E10.type (D-257), before taste/choice like E9/E11
    facts = [ev.facts[0], cut_fact(result, past), *ev.facts[1:], *words, *crew, *wl_type, *taste, *choice]
    return ev.model_copy(update={"facts": facts[:120]})
