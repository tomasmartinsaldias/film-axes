"""Evidence package with the stage cut detected from the history itself (E2 wired into E0)."""

from datetime import date

import polars as pl

from contracts.schemas import HistoryItem, ViewerEvidence, WatchlistItem
from ml.engine.catalog import Catalog
from ml.engine.viewer_evidence.base import build_evidence, history_as_of
from ml.engine.viewer_evidence.choice import choice_facts
from ml.engine.viewer_evidence.cut import cut_fact, detect_cut
from ml.engine.viewer_evidence.taste import taste_facts


def build_viewer_evidence(history: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog, *,
                          as_of: date | None = None, extras: pl.DataFrame | None = None,
                          seed: int = 0, n_boot: int = 1000) -> ViewerEvidence:
    past = history_as_of(history, as_of)  # detect_cut never sees diary dates after as_of
    result = detect_cut(past, cat, seed=seed)
    ev = build_evidence(history, watchlist, cat, cut=result.cut_date if result.accepted else None,
                        as_of=as_of, extras=extras, seed=seed, n_boot=n_boot)
    start = ev.facts[0].values.get("stage_start")  # same stage as the descriptive facts (cut or 18-month fallback)
    stage = date.fromisoformat(start) if start else None
    taste = taste_facts(past, cat, stage_start=stage, extras=extras, seed=seed, n_boot=min(n_boot, 500))
    choice = choice_facts(past, cat, stage_start=stage, extras=extras, seed=seed, n_boot=n_boot)
    facts = [ev.facts[0], cut_fact(result, past), *ev.facts[1:], *taste, *choice]
    return ev.model_copy(update={"facts": facts[:120]})
