"""History view for the Retrato screen (D-262): a yearly timeline and the portrait before / since the accepted cut.

Each epoch is computed with the same functions as the current evidence, over a history that holds only the films
whose diary date falls inside its window, so nothing outside it can leak in (several facts fall back to the whole
history when the current stage is small). The cut is detected once, over the full history.

Known limit: HistoryItem keeps one date per film, so a film rewatched after the cut counts only there.
"""

from collections import defaultdict
from datetime import date

import numpy as np
import polars as pl

from contracts.schemas import (EpochChange, EpochStats, EvidenceFact, HistoryEpoch, HistoryFilm, HistoryItem,
                               TimelineYear, ViewerEvidence, ViewerHistoryView, ViewerPortrait)
from ml.engine import review_words
from ml.engine.catalog import Catalog
from ml.engine.film_extras import load_extras
from ml.engine.viewer_evidence import base
from ml.engine.viewer_evidence.choice import choice_facts
from ml.engine.viewer_evidence.crew import crew_facts
from ml.engine.viewer_evidence.pipeline import build_viewer_evidence, words_facts
from ml.engine.viewer_evidence.taste import taste_facts
from ml.engine.viewer_portrait import template_portrait

TIMELINE_FILMS = 6
SECTIONS = ("facets", "repels", "choices", "blind_spots")
# Items that are always there whatever the person likes (their films change, their name does not say anything)
_GENERIC = ("E3.", "E6.", "E7.", "E9.", "E5.taste.summary", "E8.rewatches")
_KIND_OF = {"E5.taste.": "taste", "E5.choice.": "choice", "E11.": "crew"}


def _records(history: list[HistoryItem], cat: Catalog) -> list[dict]:
    return [{"tconst": h.tconst, "rating": h.rating, "date": h.watched_date, "review": h.review, "liked": h.liked,
             "rewatch": h.rewatch, "row": cat.idx.get(h.tconst)} for h in history]


def _release_year(cat: Catalog, row: int | None) -> int | None:
    if row is None or "year" not in cat.df.columns or (y := cat.df["year"][row]) is None:
        return None
    return int(y)


def _timeline(history: list[HistoryItem], cat: Catalog) -> list[TimelineYear]:
    by_year: dict[int, list[dict]] = defaultdict(list)
    for r in _records(history, cat):
        if r["date"]:
            by_year[r["date"].year].append(r)
    out = []
    for year, recs in sorted(by_year.items())[-200:]:
        c = base._calibration(recs)
        released = [y for r in recs if (y := _release_year(cat, r["row"])) is not None]
        best = sorted((r for r in recs if r["row"] is not None),
                      key=lambda r: (-(r["rating"] or 0), *base._rank_key(r), r["tconst"]))
        out.append(TimelineYear(
            year=year, n=len(recs), n_rated=c["n_rated"], mean_rating=c["mean"], share_liked=c["share_liked"],
            median_release_year=float(np.median(released)) if released else None,
            share_pre_1980=base._r(np.mean([y < 1980 for y in released])) if released else None,
            films=[r["tconst"] for r in best[:TIMELINE_FILMS]]))
    return out


def _window_facts(window: list[HistoryItem], cat: Catalog, extras: pl.DataFrame, background, seed: int,
                  n_boot: int) -> list[EvidenceFact]:
    """E1, E3, E4, E5, E7, E8, E9, E11 over one window, taken as a single stage."""
    start = min(h.watched_date for h in window)
    facts = base.build_evidence(window, [], cat, cut=start, extras=extras, seed=seed, n_boot=n_boot).facts
    return [*facts,
            *words_facts(window, cat, background),
            *crew_facts(window, cat, stage_start=start, extras=extras, seed=seed),
            *taste_facts(window, cat, stage_start=start, extras=extras, seed=seed, n_boot=min(n_boot, 500)),
            *choice_facts(window, cat, stage_start=start, extras=extras, seed=seed, n_boot=n_boot)]


def _current_facts(evidence: ViewerEvidence, window: list[HistoryItem], cat: Catalog, extras: pl.DataFrame,
                   background) -> tuple[list[EvidenceFact], set[str]]:
    """The current stage as the evidence already computed it, so the two never disagree. E8 and E9 read the whole
    history there, so they are recomputed on the window; a fact that fell back to the whole history is dropped."""
    scope_of = {f.id: f.values.get("scope") for f in evidence.facts}
    outside = {kind for fid, kind in (("E5.taste.summary", "taste"), ("E5.choice.summary", "choice"),
                                      ("E11.summary", "crew")) if scope_of.get(fid) not in (None, "current_stage")}
    keep = []
    for f in evidence.facts:
        if f.id.startswith(("E8.", "E9.", "E10.", "E2.", "E4.drift.")) or f.id in ("E1.calibration.previous",
                                                                                "E1.calibration.shift"):
            continue
        kind = "taste" if f.kind == "surprise" else next((k for p, k in _KIND_OF.items() if f.id.startswith(p)), None)
        if kind not in outside:
            keep.append(f)
    bursts = base._e8(_records(window, cat), cat, extras, min(h.watched_date for h in window))
    return [*keep, *bursts, *words_facts(window, cat, background)], outside


def _not_enough(facts: list[EvidenceFact]) -> set[str]:
    out = set()
    for f in facts:
        if f.id == "E5.taste.insufficient":
            out.add("taste")
        elif f.id == "E5.choice.insufficient":
            out.add("choice")
        elif f.id == "E9.insufficient":
            out.add("words")
        elif f.id == "E11.insufficient" and f.values.get("reason") == "too_few_films":
            out.add("crew")  # a failed predictive gate is a result, not a lack of data
    return out


def _stats(window: list[HistoryItem], facts: list[EvidenceFact], cat: Catalog, franchise: np.ndarray | None) -> EpochStats:
    recs = _records(window, cat)
    c = base._calibration(recs)
    rows = base._stage_rows(recs)
    agreement = next((f.values.get("spearman") for f in facts if f.id == "E7.agreement"), None)
    return EpochStats(n=len(recs), n_rated=c["n_rated"], mean_rating=c["mean"], share_liked=c["share_liked"],
                      franchise_share=base._r(franchise[rows].mean()) if franchise is not None and len(rows) else None,
                      imdb_spearman=agreement)


def _change_key(name: str) -> str:
    return name.replace("Veías", "Ves")  # choice names start with the verb, which changes with the tense


def _changes(before: ViewerPortrait, since: ViewerPortrait, skip: set[str]) -> list[EpochChange]:
    """What appeared, disappeared or stayed, per section. An analysis without enough data on either side is not
    compared: its absence there says nothing about a change."""
    def named(p: ViewerPortrait, section: str) -> dict[str, str]:
        out = {}
        for i in getattr(p, section):
            eid = i.evidence_ids[0] if i.evidence_ids else ""
            kind = next((k for pre, k in _KIND_OF.items() if eid.startswith(pre)), None)
            if not eid.startswith(_GENERIC) and kind not in skip:
                out[_change_key(i.name)] = i.name
        return out

    out = []
    words = () if "words" in skip else ("vocabulary",)
    for section in (*SECTIONS, *words):
        if section == "vocabulary":
            a, b = {w: w for w in before.vocabulary}, {w: w for w in since.vocabulary}
        else:
            a, b = named(before, section), named(since, section)
        if a or b:
            out.append(EpochChange(section=section, appeared=[b[k] for k in b if k not in a],
                                   gone=[a[k] for k in a if k not in b], kept=[b[k] for k in b if k in a]))
    return out


MAX_VIEW_FILMS = 3000  # ViewerHistoryView.films max_length
_SCREEN_FACTS = ("E2.", "E6.", "E7.", "E8.", "E10.")


def _evidence_tconsts(evidence: ViewerEvidence) -> list[str]:
    """Film ids in the current evidence the screen reads: the facts' films and any tconst inside their values."""
    out: list[str] = []

    def walk(x) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, str) and x.startswith("tt"):
            out.append(x)

    for f in evidence.facts:
        if f.id.startswith(_SCREEN_FACTS):
            out.extend(x.tconst for x in f.films)
            walk(f.values)
    return out


def build_history_view(history: list[HistoryItem], cat: Catalog, *, extras: pl.DataFrame | None = None,
                       review_background: "review_words.ReviewBackground | None" = None,
                       evidence: ViewerEvidence | None = None, seed: int = 0, n_boot: int = 1000) -> ViewerHistoryView:
    """Timeline, epochs and changes. Pass the `evidence` already built for this history (same seed) to reuse the
    current stage and its cut; without it, it is built here."""
    if extras is None:
        extras = load_extras(cat.data_dir) if cat.data_dir else pl.DataFrame(schema={"tconst": pl.Utf8, "collection": pl.Utf8})
    if evidence is None:
        evidence = build_viewer_evidence(history, [], cat, extras=extras, review_background=review_background,
                                         seed=seed, n_boot=n_boot)
    dated = [h for h in history if h.watched_date]
    timeline = _timeline(history, cat)
    cut: date | None = evidence.cut_date
    before = [h for h in dated if cut and h.watched_date < cut]
    since = [h for h in dated if cut and h.watched_date >= cut]

    epochs: list[HistoryEpoch] = []
    changes: list[EpochChange] = []
    if before and since:
        franchise = base._catalog_features(cat, extras)["franchise"]
        cur_facts, outside = _current_facts(evidence, since, cat, extras, review_background)
        prev_facts = _window_facts(before, cat, extras, review_background, seed, n_boot)
        for key, window, facts, missing in (("before", before, prev_facts, set()), ("since", since, cur_facts, outside)):
            portrait = template_portrait(ViewerEvidence(n_history=len(window), facts=facts[:120]), cat, past=key == "before")
            epochs.append(HistoryEpoch(
                key=key, start=min(h.watched_date for h in window), end=max(h.watched_date for h in window),
                stats=_stats(window, facts, cat, franchise), portrait=portrait,
                not_enough_data=sorted(missing | _not_enough(facts))))
        skip = {k for e in epochs for k in e.not_enough_data}
        changes = _changes(epochs[0].portrait, epochs[1].portrait, skip)

    used = [t for y in timeline for t in y.films]
    for e in epochs:
        p = e.portrait
        for items in (p.facets, p.repels, p.choices, p.blind_spots):
            used += [t for i in items for t in i.films]
    used += _evidence_tconsts(evidence)  # the Retrato screen also draws these facts and needs their titles
    films = {t: HistoryFilm(title=str(cat.df["title"][cat.idx[t]])[:300], year=_release_year(cat, cat.idx[t]))
             for t in [t for t in dict.fromkeys(used) if t in cat.idx and "title" in cat.df.columns][:MAX_VIEW_FILMS]}
    return ViewerHistoryView(cut_date=cut if epochs else None, n_dated=len(dated), n_undated=len(history) - len(dated),
                             timeline=timeline, epochs=epochs, changes=changes, films=films)
