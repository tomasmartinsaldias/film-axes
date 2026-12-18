"""Recommendation lanes built from the viewer portrait (D-266): deterministic, no LLM.

Only the current stage, only firm facts: E5.choice facets, the watchlist close to them, firm crew (E11), and one lane
outside the profile. Never seen films, never a film in two lanes; rejected evidence ids are ignored.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from contracts.schemas import EvidenceFact, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog
from ml.engine.thematic import ThematicIndex, tag_category, thematic_search

MIN_VOTES = 10_000  # popularity floor of every lane but the watchlist
OUTSIDE_MIN_VOTES = 25_000
LANE_SIZE = 12
MIN_LANE = 4  # a shorter lane is not shown
CREW_MIN_UNSEEN = 5
MAX_FACETS = 3
TAGS_PER_FACET = 5
OUTSIDE_MIN_CATALOG_SHARE = 0.05


@dataclass
class Lane:
    id: str
    title: str
    why: str  # one short sentence, voseo
    tconsts: list[str]
    tags: list[str] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)  # films of the history behind the lane


def build_lanes(cat: Catalog, ix: ThematicIndex, evidence: ViewerEvidence, *, seen: Collection[str],
                watchlist: Collection[str] = (), portrait: ViewerPortrait | None = None,
                rejected: Collection[str] = (), stage_history: Collection[str] = (),
                genre_label=lambda g: g) -> list[Lane]:
    """Lanes in display order. `stage_history`: films watched in the current stage (for the outside-the-profile lane)."""
    facts = [f for f in evidence.facts if f.id not in set(rejected)]
    taken = {str(t) for t in seen}
    votes = cat.df["num_votes"].fill_null(0).to_numpy()
    title = lambda t: str(cat.df["title"][cat.idx[t]])  # noqa: E731

    def rows(tconsts=None, floor: int = MIN_VOTES) -> np.ndarray:
        if tconsts is not None:
            return np.array([cat.idx[t] for t in dict.fromkeys(tconsts) if t in cat.idx and t not in taken], dtype=np.int64)
        free = ~cat.df["tconst"].is_in(list(taken)).to_numpy()
        return np.flatnonzero(free & (votes >= floor))

    def search(tags: list[str], candidates: np.ndarray) -> list[str]:
        if not tags or not len(candidates):
            return []
        res = thematic_search(cat, ix, candidates=candidates, soft_tags=tags, limit=LANE_SIZE)
        return [r["tconst"] for r in res["results"]]

    def add(out: list[Lane], lane: Lane, minimum: int = MIN_LANE) -> None:
        lane.tconsts = [t for t in lane.tconsts if t not in taken][:LANE_SIZE]
        if len(lane.tconsts) >= minimum:
            taken.update(lane.tconsts)
            out.append(lane)

    choices = sorted((f for f in facts if f.id.startswith("E5.choice.c") and _current(f)),
                     key=lambda f: -abs(f.values.get("d") or 0))[:MAX_FACETS]
    facet_tags = {f.id: [t for t in f.values.get("terms_toward", []) if tag_category(ix, t, cat) == "theme"][:TAGS_PER_FACET]
                  for f in choices}

    # the watchlist lane claims its films first: it is the most specific one
    wl_lane: list[Lane] = []
    union = list(dict.fromkeys(t for tags in facet_tags.values() for t in tags))
    add(wl_lane, Lane("retrato-watchlist", "De tu watchlist", "Lo que ya anotaste y más se parece a lo que venís eligiendo.",
                      search(union, rows(watchlist)), tags=union[:4]))

    names = {i.evidence_ids[0]: i.name for i in (portrait.choices if portrait and portrait.source == "llm" else [])
             if i.evidence_ids and not i.tentative}
    facet_lanes: list[Lane] = []
    for f in choices:
        tags = facet_tags[f.id]
        anchors = [x.tconst for x in f.films if x.tconst in cat.idx][:2]
        like = f" como {' y '.join(title(t) for t in anchors)}" if anchors else ""
        add(facet_lanes, Lane(f"retrato-{f.id.split('.')[-1]}", names.get(f.id) or f"Elegís ver: {', '.join(tags[:3])}",
                              f"Porque últimamente elegís bastante este tipo de cine{like}.",
                              search(tags, rows()), tags=tags[:4], anchors=anchors))

    crew_lane: list[Lane] = []
    crew = [f for f in facts if f.id.startswith("E11.crew.") and f.values.get("tier") == "firm"
            and f.values.get("direction") == "above" and _current_crew(facts)]
    if crew and cat.credits:
        cols = {role: np.flatnonzero(np.isin(cat.credit_people[role], [f.values["person_id"] for f in crew]))
                for role in cat.credits}
        hit = np.zeros(cat.df.height, dtype=bool)
        for role, m in cat.credits.items():
            if len(cols[role]):
                hit |= np.asarray(m[:, cols[role]].sum(axis=1)).ravel() > 0
        cand = [i for i in rows() if hit[i]]
        if len(cand) >= CREW_MIN_UNSEEN:
            rating = cat.df["average_rating"].fill_null(0).to_numpy()
            cand.sort(key=lambda i: (-rating[i], -votes[i]))
            who = [str(f.values.get("name") or f.values["person_id"]) for f in crew[:3]]
            add(crew_lane, Lane("retrato-equipo", f"Con {_join(who)}",
                                f"Puntuás por encima de tu promedio lo que hace{'n' if len(who) > 1 else ''} {_join(who)}.",
                                [str(cat.df["tconst"][int(i)]) for i in cand],
                                anchors=list(dict.fromkeys(x.tconst for f in crew for x in f.films if x.tconst in cat.idx))[:2]))

    outside: list[Lane] = []
    genre = _rare_genre(cat, stage_history, votes)
    if genre:
        genres = cat.df["genres"].to_list()
        cand = [i for i in rows(floor=OUTSIDE_MIN_VOTES) if genre in (genres[i] or [])]
        rating = cat.df["average_rating"].fill_null(0).to_numpy()
        cand.sort(key=lambda i: (-rating[i], -votes[i]))
        label = genre_label(genre)
        add(outside, Lane("retrato-fuera", f"Fuera de lo tuyo: {label}",
                          f"Casi no estás viendo el género {label}: estas tienen muy buena nota, por si querés salir.",
                          [str(cat.df["tconst"][int(i)]) for i in cand]))
    return facet_lanes + wl_lane + crew_lane + outside


def _current(f: EvidenceFact) -> bool:
    """A choice facet computed on the whole history mixes in the previous stage."""
    return f.values.get("scope", "current_stage") == "current_stage"


def _current_crew(facts: list[EvidenceFact]) -> bool:
    summary = next((f for f in facts if f.id == "E11.summary"), None)
    return summary is None or summary.values.get("scope", "current_stage") == "current_stage"


def _rare_genre(cat: Catalog, stage_history: Collection[str], votes: np.ndarray) -> str | None:
    """The common genre (>= 5 % of popular films) the viewer watches least compared with the catalog."""
    mine = [cat.idx[t] for t in stage_history if t in cat.idx]
    if not mine or "genres" not in cat.df.columns:
        return None

    def shares(ix_rows) -> dict[str, float]:
        col = cat.df["genres"].gather(pl.Series(ix_rows, dtype=pl.UInt32))
        counts: dict[str, int] = {}
        for gs in col.to_list():
            for g in gs or []:
                counts[g] = counts.get(g, 0) + 1
        return {g: c / len(ix_rows) for g, c in counts.items()}

    popular = np.flatnonzero(votes >= OUTSIDE_MIN_VOTES)
    if not len(popular):
        return None
    base, user = shares(popular), shares(np.array(mine))
    common = [g for g, s in base.items() if s >= OUTSIDE_MIN_CATALOG_SHARE]
    return min(common, key=lambda g: (user.get(g, 0.0) / base[g], g), default=None)


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} y {names[-1]}"
