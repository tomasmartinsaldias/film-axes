"""Recommendation lanes built from the viewer portrait (D-266): deterministic, no LLM.

Only the current stage, only firm facts: E5.choice facets, the watchlist close to them, firm crew (E11), and one lane
outside the profile. Never seen films, never a film in two lanes; rejected evidence ids are ignored.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

from contracts.schemas import EvidenceFact, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog
from ml.engine.retrato_picks import current_facets, facet_names, facet_scores, outside_rows, rank_rows, rare_genre

MIN_VOTES = 10_000  # popularity floor of every lane but the watchlist
LANE_SIZE = 12
MIN_LANE = 4  # a shorter lane is not shown
CREW_MIN_UNSEEN = 5
CREW_MAX_FRANCHISE_SHARE = 0.5  # above this, "their films" is really one saga


@dataclass
class Lane:
    id: str
    title: str
    why: str  # one short sentence, voseo
    tconsts: list[str]
    anchors: list[str] = field(default_factory=list)  # films of the history behind the lane


def build_lanes(cat: Catalog, evidence: ViewerEvidence, *, seen: Collection[str],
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

    def add(out: list[Lane], lane: Lane, minimum: int = MIN_LANE) -> None:
        lane.tconsts = [t for t in lane.tconsts if t not in taken][:LANE_SIZE]
        if len(lane.tconsts) >= minimum:
            taken.update(lane.tconsts)
            out.append(lane)

    choices = current_facets(evidence, rejected)
    scores = {f.id: facet_scores(cat, f) for f in choices}

    def top(score: np.ndarray, candidates: np.ndarray) -> list[str]:
        return [str(cat.df["tconst"][int(i)]) for i in rank_rows(score, candidates)[:LANE_SIZE]]

    # the watchlist lane claims its films first: it is the most specific one
    wl_lane: list[Lane] = []
    if scores:
        best = np.fmax.reduce(list(scores.values()))  # a film is as close as its closest facet
        add(wl_lane, Lane("retrato-watchlist", "De tu watchlist",
                          "Lo que ya anotaste y más se parece a lo que venís eligiendo.", top(best, rows(watchlist))))

    names = facet_names(evidence, portrait)
    facet_lanes: list[Lane] = []
    for f in choices:
        anchors = [x.tconst for x in f.films if x.tconst in cat.idx][:2]
        liked = " y ".join(title(t) for t in anchors)
        fallback = f"En la línea de {liked}" if anchors else "Lo que venís eligiendo"
        like = f" como {liked}" if anchors else ""
        add(facet_lanes, Lane(f"retrato-{f.id.split('.')[-1]}", names.get(f.id) or fallback,
                              f"Porque últimamente elegís bastante este tipo de cine{like}.",
                              top(scores[f.id], rows()), anchors=anchors))

    crew_lane: list[Lane] = []
    crew = [f for f in facts if f.id.startswith("E11.crew.") and f.values.get("tier") == "firm"
            and f.values.get("direction") == "above" and _current_crew(facts)
            and (f.values.get("top_franchise_share") or 0) < CREW_MAX_FRANCHISE_SHARE]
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
    genre = rare_genre(cat, stage_history)
    if genre:
        cand = outside_rows(cat, genre, taken)
        label = genre_label(genre)
        add(outside, Lane("retrato-fuera", f"Fuera de lo tuyo: {label}",
                          f"Casi no estás viendo el género {label}: estas tienen muy buena nota, por si querés salir.",
                          [str(cat.df["tconst"][int(i)]) for i in cand]))
    return facet_lanes + wl_lane + crew_lane + outside


def _current_crew(facts: list[EvidenceFact]) -> bool:
    summary = next((f for f in facts if f.id == "E11.summary"), None)
    return summary is None or summary.values.get("scope", "current_stage") == "current_stage"


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} y {names[-1]}"
