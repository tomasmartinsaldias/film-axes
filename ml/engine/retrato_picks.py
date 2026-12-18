"""Deterministic picks from the viewer's current-stage choice facets (D-263, D-266).

A facet is a genome PCA component (E5.choice); films are scored by their likeness to the viewer's films behind it, not
by adding up its near-duplicate top tags. The agent never sees those tags: it gets films and a Spanish facet name.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Collection

import numpy as np
import polars as pl

from contracts.schemas import EvidenceFact, ViewerEvidence, ViewerPortrait
from ml.engine.catalog import Catalog
from ml.engine.viewer_evidence.taste import _components

MIN_VOTES = 10_000
OUTSIDE_MIN_VOTES = 25_000
MAX_FACETS = 3
CENTROID_FILMS = 6  # what slim evidence keeps, so lanes and the agent score alike
OUTSIDE_MIN_CATALOG_SHARE = 0.05
PICKS_PER_FACET = 2
PICKS_OUTSIDE = 2
OUTSIDE_FACT_ID = "E0.outside"  # written at onboarding, when the whole current stage is at hand
TAG_KEYS = frozenset({"terms_toward", "terms_away", "tags_positive", "tags_negative", "top_tags", "tags", "positive_tags",
                      "negative_tags", "terms", "shift_svd"})


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))


def fact_tags(fact: EvidenceFact) -> list[str]:
    out: list[str] = []
    for key in TAG_KEYS:
        raw = fact.values.get(key)
        if isinstance(raw, list):
            out.extend(str(x.get("tag") if isinstance(x, dict) else x) for x in raw if x)
    return out


def safe_name(name: str, fact: EvidenceFact | None) -> str | None:
    """`name` if it is a readable facet name; None if it is built from the fact's genome tags (template names)."""
    if fact is None or not fact_tags(fact):
        return name
    low = _fold(name)
    if low.startswith(("ves mas", "veias mas", "agregas mas")) or any(_fold(t) in low for t in fact_tags(fact)):
        return None
    return name


def facet_names(evidence: ViewerEvidence, portrait: ViewerPortrait | None) -> dict[str, str]:
    """fact id -> Spanish name the LLM gave to that facet; template names are tag lists and are left out."""
    if portrait is None or portrait.source != "llm":
        return {}
    facts = {f.id: f for f in evidence.facts}
    out: dict[str, str] = {}
    for item in (*portrait.choices, *portrait.facets, *portrait.repels):
        fid = item.evidence_ids[0] if item.evidence_ids else ""
        if fid.startswith(("E5.", "E10.type.")) and not item.tentative and (name := safe_name(item.name, facts.get(fid))):
            out.setdefault(fid, name)
    return out


def current_facets(evidence: ViewerEvidence, rejected: Collection[str] = ()) -> list[EvidenceFact]:
    """Choice facets of the current stage, strongest first (one computed on the whole history mixes in the old stage)."""
    no = set(rejected)
    facets = [f for f in evidence.facts if f.id.startswith("E5.choice.c") and f.id not in no
              and f.values.get("scope", "current_stage") == "current_stage" and f.values.get("component") is not None]
    return sorted(facets, key=lambda f: -abs(f.values.get("d") or 0))[:MAX_FACETS]


def facet_scores(cat: Catalog, fact: EvidenceFact) -> np.ndarray:
    """(N,) cosine, in component space, to the centroid of the viewer's films behind the facet.

    Only films on the chosen side of the facet's component score; NaN elsewhere (or without genome). A raw projection
    rewards magnitude and the component alone need not look like the films that gave the facet its name.
    """
    out = np.full(cat.df.height, np.nan)
    comp = _components(cat, fact.values.get("space", "genome"))
    if comp is None:
        return out
    scores = comp["scores"].astype(np.float64)
    norm = np.linalg.norm(scores, axis=1)
    unit = scores / np.where(norm > 1e-12, norm, 1.0)[:, None]
    base = [cat.idx[x.tconst] for x in fact.films[:CENTROID_FILMS] if x.tconst in cat.idx]
    base = [i for i in base if np.isfinite(unit[i]).all()]
    if not base:
        return out
    centre = unit[base].mean(0)
    cos = unit @ (centre / max(float(np.linalg.norm(centre)), 1e-12))
    sign = 1.0 if (fact.values.get("d") or 0) > 0 else -1.0
    side = sign * scores[:, int(fact.values["component"])] > 0
    out[side] = cos[side]
    return out


def rank_rows(scores: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Rows with a score on the chosen side of the axis, best first."""
    rows = np.asarray(rows, dtype=np.int64)
    rows = rows[np.nan_to_num(scores[rows], nan=-np.inf) > 0]
    return rows[np.argsort(-scores[rows], kind="stable")]


def votes_of(cat: Catalog) -> np.ndarray:
    return cat.df["num_votes"].fill_null(0).to_numpy()


def free_rows(cat: Catalog, taken: Collection[str], floor: int) -> np.ndarray:
    free = ~cat.df["tconst"].is_in([str(t) for t in taken]).to_numpy()
    return np.flatnonzero(free & (votes_of(cat) >= floor))


def rare_genre(cat: Catalog, stage_history: Collection[str]) -> str | None:
    """The common genre (>= 5 % of popular films) the viewer watches least compared with the catalog."""
    mine = [cat.idx[t] for t in stage_history if t in cat.idx]
    if not mine or "genres" not in cat.df.columns:
        return None
    genres = cat.df["genres"].to_list()

    def shares(rows) -> dict[str, float]:
        counts: dict[str, int] = {}
        for i in rows:
            for g in genres[int(i)] or []:
                counts[g] = counts.get(g, 0) + 1
        return {g: c / len(rows) for g, c in counts.items()}

    popular = np.flatnonzero(votes_of(cat) >= OUTSIDE_MIN_VOTES)
    if not len(popular):
        return None
    base, user = shares(popular), shares(mine)
    common = [g for g, s in base.items() if s >= OUTSIDE_MIN_CATALOG_SHARE]
    return min(common, key=lambda g: (user.get(g, 0.0) / base[g], g), default=None)


def outside_rows(cat: Catalog, genre: str, taken: Collection[str]) -> list[int]:
    """Best rated popular films of a genre the viewer rarely watches."""
    genres = cat.df["genres"].to_list()
    votes = votes_of(cat)
    rating = cat.df["average_rating"].cast(pl.Float64).fill_null(0).to_numpy()
    rows = [int(i) for i in free_rows(cat, taken, OUTSIDE_MIN_VOTES) if genre in (genres[int(i)] or [])]
    return sorted(rows, key=lambda i: (-rating[i], -votes[i]))


def profile_picks(cat: Catalog, evidence: ViewerEvidence, portrait: ViewerPortrait | None, *, seen: Collection[str] = (),
                  allowed: Collection[str] | None = None, rejected: Collection[str] = ()) -> list[tuple[str, str]]:
    """(tconst, trait) for an open request: a few per current facet plus something outside the profile.

    `allowed` applies the request's non-thematic filters (year, runtime, language, provider)."""
    taken = {str(t) for t in seen}
    ok = None if allowed is None else set(allowed)
    ids = cat.df["tconst"].to_list()
    names = facet_names(evidence, portrait)
    out: list[tuple[str, str]] = []

    def take(rows, trait: str, k: int) -> None:
        got = 0
        for i in rows:
            t = str(ids[int(i)])
            if got == k:
                return
            if t not in taken and (ok is None or t in ok):
                taken.add(t)
                out.append((t, trait))
                got += 1

    for f in current_facets(evidence, rejected):
        like = [str(cat.df["title"][cat.idx[x.tconst]]) for x in f.films if x.tconst in cat.idx][:2]
        trait = names.get(f.id) or (f"en la línea de {' y '.join(like)}" if like else "un rasgo de lo que elegís ver")
        take(rank_rows(facet_scores(cat, f), free_rows(cat, taken, MIN_VOTES)), trait, PICKS_PER_FACET)
    outside = next((f for f in evidence.facts if f.id == OUTSIDE_FACT_ID and f.id not in set(rejected)), None)
    if outside and outside.values.get("genre"):
        take(outside_rows(cat, outside.values["genre"], taken), "fuera de tu perfil", PICKS_OUTSIDE)
    return out
