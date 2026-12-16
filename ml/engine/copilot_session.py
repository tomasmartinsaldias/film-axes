"""Title resolution and session vector (doc 5 §5.2)."""

import re
import unicodedata

import numpy as np
import polars as pl

from contracts.schemas import UserVector, Vec7
from ml.engine.catalog import Catalog

_YEAR_SUFFIX = re.compile(r"\s*\((\d{4})\)\s*$")


def normalize_title(title: str) -> str:
    """Lowercase, no accents, no punctuation. title_lookup must be built with this same rule."""
    text = unicodedata.normalize("NFKD", title.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"['\u2019]", "", text)
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def resolve_titles(titles: list[str], cat: Catalog) -> list[str]:
    votes = dict(zip(cat.df["tconst"], cat.df["num_votes"]))
    resolved = []
    for title in titles:
        year = _YEAR_SUFFIX.search(title)
        matches = cat.lookup.filter(pl.col("title_norm") == normalize_title(_YEAR_SUFFIX.sub("", title)))
        if year:
            wanted = int(year.group(1))
            exact = matches.filter(pl.col("year") == wanted)
            matches = exact if exact.height else matches.filter((pl.col("year") - wanted).abs() <= 1)
        candidates = [t for t in matches["tconst"] if t in votes]
        if candidates:
            resolved.append(max(candidates, key=votes.__getitem__))
    return resolved


COPILOT_DELTA_OVERRIDE = 0.25


def session_vector(user: UserVector, delta: Vec7, ref_tconsts: list[str], cat: Catalog) -> Vec7:
    rows = [cat.idx[t] for t in ref_tconsts if t in cat.idx]
    base = cat.M[rows].mean(axis=0) if rows else np.array(user.u)
    return np.clip(base + np.array(delta), -1, 1).tolist()


def copilot_session_user(
    user: UserVector,
    delta: Vec7,
    ref_tconsts: list[str],
    cat: Catalog,
) -> UserVector:
    """Build the transient UserVector for a copilot turn without leaking old SVD/history when overridden."""
    u_session = session_vector(user, delta, ref_tconsts, cat)
    seen = list(dict.fromkeys(list(user.seen) + ref_tconsts))
    strong_delta = max((abs(float(x)) for x in delta), default=0.0) >= COPILOT_DELTA_OVERRIDE

    if ref_tconsts and strong_delta:
        return user.model_copy(
            update={
                "u": u_session,
                "source": "coldstart",
                "ratings": {},
                "anchors_pool": list(ref_tconsts),
                "seen": seen,
            }
        )
    if ref_tconsts:
        return user.model_copy(
            update={
                "u": u_session,
                "ratings": {t: 5.0 for t in ref_tconsts},
                "anchors_pool": list(ref_tconsts),
                "seen": seen,
            }
        )
    if strong_delta:
        return user.model_copy(
            update={
                "u": u_session,
                "source": "coldstart",
                "ratings": {},
                "seen": seen,
            }
        )
    return user.model_copy(update={"u": u_session, "seen": seen})
