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
    return list(dict.fromkeys(resolved))


_SOURCE_RANK = {"primary": 2, "original": 1, "aka": 0}


def _get_search_index(cat: Catalog) -> dict:
    cached = getattr(cat, "_search_index", None)
    n = cat.df.height
    if cached is not None and cached["n"] == n:
        return cached
    tconsts_col = cat.df["tconst"].to_list()
    titles_col = cat.df["title"].to_list()
    votes_col = cat.df["num_votes"].to_list()
    orig_col = (
        cat.df["original_title"].to_list()
        if "original_title" in cat.df.columns
        else [None] * len(tconsts_col)
    )
    votes = dict(zip(tconsts_col, votes_col))
    primary_norm = {tc: normalize_title(str(t)) for tc, t in zip(tconsts_col, titles_col)}
    orig_norm = [normalize_title(str(orig)) if orig else "" for orig in orig_col]
    cached = {
        "n": n,
        "tconsts_col": tconsts_col,
        "votes": votes,
        "primary_norm": primary_norm,
        "orig_norm": orig_norm,
    }
    setattr(cat, "_search_index", cached)
    return cached


def search_titles(query: str, cat: Catalog, limit: int = 8) -> list[tuple[str, str | None]]:
    """Search catalog titles across primary, original, and Spanish/AKA variants."""
    q = normalize_title(query)
    if len(q) < 2 or limit <= 0:
        return []

    sidx = _get_search_index(cat)
    tconsts_col = sidx["tconsts_col"]
    votes = sidx["votes"]
    primary_norm = sidx["primary_norm"]
    orig_norm = sidx["orig_norm"]

    # (tier, num_votes, source_rank, title_norm)
    best: dict[str, tuple[int, int, int, str]] = {}

    def _consider(tc: str, norm: str, source: str, tier: int) -> None:
        if tc not in cat.idx:
            return
        cand = (tier, int(votes.get(tc, 0)), _SOURCE_RANK.get(source, 0), norm)
        prev = best.get(tc)
        if prev is None or cand[:3] > prev[:3]:
            best[tc] = cand

    def _score_norm(norm: str) -> int:
        if norm == q:
            return 3
        if norm.startswith(q) or f" {q}" in norm:
            return 2
        if q in norm:
            return 1
        return 0

    if cat.lookup.height:
        substr_matches = cat.lookup.filter(pl.col("title_norm").str.contains(q, literal=True))
        for row in substr_matches.iter_rows(named=True):
            norm = str(row["title_norm"])
            _consider(str(row["tconst"]), norm, str(row.get("source") or "aka"), _score_norm(norm))

        tokens = [tok for tok in q.split() if len(tok) >= 2]
        if len(best) < limit and len(tokens) >= 2:
            token_matches = cat.lookup.filter(
                pl.all_horizontal([pl.col("title_norm").str.contains(tok, literal=True) for tok in tokens])
            ).head(400)
            for row in token_matches.iter_rows(named=True):
                norm = str(row["title_norm"])
                _consider(str(row["tconst"]), norm, str(row.get("source") or "aka"), _score_norm(norm))

    if cat.lookup.height == 0 or len(best) < limit:
        tokens = [tok for tok in q.split() if len(tok) >= 2]
        for tc, norm_orig in zip(tconsts_col, orig_norm):
            norm_title = primary_norm[tc]
            if q in norm_title or (len(tokens) >= 2 and all(tok in norm_title for tok in tokens)):
                _consider(tc, norm_title, "primary", _score_norm(norm_title))
            if norm_orig and (q in norm_orig or (len(tokens) >= 2 and all(tok in norm_orig for tok in tokens))):
                _consider(tc, norm_orig, "original", _score_norm(norm_orig))

    ranked = sorted(best.items(), key=lambda kv: kv[1][:3], reverse=True)[:limit]
    out: list[tuple[str, str | None]] = []
    for tc, (_tier, _v, _sr, matched_norm) in ranked:
        alias = matched_norm if matched_norm != primary_norm.get(tc) else None
        out.append((tc, alias))
    return out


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
