"""Letterboxd export -> history, watchlist and the user's 7D vector (doc 4 §4.1).

The written reviews (§4.1.3) need the text encoder files in DATA_DIR; without them the vector is the numeric one.
"""

import csv
import io
import logging
import zipfile
import zlib
from datetime import date
from statistics import median

import numpy as np

from contracts.schemas import HistoryItem, ParseStats, UserVector, WatchlistItem
from ml.engine.catalog import Catalog
from ml.engine.copilot_session import normalize_title
from ml.engine.text_encoder_onnx import project_reviews

KAPPA = 2.5  # gain of the tanh
SIGMA_FLOOR = 0.75  # sigma_0, on the 10-point scale
HALF_LIFE_DAYS = 21 * 30.44  # recency weight
HEART_WEIGHT = 0.5  # gamma: weight of the heart against the person's habit at the time
HEART_WINDOW = 50  # films logged closest in time that define that habit
FULL_CONTRAST = 10  # effective films on each side from which the contrast counts fully
CHOICE_WEIGHT = 0.25  # beta: provisional until it is picked on the hold-out (doc 7 §7.2)
ANCHOR_DELTA = 0.5
MIN_ANCHORS = 3
ALPHA_RANGE = (0.65, 0.85)  # weight of the numeric vector: from everything reviewed down to almost nothing
MIN_REVIEW_WEIGHT = 0.25
MIN_REVIEWS_FOR_STYLE = 5
MAX_MEMBER_BYTES = 30 * 1024 * 1024
FILES = ("watched.csv", "ratings.csv", "diary.csv", "reviews.csv", "watchlist.csv", "likes/films.csv")
_SOURCE_RANK = {"primary": 0, "original": 1, "aka": 2}

FilmKey = tuple[str, str]  # (Name, Year) as written in the export


def _read_export(raw: bytes) -> dict[str, list[dict[str, str]]]:
    """Rows of each known CSV. Other folders of the export (deleted/, lists/, likes/reviews.csv...) are ignored."""
    tables = {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for info in archive.infolist():
                parts = info.filename.split("/")
                if any(p in ("deleted", "orphaned", "lists", "__MACOSX") for p in parts):
                    continue
                # likes/ reuses file names (likes/reviews.csv): only likes/films.csv is read from it
                name = "/".join(parts[-2:]) if len(parts) > 1 and parts[-2] == "likes" else parts[-1]
                if name not in FILES:
                    continue
                if info.file_size > MAX_MEMBER_BYTES:
                    raise ValueError(f"{name} is too large")
                text = archive.read(info).decode("utf-8-sig", errors="replace")
                tables[name] = list(csv.DictReader(io.StringIO(text)))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, csv.Error) as exc:
        # corrupt, encrypted or unsupported members, and unreadable CSVs
        raise ValueError(f"unreadable export: {exc}") from exc
    if not tables:
        raise ValueError("no Letterboxd CSV files in the zip")
    return tables


def _key(row: dict[str, str]) -> FilmKey:
    return (row.get("Name") or "").strip(), (row.get("Year") or "").strip()


def _match(keys: list[FilmKey], cat: Catalog) -> dict[FilmKey, str]:
    """Exact normalized title and year, then year ± 1. Ties: primary title first, then most voted."""
    titles = {key: normalize_title(key[0]) for key in keys}
    wanted = set(titles.values())
    votes = dict(zip(cat.df["tconst"], cat.df["num_votes"]))
    found: dict[tuple[str, int], tuple[tuple[int, int], str]] = {}
    for title, year, tconst, source in cat.lookup.select("title_norm", "year", "tconst", "source").iter_rows():
        if title not in wanted or tconst not in cat.idx:
            continue
        rank = (_SOURCE_RANK.get(source, 3), -votes[tconst])
        if (title, year) not in found or rank < found[title, year][0]:
            found[title, year] = rank, tconst

    matches = {}
    for key, title in titles.items():
        if not key[1].isdigit():
            continue
        year = int(key[1])
        if (title, year) in found:
            matches[key] = found[title, year][1]
        else:
            near = [found[title, y] for y in (year - 1, year + 1) if (title, y) in found]
            if near:
                matches[key] = min(near)[1]
    return matches


def _date(text: str | None) -> date | None:
    try:
        return date.fromisoformat((text or "").strip())
    except ValueError:
        return None


def _rating(text: str | None) -> float | None:
    try:
        value = float((text or "").strip())
    except ValueError:
        return None
    return value if 0.5 <= value <= 5 else None


def parse_letterboxd_zip(raw: bytes, cat: Catalog) -> tuple[list[HistoryItem], list[WatchlistItem], ParseStats]:
    tables = _read_export(raw)

    films: dict[FilmKey, dict] = {}
    for name in ("watched.csv", "diary.csv", "reviews.csv", "ratings.csv", "likes/films.csv"):
        for row in tables.get(name, []):
            key = _key(row)
            if not key[0]:
                continue
            film = films.setdefault(key, {"rating": None, "watched": None, "logged": None, "review": None, "liked": False,
                                                "diary_rows": 0, "rewatch": False, "tags": []})
            if name == "diary.csv":
                film["diary_rows"] += 1
                film["rewatch"] = film["rewatch"] or (row.get("Rewatch") or "").strip().lower() == "yes"
                film["tags"] += [t for tag in (row.get("Tags") or "").split(",") if (t := tag.strip())]
            if name == "likes/films.csv":
                film["liked"] = True
            elif logged := _date(row.get("Date")):  # the first time the film shows up in the profile
                film["logged"] = min(film["logged"] or logged, logged)
            # ratings.csv comes after diary and reviews: it holds the current rating
            if (rating := _rating(row.get("Rating"))) is not None:
                film["rating"] = rating
            if watched := _date(row.get("Watched Date")):
                film["watched"] = max(film["watched"] or watched, watched)
            if review := (row.get("Review") or "").strip():
                film["review"] = review

    planned = {key: _date(row.get("Date")) for row in tables.get("watchlist.csv", []) if (key := _key(row))[0]}
    matches = _match(list(films.keys() | planned.keys()), cat)

    history: dict[str, HistoryItem] = {}
    for key, film in films.items():
        if (tconst := matches.get(key)) is None:
            continue
        item = history.get(tconst)
        history[tconst] = HistoryItem(
            tconst=tconst,
            rating=film["rating"] if film["rating"] is not None or item is None else item.rating,
            watched_date=max(filter(None, (film["watched"], item and item.watched_date)), default=None),
            review=film["review"] or (item.review if item else None),
            liked=film["liked"] or bool(item and item.liked),
            logged_date=min(filter(None, (film["logged"], item and item.logged_date)), default=None),
            rewatch=film["rewatch"] or film["diary_rows"] >= 2 or bool(item and item.rewatch),
            tags=tuple(dict.fromkeys((*(item.tags if item else ()), *film["tags"]))),
        )
    watchlist = {matches[k]: WatchlistItem(tconst=matches[k], added=added) for k, added in planned.items() if k in matches}

    label = lambda key: f"{key[0]} ({key[1]})" if key[1] else key[0]
    missed_history = sorted(label(k) for k in films if k not in matches)
    missed_watchlist = sorted(label(k) for k in planned if k not in matches)
    stats = ParseStats(
        matched=len(history) + len(watchlist),
        unmatched=len(missed_history) + len(missed_watchlist),
        unmatched_sample=(missed_history + missed_watchlist)[:10],
        unmatched_watchlist=missed_watchlist,
    )
    return list(history.values()), list(watchlist.values()), stats


def _recency_weights(items: list[HistoryItem]) -> np.ndarray:
    """Exponential decay from the newest diary entry; undated films get the median weight of the dated ones."""
    dates = [h.watched_date for h in items if h.watched_date]
    if not dates:
        return np.ones(len(items))
    newest = max(dates)
    fill = median(0.5 ** ((newest - d).days / HALF_LIFE_DAYS) for d in dates)
    return np.array([0.5 ** ((newest - h.watched_date).days / HALF_LIFE_DAYS) if h.watched_date else fill
                     for h in items])


def _heart_habit(items: list[HistoryItem]) -> np.ndarray:
    """Share of hearted films among the HEART_WINDOW logged closest in time.

    Films tied at the edge of the window only fill the places left, with their average: a bulk import cannot
    outweigh the films that are closer.
    """
    hearts = np.array([h.liked for h in items], dtype=np.float64)
    days = np.array([h.logged_date.toordinal() if h.logged_date else np.nan for h in items])
    share = np.full(len(items), hearts.mean())  # undated films: the overall habit
    dated = ~np.isnan(days)
    window = min(HEART_WINDOW, int(dated.sum()))
    for day in np.unique(days[dated]):
        distance = np.abs(days[dated] - day)
        edge = np.partition(distance, window - 1)[window - 1]
        inside, tied = hearts[dated][distance < edge], hearts[dated][distance == edge]
        share[days == day] = (inside.sum() + (window - len(inside)) * tied.mean()) / window
    return share


def _habit_by_kind(items: list[HistoryItem], rated: np.ndarray) -> np.ndarray:
    """Heart habit measured apart for rated and unrated films: people may heart them very differently."""
    share = np.zeros(len(items))
    for kind in (rated, ~rated):
        if kind.any():
            share[kind] = _heart_habit([h for h, keep in zip(items, kind) if keep])
    return share


def _residuals(items: list[HistoryItem], imdb: np.ndarray) -> np.ndarray:
    """delta = rating relative to IMDb (0 if unrated) + gamma * (heart - habit at the time).

    A missing heart weighs as much as the person was using hearts then; someone who did not use them, or hearted
    everything, gets 0 from that term.
    """
    rated = np.array([h.rating is not None for h in items])
    delta = HEART_WEIGHT * (np.array([h.liked for h in items]) - _habit_by_kind(items, rated))
    if rated.any():
        own = np.array([2 * h.rating for h in items if h.rating is not None])
        public = imdb[rated]
        own_z = (own - own.mean()) / max(own.std(), SIGMA_FLOOR)
        public_z = (public - public.mean()) / max(public.std(), SIGMA_FLOOR)
        delta[rated] += own_z - public_z
    delta[np.abs(delta) < 1e-9] = 0
    return delta


def _contrast_reliability(signed: np.ndarray) -> float:
    """0 to 1, from the films that effectively carry the weaker side of the contrast (liked vs. not)."""
    sides = []
    for side in (signed[signed > 0], -signed[signed < 0]):
        sides.append(side.sum() ** 2 / (side**2).sum() if len(side) else 0.0)
    return min(1.0, min(sides) / FULL_CONTRAST)


def contrast_share(signed: np.ndarray) -> float:
    """Share in [0, 1 - CHOICE_WEIGHT] given to rating contrast vs film choice."""
    return _contrast_reliability(signed) * (1 - CHOICE_WEIGHT)


def _review_signs(items: list[HistoryItem]) -> np.ndarray:
    """+1 liked it, -1 did not, 0 unknown, on the person's own scale."""
    stars = [h.rating for h in items if h.rating is not None]
    average = sum(stars) / len(stars) if stars else None
    signs = []
    for h in items:
        if h.liked or (h.rating is not None and h.rating >= average):
            signs.append(1)
        elif h.rating is not None or average is None:
            signs.append(-1)
        else:  # no stars and no heart from someone who uses stars
            signs.append(0)
    return np.array(signs, dtype=np.float64)


def _text_vector(items: list[HistoryItem], delta: np.ndarray, weights: np.ndarray,
                 M: np.ndarray) -> tuple[np.ndarray, int] | None:
    """(u_text, reviews used), or None without usable reviews or without the encoder."""
    signs = _review_signs(items)
    used = [i for i, h in enumerate(items) if h.review and signs[i]]
    if not used:
        return None
    try:
        p = project_reviews([items[i].review for i in used]).astype(np.float64)
    except Exception:  # missing or broken files: the text signal is optional, the import is not
        logging.getLogger(__name__).warning("reviews ignored, text encoder unavailable", exc_info=True)
        return None
    if len(used) >= MIN_REVIEWS_FOR_STYLE:  # how the person writes, whatever the film
        p = np.clip(p - (p - M[used]).mean(0), -1, 1)
    s = signs[used]
    v = s * np.maximum(s * delta[used], MIN_REVIEW_WEIGHT) * weights[used]
    return np.tanh(KAPPA * (v @ p) / (np.abs(v).sum() + 1e-9)), len(used)


def user_from_history(items: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog) -> UserVector:
    known = [h for h in items if h.tconst in cat.idx]
    if not known:
        raise ValueError("Ninguna película del historial está en el catálogo.")
    rows = [cat.idx[h.tconst] for h in known]
    M = cat.M[rows].astype(np.float64)
    imdb = cat.df["average_rating"].to_numpy()[rows].astype(np.float64)
    weights = _recency_weights(known)

    delta = _residuals(known, imdb)
    signed = delta * weights
    reliability = _contrast_reliability(signed)
    contrast = np.tanh(KAPPA * (signed @ M) / (np.abs(signed).sum() + 1e-9))

    if cat.pop_mean is None:  # no population to compare the choice of films against
        if not reliability:
            raise ValueError("Las calificaciones no alcanzan para distinguir qué te gusta más.")
        u = reliability * contrast
    else:
        choice = np.tanh(KAPPA * (weights @ M / weights.sum() - cat.pop_mean))
        share = contrast_share(signed)  # the less contrast, the more the choice of films decides
        u = share * contrast + (1 - share) * choice

    if text := _text_vector(known, delta, weights, M):
        u_text, reviewed = text
        low, high = ALPHA_RANGE
        alpha = high - (high - low) * reviewed / len(known)
        u = alpha * u + (1 - alpha) * u_text
    u = np.clip(u, -1, 1)

    anchors = [i for i in np.argsort(-delta, kind="stable")
               if delta[i] > ANCHOR_DELTA or (known[i].liked and delta[i] > 0)]
    if len(anchors) < MIN_ANCHORS:  # complete with hearted films, then with the seen ones closest to u
        hearted = [i for i, h in enumerate(known) if h.liked]
        closest = np.argsort(np.linalg.norm(M - u, axis=1), kind="stable")
        anchors = list(dict.fromkeys([*anchors, *hearted, *closest]))[:MIN_ANCHORS]

    return UserVector(
        u=u.tolist(),
        source="import",
        anchors_pool=[known[i].tconst for i in anchors],
        seen=[h.tconst for h in items],
        watchlist=watchlist,
        ratings={h.tconst: h.rating for h in known if h.rating is not None},
    )
