"""STUB (doc 4 §4.1): validates the zip and returns a fixed history taken from the catalog."""

import io
import zipfile

import numpy as np

from contracts.schemas import HistoryItem, ParseStats, UserVector, WatchlistItem
from ml.engine.catalog import Catalog


def parse_letterboxd_zip(raw: bytes, cat: Catalog) -> tuple[list[HistoryItem], list[WatchlistItem], ParseStats]:
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise ValueError("not a zip file")
    tconsts = cat.df["tconst"].to_list()
    history = [HistoryItem(t, 4.5 if i % 2 == 0 else 2.0, None, None) for i, t in enumerate(tconsts[:20])]
    watchlist = [WatchlistItem(tconst=t) for t in tconsts[20:30]]
    return history, watchlist, ParseStats(matched=len(history) + len(watchlist), unmatched=0)


def user_from_history(items: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog) -> UserVector:
    liked = [h.tconst for h in items if h.rating is not None and h.rating >= 4 and h.tconst in cat.idx]
    u = cat.M[[cat.idx[t] for t in liked]].mean(axis=0) if liked else np.zeros(7)
    return UserVector(
        u=np.clip(u, -1, 1).tolist(),
        source="import",
        anchors_pool=liked,
        seen=[h.tconst for h in items],
        watchlist=watchlist,
    )
