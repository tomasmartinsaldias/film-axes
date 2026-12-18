"""Subtitle passages by theme: window the OPUS subtitles of a film and pick the ones closest to a query."""
from __future__ import annotations

import gzip
import html
import os
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

WINDOW = 3  # sentences per window
STRIDE = 2  # windows overlap on purpose: context
MIN_WORDS = 5  # shorter sentences ("No.", "- Yes.") are dropped before windowing, so a window carries content
MAX_CHARS = 400
CACHE_SIZE = 16  # films whose window encodings are kept

_S = re.compile(r"<s\b[^>]*>(.*?)</s>", re.S)
_TIME = re.compile(r"<time\b[^>]*\bvalue=\"(\d+:\d+:\d+)[^\"]*\"[^>]*/?>")
_TAG = re.compile(r"<[^>]+>")
_cache: OrderedDict = OrderedDict()


def _subs_dir(subs_dir: Path | None) -> Path:
    if subs_dir is not None:
        return Path(subs_dir)
    return Path(os.getenv("SUBS_DIR") or Path(__file__).resolve().parents[2] / "data" / "cache" / "subs_opus2024")


def load_sentences(tconst: str, subs_dir: Path | None = None) -> list[dict]:
    """[{"i", "text", "t"}] with consecutive duplicate sentences removed; [] if the film has no file."""
    path = _subs_dir(subs_dir) / f"{tconst}.xml.gz"
    if not path.is_file():
        return []
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except (OSError, EOFError):
        return []
    out: list[dict] = []
    prev = None
    for body in _S.findall(raw):
        m = _TIME.search(body)
        text = " ".join(html.unescape(_TAG.sub(" ", body)).split())
        if not text or text == prev:
            continue
        prev = text
        out.append({"i": len(out), "text": text, "t": m.group(1) if m else None})
    return _cut_repeated_film(out)


def _cut_repeated_film(sents: list[dict], head: int = 5) -> list[dict]:
    """Some OPUS files hold the whole film twice: cut where its first `head` sentences show up again."""
    if len(sents) < 4 * head:
        return sents
    first = [s["text"] for s in sents[:head]]
    for j in range(len(sents) // 4, len(sents) - head + 1):
        if [s["text"] for s in sents[j:j + head]] == first:
            return sents[:j]
    return sents


def _windows(sents: list[dict]) -> list[tuple[int, int]]:
    n = len(sents)
    if n == 0:
        return []
    starts = list(range(0, max(n - WINDOW, 0) + 1, STRIDE))
    return [(s, min(s + WINDOW, n) - 1) for s in starts]


def _window_text(sents: list[dict], a: int, b: int) -> str:
    return " ".join(s["text"] for s in sents[a:b + 1])


def _window_time(sents: list[dict], a: int, b: int) -> str | None:
    return next((s["t"] for s in sents[a:b + 1] if s["t"]), None)


def _encoded(tconst: str, sents: list[dict], wins: list[tuple[int, int]], key) -> np.ndarray:
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    from ml.engine.text_encoder_onnx import encode_texts
    vecs = encode_texts([_window_text(sents, a, b) for a, b in wins], max_chunks=1)
    _cache[key] = vecs
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return vecs


def _cap(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS - 3].rstrip() + "..."


def top_passages(
    tconst: str,
    queries: list[str],
    k: int = 3,
    subs_dir: Path | None = None,
    safe_fraction: float = 0.75,
) -> list[dict]:
    """Up to k passages per query: non-overlapping windows, adjacent winners merged. [] if no subtitle."""
    if not queries or k <= 0:
        return []
    sents = [s for s in load_sentences(tconst, subs_dir) if len(s["text"].split()) >= MIN_WORDS]
    # Exclude the final 25% of subtitle lines on full-length films to avoid late-act spoilers.
    if 0.0 < safe_fraction < 1.0 and len(sents) >= 20:
        sents = sents[: max(1, int(len(sents) * safe_fraction))]
    wins = _windows(sents)
    if not wins:
        return []
    from ml.engine.text_encoder_onnx import encode_texts
    vecs = _encoded(tconst, sents, wins, (str(_subs_dir(subs_dir)), tconst, safe_fraction))
    qv = encode_texts(list(queries))
    scores_all = qv @ vecs.T  # (queries, windows)
    results: list[dict] = []
    for q, scores in zip(queries, scores_all):
        taken: set[int] = set()
        seen: set[str] = set()  # some OPUS files hold the whole film twice
        chosen: list[tuple[int, int, float]] = []
        for w in np.argsort(-scores):
            a, b = wins[w]
            text = _window_text(sents, a, b)
            if taken.intersection(range(a, b + 1)) or text in seen:
                continue
            seen.add(text)
            taken.update(range(a, b + 1))
            chosen.append((a, b, float(scores[w])))
            if len(chosen) >= k:
                break
        chosen.sort()
        merged: list[list] = []
        for a, b, sc in chosen:
            if merged and merged[-1][1] + 1 == a:
                merged[-1][1] = b
                merged[-1][2] = max(merged[-1][2], sc)
            else:
                merged.append([a, b, sc])
        merged.sort(key=lambda m: -m[2])
        for a, b, sc in merged:
            results.append({"query": q, "text": _cap(_window_text(sents, a, b)), "score": sc,
                            "first": sents[a]["i"], "last": sents[b]["i"], "t": _window_time(sents, a, b)})
    return results
