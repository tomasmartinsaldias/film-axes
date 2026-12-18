"""Spoiler-safe plot sentence evidence: pick the plot sentence closest to the user's concepts."""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from typing import Any

import numpy as np

SAFE_PLOT_FRACTION = 0.75  # exclude the final 25% of chronological plot sentences to avoid endings/twists
MIN_SENT_WORDS = 5
PLOT_EVIDENCE_MIN_SCORE = 0.42
MAX_EVIDENCE_CHARS = 220
PLOT_CACHE_SIZE = 64

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_cache: OrderedDict[tuple[str, float], tuple[list[str], np.ndarray]] = OrderedDict()


def split_plot_sentences(plot_text: str | None) -> list[str]:
    """Split a plot summary into clean sentences with at least MIN_SENT_WORDS words."""
    if not plot_text or not plot_text.strip():
        return []
    out: list[str] = []
    for raw in _SENT_SPLIT.split(plot_text.strip()):
        clean = " ".join(raw.split())
        if len(clean.split()) >= MIN_SENT_WORDS:
            out.append(clean)
    return out


def safe_plot_sentences(plot_text: str | None, safe_fraction: float = SAFE_PLOT_FRACTION) -> list[str]:
    """Return only the leading `safe_fraction` of plot sentences to avoid spoilers."""
    sents = split_plot_sentences(plot_text)
    if not sents:
        return []
    if safe_fraction >= 1.0:
        return sents
    cutoff = max(1, int(len(sents) * safe_fraction))
    return sents[:cutoff]


def _cap(text: str, max_chars: int = MAX_EVIDENCE_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _encode_plot(plot_text: str, safe_fraction: float) -> tuple[list[str], np.ndarray]:
    digest = hashlib.blake2b(plot_text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
    key = (digest, safe_fraction)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    sents = safe_plot_sentences(plot_text, safe_fraction=safe_fraction)
    if not sents:
        return [], np.zeros((0, 0), dtype=np.float32)
    from ml.engine.text_encoder_onnx import encode_texts

    vecs = encode_texts(sents, max_chunks=1)
    _cache[key] = (sents, vecs)
    while len(_cache) > PLOT_CACHE_SIZE:
        _cache.popitem(last=False)
    return sents, vecs


def top_plot_evidence(
    plot_text: str | None,
    queries: list[str],
    *,
    min_score: float = PLOT_EVIDENCE_MIN_SCORE,
    safe_fraction: float = SAFE_PLOT_FRACTION,
) -> dict[str, Any] | None:
    """Return the highest-scoring spoiler-safe plot sentence for `queries`, or None below `min_score`."""
    clean_queries = [" ".join(str(q).split()) for q in (queries or []) if str(q).strip()]
    if not plot_text or not clean_queries:
        return None
    sents, sv = _encode_plot(plot_text, safe_fraction)
    if not sents or sv.size == 0:
        return None
    from ml.engine.text_encoder_onnx import encode_texts

    qv = encode_texts(clean_queries)
    scores = qv @ sv.T  # (queries, safe_sents)
    flat_idx = int(np.argmax(scores))
    q_idx, s_idx = divmod(flat_idx, scores.shape[1])
    best_score = float(scores[q_idx, s_idx])
    if best_score < min_score:
        return None
    return {
        "text": _cap(sents[s_idx]),
        "score": best_score,
        "query": clean_queries[q_idx],
    }


def batch_plot_evidence(
    plot_texts: list[str | None],
    queries: list[str],
    *,
    min_score: float = PLOT_EVIDENCE_MIN_SCORE,
    safe_fraction: float = SAFE_PLOT_FRACTION,
) -> list[dict[str, Any] | None]:
    """Batched plot evidence across multiple films: 1 query encode + 1 uncached sentence encode."""
    clean_queries = [" ".join(str(q).split()) for q in (queries or []) if str(q).strip()]
    if not clean_queries or not plot_texts:
        return [None] * len(plot_texts)

    prepared: list[tuple[str, list[str]] | None] = []
    uncached_sents: list[str] = []
    uncached_slices: list[tuple[int, str, list[str], int, int]] = []

    for idx, text in enumerate(plot_texts):
        if not text:
            prepared.append(None)
            continue
        digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
        key = (digest, safe_fraction)
        if key in _cache:
            _cache.move_to_end(key)
            prepared.append((digest, _cache[key][0]))
            continue
        sents = safe_plot_sentences(text, safe_fraction=safe_fraction)
        if not sents:
            prepared.append(None)
            continue
        start = len(uncached_sents)
        uncached_sents.extend(sents)
        end = len(uncached_sents)
        uncached_slices.append((idx, digest, sents, start, end))
        prepared.append((digest, sents))

    from ml.engine.text_encoder_onnx import encode_texts

    qv = encode_texts(clean_queries)
    if uncached_sents:
        all_sv = encode_texts(uncached_sents, max_chunks=1)
        for _, digest, sents, start, end in uncached_slices:
            key = (digest, safe_fraction)
            _cache[key] = (sents, all_sv[start:end])
            while len(_cache) > PLOT_CACHE_SIZE:
                _cache.popitem(last=False)

    out: list[dict[str, Any] | None] = []
    for item in prepared:
        if item is None:
            out.append(None)
            continue
        digest, sents = item
        _, sv = _cache[(digest, safe_fraction)]
        if not sents or sv.size == 0:
            out.append(None)
            continue
        scores = qv @ sv.T
        flat_idx = int(np.argmax(scores))
        q_idx, s_idx = divmod(flat_idx, scores.shape[1])
        best_score = float(scores[q_idx, s_idx])
        if best_score < min_score:
            out.append(None)
        else:
            out.append({"text": _cap(sents[s_idx]), "score": best_score, "query": clean_queries[q_idx]})
    return out
