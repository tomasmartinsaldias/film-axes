"""TMDB keywords as a bridge to the MovieLens genome tags and as real evidence for films without a real genome.

A concept the genome has no tag for ("doppelganger") often is a TMDB keyword. The real-genome films that carry that
keyword show which genome tags go with it (mistaken identity, alter ego...): those tags are the bridge.
"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BRIDGE_MIN_FILMS = 8  # real-genome films carrying the keyword(s) needed to trust the enrichment
BRIDGE_MIN_LIFT = 0.5  # mean z of the group minus the catalog mean
BRIDGE_MIN_T = 3.0  # lift * sqrt(n): a small group needs a bigger lift
BRIDGE_TAGS = 6
BRIDGE_KEYWORDS = 3
EMB_MIN_FILMS = 5  # keywords with fewer films are not embedded
EMB_MIN_COS = 0.72
SPECIFIC_MIN_FILMS = 3  # a keyword on fewer films is noise
EMB_CACHE = "keyword_minilm.npz"
_LOCK = threading.Lock()
_WORD = re.compile(r"[a-z0-9]+")


def norm_kw(text: str) -> str:
    """Lowercase, no accents ("doppelgänger" -> "doppelganger"), words joined by one space."""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return " ".join(_WORD.findall(s))


@dataclass
class KeywordIndex:
    films: list[list[str]]  # per catalog row: normalized keywords (unique)
    rows: dict[str, np.ndarray]  # normalized keyword -> catalog rows
    display: dict[str, str]  # normalized keyword -> original spelling
    emb_vocab: list[str] = field(default_factory=list)
    emb: np.ndarray | None = None
    bridge: dict[str, set[str]] = field(default_factory=dict)  # genome tag -> keywords that bridged to it

    def n(self, kw: str) -> int:
        return len(self.rows.get(kw, ()))


def keyword_index(cat) -> KeywordIndex | None:
    """Built once per catalog; None if the catalog has no `tmdb_keywords`."""
    with _LOCK:
        kx = getattr(cat, "_kw_index", None)
        if kx is None and "tmdb_keywords" in cat.df.columns:
            films, rows, display = [], {}, {}
            for i, kws in enumerate(cat.df["tmdb_keywords"].to_list()):
                seen = []
                for k in kws or []:
                    n = norm_kw(k)
                    if n and n not in seen:
                        seen.append(n)
                        display.setdefault(n, str(k))
                        rows.setdefault(n, []).append(i)
                films.append(seen)
            kx = KeywordIndex(films, {k: np.asarray(v, dtype=np.int64) for k, v in rows.items()}, display)
            cat._kw_index = kx
        return kx


def _vocab_embeddings(kx: KeywordIndex, cat, encode) -> tuple[list[str], np.ndarray]:
    """MiniLM embeddings of the keywords with >= EMB_MIN_FILMS films; cached on disk next to the artifacts."""
    with _LOCK:
        if kx.emb is None:
            vocab = sorted(k for k, r in kx.rows.items() if len(r) >= EMB_MIN_FILMS)
            path = Path(cat.data_dir) / EMB_CACHE if getattr(cat, "data_dir", None) else None
            emb = None
            if path is not None and path.exists():
                try:
                    z = np.load(path, allow_pickle=False)
                    if list(z["vocab"]) == vocab:
                        emb = z["emb"].astype(np.float32)
                except Exception:
                    log.warning("keyword embedding cache unreadable: recomputing", exc_info=True)
            if emb is None:
                emb = np.asarray(encode([kx.display[k] for k in vocab]), dtype=np.float32)
                emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
                if path is not None:
                    try:
                        np.savez(path, vocab=np.asarray(vocab), emb=emb.astype(np.float16))
                    except OSError:
                        log.warning("keyword embedding cache not written", exc_info=True)
            kx.emb_vocab, kx.emb = vocab, emb
        return kx.emb_vocab, kx.emb


def _text_score(c: str, k: str) -> float:
    """1.0 same keyword (singular/plural too); (0, 0.7] when one is a whole-word part of the other, by how much of
    the longer one it covers."""
    if c == k or c.rstrip("s") == k.rstrip("s"):
        return 1.0
    pc, pk = f" {c} ", f" {k} "
    if (pk in pc and len(k) >= 4) or (pc in pk and len(c) >= 4):
        return 0.7 * min(len(c), len(k)) / max(len(c), len(k))
    return 0.0


def match_keywords(kx: KeywordIndex, cat, concept: str, qvec: np.ndarray | None = None, encode=None, limit: int = BRIDGE_KEYWORDS) -> list[str]:
    """Normalized TMDB keywords for a concept: by text first (exact, then whole-word containment), by embedding
    only when the text finds nothing. Keywords on fewer than SPECIFIC_MIN_FILMS films are ignored."""
    c = norm_kw(concept)
    if not c:
        return []
    scored = [(s, kx.n(k), k) for k in kx.rows if kx.n(k) >= SPECIFIC_MIN_FILMS and (s := _text_score(c, k)) > 0]
    if scored:
        top = max(s for s, _, _ in scored)
        scored = [t for t in scored if t[0] >= 0.8 * top]  # exact beats containment; a partial one must cover about as much
        return [k for _, _, k in sorted(scored, key=lambda t: -t[1])[:limit]]
    if qvec is None or encode is None:
        return []
    try:
        vocab, emb = _vocab_embeddings(kx, cat, encode)
    except (OSError, ImportError, FileNotFoundError):
        log.warning("text encoder unavailable: keywords matched by text only", exc_info=True)
        return []
    cos = emb @ qvec
    order = np.argsort(-cos)[:limit]
    return [vocab[j] for j in order if cos[j] >= EMB_MIN_COS]


def bridge_tags(kx: KeywordIndex, ix, cat, keywords: list[str], is_theme, k: int = BRIDGE_TAGS) -> list[dict]:
    """Genome theme tags enriched among the real-genome films carrying any of `keywords` (mean z minus catalog mean).
    [] if fewer than BRIDGE_MIN_FILMS such films. `is_theme(tag)` filters person/reception/franchise tags."""
    if not keywords or not len(ix.tags):
        return []
    rows = np.unique(np.concatenate([kx.rows[kw] for kw in keywords if kw in kx.rows] or [np.zeros(0, np.int64)]))
    rows = rows[ix.genome_real[rows]]
    if len(rows) < BRIDGE_MIN_FILMS:
        return []
    base = getattr(ix, "_real_mean", None)
    if base is None:
        base = ix.G[ix.genome_real].astype(np.float32).mean(axis=0)
        ix._real_mean = base
    lift = ix.G[rows].astype(np.float32).mean(axis=0) - base
    out = []
    for j in np.argsort(-lift)[: k * 8]:
        if lift[j] < BRIDGE_MIN_LIFT or lift[j] * np.sqrt(len(rows)) < BRIDGE_MIN_T:
            break
        if is_theme(ix.tags[j]):
            out.append({"tag": ix.tags[j], "lift": round(float(lift[j]), 3), "n_films": int(len(rows))})
            if len(out) >= k:
                break
    return out


def remember_bridge(kx: KeywordIndex, tag: str, keywords: list[str]) -> None:
    with _LOCK:
        kx.bridge.setdefault(tag, set()).update(keywords)


def _hits(kw: str, wanted: list[str]) -> bool:
    return any(kw == w or f" {w} " in f" {kw} " for w in wanted)


def film_keywords(kx: KeywordIndex | None, row: int, wanted: list[str] | None = None, fill: bool = False, k: int = 4) -> list[str]:
    """TMDB keywords of a film: first those matching `wanted` (normalized needles), then, with `fill`, its most
    specific ones (fewest films, at least SPECIFIC_MIN_FILMS). Original spelling, at most k."""
    if kx is None or row >= len(kx.films):
        return []
    kws = kx.films[row]
    needles = [w for w in (norm_kw(x) for x in wanted or []) if w]
    chosen = [kw for kw in kws if needles and _hits(kw, needles)]
    if fill:
        chosen += sorted((kw for kw in kws if kw not in chosen and kx.n(kw) >= SPECIFIC_MIN_FILMS), key=kx.n)
    return [kx.display[kw] for kw in chosen[:k]]


def wanted_for(kx: KeywordIndex | None, tags: list[str] | None, keywords: list[str] | None) -> list[str]:
    """Needles to look for in a film's keywords: the `keywords` filter and what the bridge tied to the asked tags."""
    out = list(keywords or [])
    if kx is not None:
        for t in tags or []:
            out += sorted(kx.bridge.get(t, ()))
    return out
