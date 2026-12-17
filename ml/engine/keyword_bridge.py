"""TMDB keywords as a bridge to the MovieLens genome tags and as real evidence for films without a real genome.

A concept the genome has no tag for ("doppelganger") often is a TMDB keyword. The real-genome films that carry that
keyword show which genome tags go with it (mistaken identity, alter ego...): those tags are the bridge.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import snowballstemmer

log = logging.getLogger(__name__)

BRIDGE_MIN_FILMS = 8  # real-genome films carrying the keyword(s) needed to trust the enrichment
BRIDGE_MIN_LIFT = 0.5  # mean z of the group minus the catalog mean
BRIDGE_MIN_T = 3.0  # lift * sqrt(n): a small group needs a bigger lift
BRIDGE_TAGS = 6
BRIDGE_KEYWORDS = 3
TAG_TEXT_KEYWORDS = 3  # keywords with the highest lift added to a tag name when it is embedded
EMB_MIN_FILMS = 5  # keywords with fewer films are not embedded
EMB_MIN_COS = 0.72
SPECIFIC_MIN_FILMS = 3  # a keyword on fewer films is noise
EMB_CACHE = "keyword_minilm.npz"
EMB_MODEL = "review_encoder.onnx"  # MiniLM export in data/artifacts/models; a different encoder invalidates the cache
_LOCK = threading.Lock()
_WORD = re.compile(r"[a-z0-9]+")


_STEMMERS = threading.local()  # a snowballstemmer instance keeps state between calls: sharing it across threads raises IndexError


@lru_cache(maxsize=100_000)
def _stem(word: str) -> str:
    st = getattr(_STEMMERS, "english", None)
    if st is None:
        st = _STEMMERS.english = snowballstemmer.stemmer("english")
    return st.stemWord(word)


def stems(text: str) -> list[str]:
    """Snowball (English) stems of the words of `text`, in order: "superheroes" and "superhero" meet, "journey" and
    "journalism" do not."""
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", norm_kw(text)) if len(w) >= 2]


def norm_kw(text: str) -> str:
    """Lowercase, no accents ("doppelgänger" -> "doppelganger"), words joined by one space."""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return " ".join(_WORD.findall(s))


_PLACE_NAMES = (
    "alabama,alaska,arizona,arkansas,california,colorado,connecticut,delaware,florida,georgia,hawaii,idaho,illinois,indiana,iowa,"
    "kansas,kentucky,louisiana,maine,maryland,massachusetts,michigan,minnesota,mississippi,missouri,montana,nebraska,nevada,"
    "new hampshire,new jersey,new mexico,new york,north carolina,north dakota,ohio,oklahoma,oregon,pennsylvania,rhode island,"
    "south carolina,south dakota,tennessee,texas,utah,vermont,virginia,washington,west virginia,wisconsin,wyoming,afghanistan,"
    "argentina,australia,austria,belgium,brazil,canada,chile,china,colombia,cuba,denmark,egypt,england,finland,france,germany,"
    "greece,hungary,iceland,india,indonesia,iran,iraq,ireland,israel,italy,japan,korea,mexico,netherlands,norway,pakistan,peru,"
    "philippines,poland,portugal,romania,russia,scotland,spain,sweden,switzerland,thailand,turkey,ukraine,vietnam,wales,yugoslavia,"
    "africa,asia,europe,london,paris,vienna,berlin,rome,tokyo,moscow,las vegas,hong kong,los angeles,san francisco,chicago,boston"
)
PLACES = frozenset(norm_kw(x) for x in _PLACE_NAMES.split(","))


def is_place(tag: str) -> bool:
    """States, countries and a few cities: where a film is set says nothing about what it is about (bridge only)."""
    return norm_kw(tag) in PLACES


@dataclass
class KeywordIndex:
    films: list[list[str]]  # per catalog row: normalized keywords (unique)
    rows: dict[str, np.ndarray]  # normalized keyword -> catalog rows
    display: dict[str, str]  # normalized keyword -> original spelling
    emb_vocab: list[str] = field(default_factory=list)
    emb: np.ndarray | None = None
    tag_map: dict[str, frozenset] | None = None  # genome tag -> keywords enriched in it; read-only once published
    tag_top: dict[str, list[str]] | None = None  # genome tag -> its TMDB keywords with the highest lift (display spelling)
    examples_cache: dict[str, list[int]] = field(default_factory=dict)  # keyword -> rows of its most voted films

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


def _load_cached_emb(path: Path | None, vocab: list[str]) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["model"]) == EMB_MODEL and int(z["n"]) == len(vocab) and list(z["vocab"]) == vocab:
                return z["emb"].astype(np.float32)
    except Exception:
        log.warning("keyword embedding cache unreadable: recomputing", exc_info=True)
    return None


def _vocab_embeddings(kx: KeywordIndex, cat, encode) -> tuple[list[str], np.ndarray]:
    """MiniLM embeddings of the keywords with >= EMB_MIN_FILMS films; cached on disk next to the artifacts.
    Encoding runs outside the lock (double-checked publish)."""
    if kx.emb is not None:
        return kx.emb_vocab, kx.emb
    vocab = sorted(k for k, r in kx.rows.items() if len(r) >= EMB_MIN_FILMS)
    path = Path(cat.data_dir) / EMB_CACHE if getattr(cat, "data_dir", None) else None
    emb = _load_cached_emb(path, vocab)
    if emb is None:
        emb = np.asarray(encode([kx.display[k] for k in vocab]), dtype=np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        if path is not None:
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with open(tmp, "wb") as f:
                    np.savez(f, vocab=np.asarray(vocab), emb=emb.astype(np.float16), model=EMB_MODEL, n=len(vocab))
                os.replace(tmp, path)
            except OSError:
                log.warning("keyword embedding cache not written", exc_info=True)
                tmp.unlink(missing_ok=True)
    with _LOCK:
        if kx.emb is None:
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
    except Exception:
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


def tag_keyword_map(kx: KeywordIndex, ix, cat, is_theme) -> dict[str, frozenset]:
    """genome tag -> keywords whose real-genome films are enriched in it (same rule as `bridge_tags`). Computed once
    from the data alone and published read-only: a search never depends on what earlier searches asked."""
    if kx.tag_map is not None:
        return kx.tag_map
    out: dict[str, set[str]] = {}
    lifts: dict[str, list[tuple[float, str]]] = {}
    for kw, rows in kx.rows.items():
        if len(rows) >= BRIDGE_MIN_FILMS and ix.genome_real[rows].sum() >= BRIDGE_MIN_FILMS:
            for b in bridge_tags(kx, ix, cat, [kw], is_theme):
                out.setdefault(b["tag"], set()).add(kw)
                lifts.setdefault(b["tag"], []).append((b["lift"], kw))
    done = {t: frozenset(v) for t, v in out.items()}
    top = {t: [kx.display[kw] for _, kw in sorted(v, key=lambda x: (-x[0], x[1]))[:TAG_TEXT_KEYWORDS]] for t, v in lifts.items()}
    with _LOCK:
        if kx.tag_map is None:
            kx.tag_map, kx.tag_top = done, top
        return kx.tag_map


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


def wanted_for(tag_map: dict[str, frozenset] | None, tags: list[str] | None, keywords: list[str] | None) -> list[str]:
    """Needles to look for in a film's keywords: the `keywords` filter and the keywords enriched in the asked tags."""
    out = list(keywords or [])
    for t in tags or []:
        out += sorted((tag_map or {}).get(t, ()))
    return out


def keyword_scores(kx: KeywordIndex, n: int, wanted: list[str]) -> np.ndarray:
    """(n,) per catalog row: how many of the `wanted` keywords the film has (OR), plus a small IDF bonus so that, among
    films with the same count, the one sharing the rarer keywords comes first. 0 = none."""
    score = np.zeros(n, dtype=np.float32)
    for w in dict.fromkeys(x for x in (norm_kw(k) for k in wanted or []) if x):
        hit = [r for kw, r in kx.rows.items() if kw == w or f" {w} " in f" {kw} "]
        if not hit:
            continue
        rows = np.unique(np.concatenate(hit))
        score[rows] += 1.0 + 0.01 * float(np.log(n / max(len(rows), 1)))  # idf <= ~10: the bonus never outweighs a whole keyword
    return score


def keyword_examples(kx: KeywordIndex, votes: np.ndarray, kw: str, k: int = 3) -> list[int]:
    """Catalog rows of the k most voted films carrying the (normalized) keyword; cached per keyword."""
    cache = kx.examples_cache
    if kw not in cache:
        rows = kx.rows.get(kw, np.zeros(0, np.int64))
        cache[kw] = [int(i) for i in rows[np.argsort(-votes[rows], kind="stable")[:k]]]
    return cache[kw]
