"""Thematic search by channels: plot (HyDE synopsis), themes (Genome tags), tone (critic reviews), audience (SVD).

Each active channel ranks the candidate films; channels are fused with Reciprocal Rank Fusion. Tags are never
translated by embedding: names outside the closed vocabulary go to `unknown_tags`. Every result carries evidence.
All the maths of the channels lives here; the backend only validates and serializes.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ml.engine.catalog import Catalog
from ml.engine.keyword_bridge import (
    _vocab_embeddings,
    bridge_tags,
    is_place,
    keyword_examples,
    keyword_index,
    keyword_scores,
    match_keywords,
    norm_kw,
    stems,
    tag_keyword_map,
)

log = logging.getLogger(__name__)

CHANNELS = ("plot", "lexical", "themes", "tone", "audience", "keywords")
# RRF weights from the automatic channel evaluation (#167): plot is weak, audience is a different notion of "similar"
DEFAULT_WEIGHTS = {"themes": 1.0, "lexical": 1.0, "tone": 1.0, "plot": 0.5, "audience": 0.7, "keywords": 1.0}
SEED_TAGS_K = 8  # top tags of the seeds' real genome signature added to the themes query
RRF_K = 60
REVIEW_MIN_COUNT = 3  # critic reviews needed before a film's mean review embedding is trusted
VOTES_REF = 3000  # votes at which the obscurity damping stops
VOTES_MIN_FACTOR = 0.35
SHARED_TAG_MIN_Z = 0.5
EXCLUDE_Z = 1.0  # a film with a (reliability-weighted) z above this in an excluded tag is filtered out
MAX_MATCHED_TAGS = 5
EVIDENCE_MIN_PCT = 0.95  # a tag is shown as evidence only if the film is in the top 5% of real-genome films for it
THEME_Z_CLIP = 16.0  # catalog clips at 8, which ties dozens of films on sparse tags (e.g. time loop); 16 keeps their order
TIE_BREAK_WEIGHT = 1e-2  # popularity tie-break inside the themes channel (z-sums differ by far more)
THEME_IMPUTED_MIN_R = 0.5  # a tag is used on imputed films only if its out-of-fold Pearson r reaches this
REAL_TAG_MIN_VALUE = 0.5  # raw genome value from which a real film counts as "having" the tag (n_real, dedupe)
_CURATED_TAGS = Path(__file__).resolve().parents[2] / "data" / "curated" / "genome_theme_tags.json"
_RECEPTION_TAGS = Path(__file__).resolve().parents[2] / "data" / "curated" / "reception_tags.json"
_RT_FALLBACK = ("cache", "rt_full", "minilm_agg.npz")
SOFT_TAG_WEIGHT = 0.45


@dataclass
class ThematicIndex:
    tags: tuple[str, ...]  # canonical names (near-duplicates removed); all genome_full tags when the artifact exists
    G: np.ndarray  # (N, K) float16 z-scores (real and imputed groups standardized separately)
    genome_real: np.ndarray  # (N,) bool
    tag_reliability: np.ndarray  # (K,) float32 in [0, 1]
    P: np.ndarray  # (N, 384) float32 centered + L2 plot channel
    P_mean: np.ndarray  # (384,)
    plot_source: str  # "plot_minilm" | "doc_minilm"
    R: np.ndarray | None  # (N, 384) float32 centered + L2 critic-review channel
    R_mean: np.ndarray | None
    has_review: np.ndarray  # (N,) bool
    S: np.ndarray  # (N, 64) float32 L2 svd; zero rows = no data
    has_svd: np.ndarray  # (N,) bool
    reliable_on_imputed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))  # (K,) oof_pearson >= 0.5
    n_real: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))  # (K,) real films with value >= 0.5
    tag_kinds: tuple[str, ...] = ()  # (K,) "theme" | "reception" (MovieLens users' opinions, not facts)
    aliases: dict[str, str] = field(default_factory=dict)  # normalized name -> canonical tag
    col_sorted: dict = field(default_factory=dict, repr=False)  # lazy: tag column -> sorted z of real-genome films
    meta_tags: frozenset | None = field(default=None, repr=False)  # lazy: normalized tags that are not themes
    tag_emb: np.ndarray | None = field(default=None, repr=False)  # lazy: (K, 384) L2 MiniLM embeddings of the tag names
    tag_examples: np.ndarray | None = field(default=None, repr=False)  # lazy: (K, 3) catalog rows, -1 = none
    tag_hub: np.ndarray | None = field(default=None, repr=False)  # lazy: (K,) CSLS hubness of each tag name


def encode_texts(texts: list[str]) -> np.ndarray:
    """Lazy wrapper over the ONNX MiniLM encoder (so importing this module stays light)."""
    from ml.engine.text_encoder_onnx import encode_texts as _enc

    return _enc(texts)


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(n > 1e-9, x / np.maximum(n, 1e-9), 0.0).astype(np.float32)


def _center(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centered + L2 rows, mean over rows that have a vector, has-vector mask). Empty rows stay zero."""
    x = x.astype(np.float32)
    has = np.linalg.norm(x, axis=1) > 0
    mean = x[has].mean(axis=0, dtype=np.float32) if has.any() else np.zeros(x.shape[1], dtype=np.float32)
    out = np.where(has[:, None], x - mean, 0.0)
    return _l2(out), mean.astype(np.float32), has


def _reindex(idx: dict[str, int], n: int, tconsts, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place `arr` rows (labelled by `tconsts`) in catalog order. Returns (matrix, found mask)."""
    out = np.zeros((n, *arr.shape[1:]), dtype=arr.dtype)
    found = np.zeros(n, dtype=bool)
    for src, t in enumerate(tconsts):
        dst = idx.get(str(t))
        if dst is not None:
            out[dst] = arr[src]
            found[dst] = True
    return out, found


def _load_plot(cat: Catalog, data_dir: Path) -> tuple[np.ndarray, str]:
    n = cat.df.height
    base = np.asarray(cat.D, dtype=np.float32) if cat.D is not None and len(cat.D) == n else np.zeros((n, 384), np.float32)
    path = data_dir / "plot_minilm.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as g:
                emb, found = _reindex(cat.idx, n, g["tconst"].tolist(), g["emb"].astype(np.float32))
            # films without a plot embedding fall back to their doc_minilm row (same encoder)
            return np.where(found[:, None], emb, base), "plot_minilm"
        except Exception:  # corrupted artifact: channel degrades to doc_minilm
            log.warning("could not read %s", path, exc_info=True)
    return base, "doc_minilm"


def _load_reviews(cat: Catalog, data_dir: Path) -> np.ndarray | None:
    n = cat.df.height
    for path in (data_dir / "rt_minilm_agg.npz", data_dir.parent.joinpath(*_RT_FALLBACK)):
        if not path.exists():
            continue
        try:
            with np.load(path, allow_pickle=False) as g:
                sums = g["sum_emb"].astype(np.float32)
                cnt = np.asarray(g["cnt"])
                tconsts = g["tconst"].tolist() if "tconst" in g.files else None
            if tconsts is not None:
                sums, _ = _reindex(cat.idx, n, tconsts, sums)
                cnt, _ = _reindex(cat.idx, n, tconsts, cnt)
            elif sums.shape[0] != n:
                log.warning("%s has %d rows, catalog has %d: ignored", path, sums.shape[0], n)
                continue
        except Exception:  # corrupted artifact: try the next location, else the tone channel is off
            log.warning("could not read %s", path, exc_info=True)
            continue
        mean = sums / np.maximum(cnt, 1)[:, None]
        return np.where((cnt >= REVIEW_MIN_COUNT)[:, None], mean, 0.0).astype(np.float32)
    return None


def _norm_tag(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _reception_tags() -> set[str]:
    """Tags that are MovieLens users' opinions, awards or trivia, not thematic facts about the film."""
    out: set[str] = set()
    for path, extract in (
        (_CURATED_TAGS, lambda d: d["dropped_samples"]["rule_b_all"]),
        (_RECEPTION_TAGS, lambda d: d["tags"]),
    ):
        try:
            out |= {_norm_tag(t) for t in extract(json.loads(path.read_text("utf-8")))}
        except Exception:  # missing/odd file: skip that source
            log.warning("could not read %s", path, exc_info=True)
    return out


OPINION_MAX_R = -0.45  # a tag this negatively correlated with the IMDb rating is an opinion ("bad plot"), not a theme


def _quality_negative(cat: Catalog, G: np.ndarray, real: np.ndarray) -> np.ndarray:
    """(K,) bool: tags whose real-genome values correlate with the rating at or below OPINION_MAX_R. The curated list
    only covers the tags that passed the theme selection; this applies the same idea to the whole genome. Only the
    negative side: strongly positive tags are often real themes ("loneliness", "tragedy")."""
    out = np.zeros(G.shape[1], dtype=bool)
    if "average_rating" not in cat.df.columns or not len(G) or G.shape[1] == 0:
        return out
    rows = np.flatnonzero(real)
    r = cat.df["average_rating"].to_numpy().astype(np.float64)[rows]
    ok = ~np.isnan(r)
    if ok.sum() < 200:
        return out
    X = G[rows][ok].astype(np.float32)
    X = X - X.mean(axis=0)
    y = r[ok] - r[ok].mean()
    corr = (X * y[:, None]).sum(axis=0) / np.maximum(np.sqrt((X * X).sum(axis=0)) * np.sqrt((y * y).sum()), 1e-9)
    return corr <= OPINION_MAX_R


def _zscore_groups(vals: np.ndarray, real: np.ndarray, loaded: np.ndarray) -> np.ndarray:
    """Standardize real and imputed films separately (same rule as catalog._load_genome_theme)."""
    z = np.zeros_like(vals, dtype=np.float32)
    real_grp, imp_grp = loaded & real, loaded & ~real
    groups = (real_grp, imp_grp) if real_grp.sum() >= 2 and imp_grp.sum() >= 2 else (loaded,)
    for grp in groups:
        if not grp.any():
            continue
        sub = vals[grp]
        z[grp] = np.clip((sub - sub.mean(axis=0, keepdims=True)) / np.maximum(sub.std(axis=0, keepdims=True), 1e-6), -THEME_Z_CLIP, THEME_Z_CLIP)
    return z


def _load_full_genome(cat: Catalog, data_dir: Path):
    """Read every genome_full tag, dedupe near-duplicates. Returns None when the artifact is missing/unreadable."""
    path = data_dir / "genome_full.npz"
    if not path.exists():
        return None
    n = cat.df.height
    try:
        with np.load(path, allow_pickle=False) as g:
            raw_tags = [str(t) for t in g["tags"].tolist()]
            vals_raw = g["values"].astype(np.float32)
            g_tconst = g["tconst"].tolist()
            has_real_raw = np.asarray(g["has_real"], dtype=bool)
            oof = g["oof_pearson"].astype(np.float32) if "oof_pearson" in g.files else np.ones(len(raw_tags), np.float32)
    except Exception:
        log.warning("could not read %s", path, exc_info=True)
        return None
    vals, loaded = _reindex(cat.idx, n, g_tconst, vals_raw)
    real_a, _ = _reindex(cat.idx, n, g_tconst, has_real_raw)
    real = real_a & loaded
    n_real_all = (vals[real] >= REAL_TAG_MIN_VALUE).sum(axis=0).astype(np.int32)
    # dedupe: same normalized name -> keep the tag with more real films above the threshold
    groups: dict[str, list[int]] = {}
    for j, t in enumerate(raw_tags):
        groups.setdefault(_norm_tag(t), []).append(j)
    keep, aliases = [], {}
    for norm, js in groups.items():
        best = max(js, key=lambda j: (n_real_all[j], -j))
        keep.append(best)
        aliases[norm] = raw_tags[best]
    keep.sort()
    z = _zscore_groups(vals[:, keep], real, loaded)
    return {
        "tags": tuple(raw_tags[j] for j in keep), "G": z.astype(np.float16), "real": real,
        "oof": np.nan_to_num(oof[keep], nan=0.0), "n_real": n_real_all[keep], "aliases": aliases,
    }


def build_thematic_index(cat: Catalog, data_dir: Path) -> ThematicIndex:
    data_dir = Path(data_dir)
    n = cat.df.height
    full = _load_full_genome(cat, data_dir)
    if full is not None:
        tags, G, real = full["tags"], full["G"], full["real"]
        oof = full["oof"]
        rel = oof
        reliable = oof >= THEME_IMPUTED_MIN_R
        n_real = full["n_real"]
        aliases = full["aliases"]
    else:  # no genome_full: fall back to the catalog's curated matrix (reliability unknown -> 1.0)
        tags = tuple(cat.genome_tags)
        G = cat.genome_z if cat.genome_z is not None else np.zeros((n, 0), dtype=np.float16)
        real = (
            cat.df["has_genome"].fill_null(False).to_numpy().astype(bool)
            if "has_genome" in cat.df.columns
            else np.zeros(n, dtype=bool)
        )
        rel = np.ones(len(tags), dtype=np.float32)
        reliable = np.ones(len(tags), dtype=bool)
        n_real = np.zeros(len(tags), dtype=np.int32)
        aliases = {_norm_tag(t): t for t in tags}
    rel = np.clip(np.nan_to_num(rel, nan=1.0), 0.0, 1.0).astype(np.float32)
    reception = _reception_tags()
    bad = _quality_negative(cat, G, real)
    kinds = tuple("reception" if _norm_tag(t) in reception or bad[j] else "theme" for j, t in enumerate(tags))

    P_raw, plot_source = _load_plot(cat, data_dir)
    P, P_mean, _ = _center(P_raw)

    R = R_mean = None
    has_review = np.zeros(n, dtype=bool)
    raw_r = _load_reviews(cat, data_dir)
    if raw_r is not None:
        R, R_mean, has_review = _center(raw_r)

    S = _l2(np.asarray(cat.svd, dtype=np.float32)) if cat.svd is not None else np.zeros((n, 64), np.float32)
    return ThematicIndex(
        tags=tags, G=G, genome_real=real, tag_reliability=rel, P=P, P_mean=P_mean, plot_source=plot_source,
        R=R, R_mean=R_mean, has_review=has_review, S=S, has_svd=np.linalg.norm(S, axis=1) > 0,
        reliable_on_imputed=reliable, n_real=n_real, tag_kinds=kinds, aliases=aliases,
    )


def resolve_tag(ix: ThematicIndex, name: str) -> int | None:
    """Column of `name` (canonical or alias, case/punctuation-insensitive), or None."""
    for j, t in enumerate(ix.tags):
        if t == name:
            return j
    canon = ix.aliases.get(_norm_tag(name))
    return ix.tags.index(canon) if canon in ix.tags else None


def tag_info(ix: ThematicIndex, tag: str) -> dict | None:
    """Metadata of a tag (alias accepted); None if unknown. kind "reception" = users' opinion, not a fact."""
    j = resolve_tag(ix, tag)
    if j is None:
        return None
    return {
        "tag": ix.tags[j],
        "kind": ix.tag_kinds[j] if j < len(ix.tag_kinds) else "theme",
        "reliable_on_imputed": bool(ix.reliable_on_imputed[j]) if j < len(ix.reliable_on_imputed) else True,
        "n_real": int(ix.n_real[j]) if j < len(ix.n_real) else 0,
    }


def tag_percentile(ix: ThematicIndex, i: int, j: int) -> float:
    """Share of real-genome films with a lower z than film `i` in tag column `j` (1.0 = the film has the most)."""
    col = ix.col_sorted.get(j)
    if col is None:
        col = np.sort(ix.G[ix.genome_real, j].astype(np.float32))
        ix.col_sorted[j] = col
    if not len(col):
        return 0.0
    return float(np.searchsorted(col, float(ix.G[i, j]), side="left")) / len(col)


def tag_vocabulary(ix: ThematicIndex, min_reliability: float = 0.0) -> list[str]:
    """Canonical tag names. `min_reliability` filters by oof_pearson; it only matters for imputed films (real films
    use every tag), so the default 0.0 keeps the whole vocabulary."""
    return [t for t, r in zip(ix.tags, ix.tag_reliability) if r >= min_reliability]


def votes_damping(votes: np.ndarray) -> np.ndarray:
    """Smooth log1p(votes) factor in [0.35, 1]: 100 votes ~0.58, 500 ~0.78, 3000+ 1.0."""
    f = np.log1p(np.maximum(votes.astype(np.float32), 0.0)) / np.log1p(float(VOTES_REF))
    return np.clip(f, VOTES_MIN_FACTOR, 1.0).astype(np.float32)


def _query_vec(text: str, mean: np.ndarray) -> np.ndarray | None:
    q = encode_texts([text])[0].astype(np.float32) - mean
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-9 else None


def _safe_query(text: str, mean: np.ndarray) -> np.ndarray | None:
    """Like `_query_vec`, but a missing/broken encoder switches the channel off instead of raising."""
    try:
        return _query_vec(text, mean)
    except (OSError, ImportError, FileNotFoundError):
        log.warning("text encoder unavailable: channel off", exc_info=True)
        return None


def _rank(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1-based ranks over `valid` entries (0 elsewhere)."""
    ranks = np.zeros(len(scores), dtype=np.int32)
    pos = np.flatnonzero(valid)
    order = pos[np.argsort(-scores[pos], kind="stable")]
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ranks


def _as_list(v) -> list:
    if v is None:
        return []
    return v.to_list() if hasattr(v, "to_list") else list(v)


def _people(cat: Catalog, tconst: str) -> set[str]:
    i = cat.idx[tconst]
    people = {str(p) for p in (_as_list(cat.df["director_names"][i])) if p}
    people |= {str(p) for p in cat.cast_by_tconst.get(tconst, ([], None))[0] if p}
    return people


def explain_pair(cat: Catalog, ix: ThematicIndex, a: str, b: str, k: int = 5) -> dict:
    ia, ib = cat.idx[a], cat.idx[b]
    shared: list[dict] = []
    if ix.G.shape[1] and ix.genome_real[ia] and ix.genome_real[ib]:  # shared tags only from real genome data
        za, zb = ix.G[ia].astype(np.float32), ix.G[ib].astype(np.float32)
        m = np.minimum(za, zb)
        for j in np.argsort(-m)[: k * 6]:
            if m[j] < SHARED_TAG_MIN_Z or len(shared) >= k:
                break
            pa, pb = tag_percentile(ix, ia, int(j)), tag_percentile(ix, ib, int(j))
            if min(pa, pb) >= EVIDENCE_MIN_PCT:  # both films are in the top 5% of the tag
                shared.append({"tag": ix.tags[j], "z_a": round(float(za[j]), 3), "z_b": round(float(zb[j]), 3),
                               "pct_a": round(pa, 3), "pct_b": round(pb, 3)})
    tone = None
    if ix.R is not None and ix.has_review[ia] and ix.has_review[ib]:
        tone = round(float(ix.R[ia] @ ix.R[ib]), 4)
    return {
        "shared_tags": shared,
        "shared_people": sorted(_people(cat, a) & _people(cat, b)),
        "tone_similarity": tone,
    }


def _imputed_mask(ix: ThematicIndex) -> np.ndarray:
    return ix.reliable_on_imputed.astype(np.float32) if len(ix.reliable_on_imputed) == len(ix.tags) else np.ones(len(ix.tags), np.float32)


def film_signature(cat: Catalog, ix: ThematicIndex, tconst: str, k: int = 10, include_imputed: bool = False) -> list[dict]:
    i = cat.idx[tconst]
    if not ix.G.shape[1]:
        return []
    real = bool(ix.genome_real[i])
    if not real and not include_imputed:
        return []  # a signature is evidence: imputed films have none
    z = ix.G[i].astype(np.float32)
    # imputed tags rank by how trustworthy the tag is; unreliable ones are dropped
    weight = z if real else z * ix.tag_reliability * _imputed_mask(ix)
    out = []
    for j in np.argsort(-weight):
        if len(out) >= k:
            break
        pct = tag_percentile(ix, i, int(j)) if real else None
        if real and pct < EVIDENCE_MIN_PCT:
            continue
        out.append({"tag": ix.tags[j], "z": round(float(z[j]), 3), "real": real, "pct": round(pct, 3) if pct is not None else None})
    return out


def thematic_search(
    cat: Catalog,
    ix: ThematicIndex,
    *,
    candidates: np.ndarray | None = None,
    plot_text: str | None = None,
    tags: list[str] | None = None,
    soft_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    tone_text: str | None = None,
    seed_tconsts: list[str] | None = None,
    keywords: list[str] | None = None,
    allow_obscure: bool = False,
    limit: int = 10,
    weights: dict[str, float] | None = None,
) -> dict:
    n = cat.df.height
    w_ch = {**DEFAULT_WEIGHTS, **(weights or {})}
    cand = np.arange(n) if candidates is None else np.asarray(candidates, dtype=np.int64)
    imp_mask = _imputed_mask(ix)
    unknown: list[str] = []

    def resolve(names: list[str] | None) -> list[int]:
        out: list[int] = []
        for name in names or []:
            j = resolve_tag(ix, name)
            if j is None:
                if name not in unknown:
                    unknown.append(name)
            elif j not in out:
                out.append(j)
        return out

    pos_j, neg_j = resolve(tags), resolve(exclude_tags)
    soft_j = [j for j in resolve(soft_tags) if j not in pos_j and j not in neg_j]
    seeds = [t for t in dict.fromkeys(seed_tconsts or []) if t in cat.idx]
    seed_rows = [cat.idx[t] for t in seeds]
    # "like X": the seeds' real genome signature is also a themes query (SVD alone finds the same audience, not the same themes)
    for name in seed_theme_tags(cat, ix, seeds, k=SEED_TAGS_K):
        j = resolve_tag(ix, name)
        if j is not None and j not in pos_j and j not in neg_j:
            pos_j.append(j)
            if j in soft_j:
                soft_j.remove(j)

    # per-channel full-length raw scores and rank arrays (0 = not ranked)
    sims: dict[str, np.ndarray] = {}
    ranks: dict[str, np.ndarray] = {}
    in_cand = np.zeros(n, dtype=bool)
    in_cand[cand] = True

    if plot_text and plot_text.strip():
        q = _safe_query(plot_text.strip(), ix.P_mean)
        if q is not None:
            s = ix.P @ q
            sims["plot"] = s
            ranks["plot"] = _rank(s, in_cand & (np.linalg.norm(ix.P, axis=1) > 0))
        try:  # literal words of the synopsis against title, overview, keywords and plot (TF-IDF)
            sl = np.asarray(cat.theme_lexical_similarity(plot_text.strip()), dtype=np.float32)
        except Exception:
            log.warning("lexical channel failed", exc_info=True)
            sl = None
        if sl is not None and sl.shape == (n,) and (sl[in_cand] > 0).any():
            sims["lexical"] = sl
            ranks["lexical"] = _rank(sl, in_cand & (sl > 0))

    excluded = np.zeros(n, dtype=bool)
    if neg_j:
        w_all = np.where(ix.genome_real[:, None], 1.0, (ix.tag_reliability * imp_mask)[None, :])[:, neg_j]
        excluded = (ix.G[:, neg_j].astype(np.float32) * w_all).max(axis=1) > EXCLUDE_Z
    if pos_j or soft_j:
        rel = ix.tag_reliability * imp_mask  # a non-reliable tag contributes 0 on imputed films
        w = np.where(ix.genome_real[:, None], 1.0, rel[None, :]).astype(np.float32)  # (N, K)
        s = np.zeros(n, dtype=np.float32)
        for js, wt in ((pos_j, 1.0), (soft_j, SOFT_TAG_WEIGHT), (neg_j, -1.0)):
            if js:
                s += wt * (ix.G[:, js].astype(np.float32) * w[:, js]).sum(axis=1)
        sims["themes"] = s
        # z-scores of sparse tags saturate at the clip (ties among dozens of films): break ties by popularity
        pop = np.log1p(cat.df["num_votes"].fill_null(0).to_numpy().astype(np.float32)) if "num_votes" in cat.df.columns else np.zeros(n, np.float32)
        ranks["themes"] = _rank(s + TIE_BREAK_WEIGHT * pop / max(float(pop.max()), 1e-9), in_cand & (s > 0))

    if tone_text and tone_text.strip() and ix.R is not None and ix.R_mean is not None and ix.has_review.any():
        q = _safe_query(tone_text.strip(), ix.R_mean)
        if q is not None:
            s = ix.R @ q
            sims["tone"] = s
            # only adds: films without reviews are simply not ranked here and lose nothing
            ranks["tone"] = _rank(s, in_cand & ix.has_review)

    if seed_rows and ix.has_svd[seed_rows].any():
        q = ix.S[[r for r in seed_rows if ix.has_svd[r]]].mean(axis=0)
        nq = float(np.linalg.norm(q))
        if nq > 1e-9:
            s = ix.S @ (q / nq)
            sims["audience"] = s
            valid = in_cand & ix.has_svd
            valid[seed_rows] = False
            ranks["audience"] = _rank(s, valid)

    kx = keyword_index(cat) if keywords else None
    if kx is not None:  # keywords are a signal here, not a filter: a wrong guess only lowers a film, it never removes it
        sk = keyword_scores(kx, n, keywords)
        if (sk[in_cand] > 0).any():
            sims["keywords"] = sk
            ranks["keywords"] = _rank(sk, in_cand & (sk > 0))

    used = [c for c in CHANNELS if c in ranks]
    if not used and not neg_j:
        return {"channels_used": [], "unknown_tags": unknown, "results": []}

    if used:
        rrf = np.zeros(n, dtype=np.float32)
        for c in used:
            r = ranks[c]
            rrf += w_ch[c] * np.where(r > 0, 1.0 / (RRF_K + r), 0.0)
        score = rrf / (sum(w_ch[c] for c in used) / (RRF_K + 1))  # 1.0 = first in every active channel
    else:  # only exclude_tags: order by popularity among the films that are not excluded
        votes = cat.df["num_votes"].fill_null(0).to_numpy().astype(np.float32) if "num_votes" in cat.df.columns else np.ones(n, np.float32)
        rrf = np.log1p(np.maximum(votes, 0.0))
        score = rrf / max(float(rrf.max()), 1e-9)
    if not allow_obscure and "num_votes" in cat.df.columns:
        score = score * votes_damping(cat.df["num_votes"].fill_null(0).to_numpy())
    eligible = in_cand & (rrf > 0) & ~excluded
    if seed_rows:
        eligible[seed_rows] = False
    pos = np.flatnonzero(eligible)
    top = pos[np.argsort(-score[pos], kind="stable")[: max(1, int(limit))]]

    ev_j = pos_j + soft_j
    results = []
    for i in top:
        i = int(i)
        tconst = str(cat.df["tconst"][i])
        matched = []
        if ev_j and ix.genome_real[i]:  # evidence is real data only: imputed films show no matched tags
            z = ix.G[i, ev_j].astype(np.float32)
            for jj in np.flatnonzero(z > 0):
                pct = tag_percentile(ix, i, ev_j[jj])
                if pct >= EVIDENCE_MIN_PCT:
                    matched.append({"tag": ix.tags[ev_j[jj]], "z": round(float(z[jj]), 3), "pct": round(pct, 3), "real": True})
            matched.sort(key=lambda m: (-m["pct"], -m["z"]))
            matched = matched[:MAX_MATCHED_TAGS]
        links = []
        for st in seeds:
            ex = explain_pair(cat, ix, st, tconst)
            if ex["shared_tags"] or ex["shared_people"]:
                links.append({
                    "seed": st,
                    "shared_tags": [t["tag"] for t in ex["shared_tags"]],
                    "shared_people": ex["shared_people"],
                })
        results.append({
            "tconst": tconst,
            "score": round(float(np.clip(score[i], 0.0, 1.0)), 4),
            "channel_ranks": {c: (int(ranks[c][i]) or None) if c in ranks else None for c in CHANNELS},
            "evidence": {
                "matched_tags": matched,
                "plot_similarity": round(float(sims["plot"][i]), 4) if "plot" in sims and ranks["plot"][i] else None,
                "lexical_similarity": round(float(sims["lexical"][i]), 4) if "lexical" in sims and ranks["lexical"][i] else None,
                "tone_similarity": round(float(sims["tone"][i]), 4) if "tone" in sims and ranks["tone"][i] else None,
                "seed_links": links,
                "genome_imputed": bool("themes" in sims and not ix.genome_real[i]),
            },
        })
    return {"channels_used": used, "unknown_tags": unknown, "results": results}


BASE_STAGE_N = 400  # candidates kept by the "like X" stage of the two-stage mode
MAX_EVIDENCE_TAGS = 8
_INITIALS = re.compile(r"\b\w\.")


def _person_names(cat: Catalog) -> set[str]:
    cached = getattr(cat, "_person_names_norm", None)
    if cached is None:
        cached = set()
        for v in cat.df["director_names"].to_list() if "director_names" in cat.df.columns else []:
            cached.update(_norm_tag(p) for p in (v or []))
        for names, _ in cat.cast_by_tconst.values():
            cached.update(_norm_tag(p) for p in names)
        cat._person_names_norm = cached
    return cached


def is_person_tag(cat: Catalog, tag: str) -> bool:
    """Genome tags that name a person (actor, director, author): they say who made it, not what it is about."""
    t = tag.strip()
    if " " not in t:  # "a.i." and one-word tags are not names
        return False
    return len(_INITIALS.findall(t)) >= 2 or _norm_tag(t) in _person_names(cat)  # "c.s. lewis" / a name in the catalog


_META_WORDS = ("oscar", "award", "nominee", "winner")
_META_PREFIX = re.compile(r"^(prequel|sequel|remake|based on)")
_COLLECTION_SUFFIX = re.compile(r"\s+(collection|trilogy|saga|series|franchise)$", re.I)
CAST_SURNAMES_PER_FILM = 5


COLLECTION_MIN_FILMS = 3
STUDIO_MIN_FILMS = 5  # real-genome films of the company needed to trust the tag
STUDIO_MIN_PRECISION = 0.8  # of the N films the tag marks most (N = the company's films), this share must be the company's
STUDIO_MIN_LIFT = 1.0  # mean z of the tag among those films: a studio tag marks (almost) all of its films


def _marks_group(ix: ThematicIndex, j: int, rows: np.ndarray, min_films: int) -> bool:
    """True if tag `j` is (almost) exclusive to the films `rows`: they are enriched in it and, of the N films the tag marks
    most (N = their number, real genome only), at least STUDIO_MIN_PRECISION are theirs. A tag that is an ordinary word
    ("zombies", "comedy") that happens to name a small collection or company fails: other films mark it as much."""
    rows = rows[ix.genome_real[rows]]
    if len(rows) < min_films or float(ix.G[rows, j].astype(np.float32).mean()) < STUDIO_MIN_LIFT:
        return False
    col = np.where(ix.genome_real, ix.G[:, j].astype(np.float32), -np.inf)
    top = np.argpartition(-col, len(rows) - 1)[: len(rows)]
    return float(np.isin(top, rows).mean()) >= STUDIO_MIN_PRECISION


def _collection_tags(cat: Catalog, ix: ThematicIndex, extras) -> set[str]:
    """Normalized tags that are a franchise: a TMDB collection name (minus "Collection"/"Trilogy"...) that the collection's
    films mark exclusively. Without that test a collection called "Zombies" turned the whole zombie theme into meta."""
    by_name: dict[str, list[int]] = {}
    for tc, coll in zip(extras["tconst"].to_list(), extras["collection"].to_list()):
        if coll and tc in cat.idx:
            by_name.setdefault(_norm_tag(_COLLECTION_SUFFIX.sub("", str(coll))), []).append(cat.idx[tc])
    out: set[str] = set()
    for j, tag in enumerate(ix.tags):
        rows = by_name.get(_norm_tag(tag))
        if rows is not None and _marks_group(ix, j, np.unique(rows).astype(np.int64), COLLECTION_MIN_FILMS):
            out.add(_norm_tag(tag))
    return out


def _studio_tags(cat: Catalog, ix: ThematicIndex, extras) -> set[str]:
    """Normalized tags that are production companies ("aardman", "dreamworks", "pixar"): the tag is a whole-word part of a
    company name from film_extras (the data behind the `company` filter) and the films of that company are strongly
    enriched in the tag. The enrichment guards against ordinary words that only happen to be in a company name."""
    words: dict[str, set[str]] = {}
    companies: dict[str, list[int]] = {}
    for tc, comps in zip(extras["tconst"].to_list(), extras["companies"].to_list()):
        row = cat.idx.get(tc)
        for comp in comps or []:
            if row is not None:
                companies.setdefault(str(comp), []).append(row)
    for comp in companies:
        toks = re.findall(r"[a-z0-9]+", comp.lower())
        for t in toks:
            words.setdefault(t, set()).add(comp)
    out: set[str] = set()
    for j, tag in enumerate(ix.tags):
        toks = re.findall(r"[a-z0-9]+", tag.lower())
        if not toks or len(_norm_tag(tag)) < 4 or toks[0] not in words:
            continue
        seq = " ".join(toks)
        if any(f" {seq} " in " " + " ".join(re.findall(r"[a-z0-9]+", comp.lower())) + " "
               and _marks_group(ix, j, np.unique(companies[comp]).astype(np.int64), STUDIO_MIN_FILMS) for comp in words[toks[0]]):
            out.add(_norm_tag(tag))
    return out


def _build_meta_tags(cat: Catalog, ix: ThematicIndex) -> frozenset:
    """Normalized names of tags that do not describe a theme: surnames of directors/main cast, collection names."""
    meta: set[str] = set()
    people: set[str] = set()
    if "director_names" in cat.df.columns:
        for v in cat.df["director_names"].to_list():
            people.update(str(p) for p in (v or []))
    for names, _ in cat.cast_by_tconst.values():
        people.update(str(p) for p in list(names)[:CAST_SURNAMES_PER_FILM])
    tag_norms = {_norm_tag(t) for t in ix.tags}
    for name in people:
        parts = name.split()
        if len(parts) > 1 and _norm_tag(parts[-1]) in tag_norms:  # "spielberg", "kubrick": who made it, not what it is
            meta.add(_norm_tag(parts[-1]))
    try:
        from ml.engine.film_extras import load_extras

        extras = load_extras(cat.data_dir) if cat.data_dir is not None else None
        if extras is not None and not extras.is_empty():
            meta |= _collection_tags(cat, ix, extras) | _studio_tags(cat, ix, extras)
    except Exception:
        log.warning("film_extras unavailable: collection tags are not flagged", exc_info=True)
    return frozenset(meta)


def tag_category(ix: ThematicIndex, tag: str, cat: Catalog | None = None, title: str | None = None) -> str:
    """"theme" for tags that say what a film is about; "meta" for the rest: users' reception, awards, people,
    franchises/titles and continuity (prequel, sequel, remake, based on...). `cat` enables the people/collection
    rules (built once per index); `title` also flags a tag that is part of that film's own title."""
    info = tag_info(ix, tag)
    name = info["tag"] if info else tag
    low, norm = name.lower(), _norm_tag(name)
    if info and info["kind"] == "reception":
        return "meta"
    if any(w in low for w in _META_WORDS) or _META_PREFIX.match(low):
        return "meta"
    if cat is not None:
        if ix.meta_tags is None:
            ix.meta_tags = _build_meta_tags(cat, ix)
        if is_person_tag(cat, name) or norm in ix.meta_tags:
            return "meta"
    if title and len(norm) >= 4 and norm in _norm_tag(title):
        return "meta"
    return "theme"


def seed_theme_tags(cat: Catalog, ix: ThematicIndex, tconsts: list[str], k: int = 12) -> list[str]:
    """Top tags of the mean real-genome signature of the seeds (person tags dropped); [] if no seed has real genome."""
    rows = [cat.idx[t] for t in dict.fromkeys(tconsts) if t in cat.idx and ix.G.shape[1] and ix.genome_real[cat.idx[t]]]
    if not rows:
        return []
    zbar = ix.G[rows].astype(np.float32).mean(axis=0)
    out: list[str] = []
    for j in np.argsort(-zbar):
        if zbar[j] < SHARED_TAG_MIN_Z or len(out) >= k:
            break
        if tag_category(ix, ix.tags[j], cat) == "theme":
            out.append(ix.tags[j])
    return out


def two_stage_search(
    cat: Catalog,
    ix: ThematicIndex,
    *,
    seed_tconsts: list[str] | None = None,
    base_tags: list[str] | None = None,
    refine_tags: list[str] | None = None,
    soft_tags: list[str] | None = None,
    tone_text: str | None = None,
    plot_text: str | None = None,
    exclude_tags: list[str] | None = None,
    candidates: np.ndarray | None = None,
    keywords: list[str] | None = None,
    limit: int = 10,
) -> dict:
    """"Like X but more Y": stage 1 keeps the films sharing X's real themes (themes channel only); stage 2 re-ranks
    inside them by the modifiers (refine tags, tone, plot). A plain RRF would act as OR and lose X's themes."""
    seeds = [t for t in dict.fromkeys(seed_tconsts or []) if t in cat.idx]
    base = list(dict.fromkeys(seed_theme_tags(cat, ix, seeds) + list(base_tags or [])))
    stage1 = thematic_search(cat, ix, candidates=candidates, tags=base, allow_obscure=True, limit=BASE_STAGE_N)
    seed_rows = {cat.idx[t] for t in seeds}
    rows = np.array([cat.idx[r["tconst"]] for r in stage1["results"] if cat.idx[r["tconst"]] not in seed_rows], dtype=np.int64)
    if not len(rows):
        return {"channels_used": [], "unknown_tags": stage1["unknown_tags"], "results": [], "base_tags": base}
    base_ev = {r["tconst"]: r["evidence"]["matched_tags"] for r in stage1["results"]}
    stage2 = thematic_search(
        cat, ix, candidates=rows, tags=refine_tags, soft_tags=soft_tags, exclude_tags=exclude_tags, tone_text=tone_text,
        plot_text=plot_text, keywords=keywords, allow_obscure=True, limit=limit,
    )
    if not stage2["results"]:  # modifiers matched nothing: keep the "like X" order
        stage2 = {**stage2, "results": stage1["results"][:limit], "channels_used": []}
    for r in stage2["results"]:
        merged = {m["tag"]: m for m in base_ev.get(r["tconst"], [])}
        for m in r["evidence"]["matched_tags"]:
            merged.setdefault(m["tag"], m)
        r["evidence"]["matched_tags"] = list(merged.values())[:MAX_EVIDENCE_TAGS]
        r["evidence"]["seed_links"] = [
            {"seed": st, "shared_tags": [t["tag"] for t in ex["shared_tags"]], "shared_people": ex["shared_people"]}
            for st in seeds
            if (ex := explain_pair(cat, ix, st, r["tconst"])) and (ex["shared_tags"] or ex["shared_people"])
        ]
    unknown = list(dict.fromkeys(stage1["unknown_tags"] + stage2["unknown_tags"]))
    return {
        "channels_used": ["themes"] + [c for c in stage2["channels_used"] if c != "themes"] if stage2["channels_used"] else ["themes"],
        "unknown_tags": unknown, "results": stage2["results"], "base_tags": base,
    }


FIND_TAGS_K = 8
FIND_TAGS_MIN_FILMS = 10
# Embedding candidates are scored with CSLS (Conneau et al. 2018): 2 cos(q, t) - r_t, with r_t the mean cosine of the tag to its
# 10 nearest TMDB keywords (a proxy for "queries"). Hub tags (glbt, dancing, las vegas...) sit near everything and are pushed down.
# Concepts without a tag ("double", "doppelganger") top out around 0.55, real neighbours reach 0.6-0.9; the window is twice
# the old 0.15 cosine window because CSLS has twice the slope.
FIND_TAGS_MIN_CSLS = 0.4  # safety floor for embedding candidates (it was 0.55: "illusion" lost its neighbours at 0.52)
FIND_TAGS_WINDOW = 0.3  # relative cut: within this of the best embedding-only candidate of the concept
FIND_SRC_W = {"text": 1.0, "embedding": 0.995, "tmdb": 0.5}  # rank fusion: text and embedding interleave; the bridge fills what is left
HUB_K = 10
KW_EXACT_MIN_FILMS = 20  # the concept IS a TMDB keyword carried by at least this many films...
SEMANTIC_STRONG_CSLS = 0.6  # ...and the encoder offers nothing solid for its name (no text match, best CSLS below this): the meaning
                            # lives in the keyword (doppelganger: 57 films, best CSLS ~0.55), so its bridge weighs as much as the embedding
BRIDGE_MIN_CSLS = 0.0  # a TMDB-bridged tag also needs some semantic closeness to the concept: co-occurrence is not meaning
                       # (betrayal -> guns, hitman at -0.2; good bridges: vengeance 0.79, caper 0.29, con men 0.41)
NO_TAG_HINT = "no matching tag; describe it in plot_description"

READING_POOL = 15  # theme candidates examined for readings
READING_CUT = 0.7  # average-linkage cut on distance 1 - r: groups whose tags correlate under ~0.3 stay apart
READING_TOP = 3  # a single tag forms a reading only if it is among the pool's top candidates and did not come only from the embedding
READING_MAX_BETWEEN = 0.2  # mean r between two readings must stay below this (different meanings: about 0 +- 0.1)
MAX_READINGS = 3
READING_TAGS = 4
READING_EXAMPLES = 3
_TAG_EMB_LOCK = threading.Lock()


def _tag_texts(cat: Catalog | None, ix: ThematicIndex) -> list[str]:
    """What the encoder reads for each tag: the name plus the 3 TMDB keywords with the highest lift in its films, so that a
    tag the encoder does not know ("glbt") lands near "gay", "lesbian", "lgbt". The displayed name is untouched."""
    kx = keyword_index(cat) if cat is not None else None
    if kx is None:
        return list(ix.tags)
    try:
        tag_keyword_map(kx, ix, cat, lambda t: tag_category(ix, t, cat) == "theme" and not is_place(t))
    except Exception:
        log.warning("tag keywords unavailable: tags embedded by name only", exc_info=True)
        return list(ix.tags)
    top = kx.tag_top or {}
    return [f"{t}: {', '.join(top[t])}" if top.get(t) else t for t in ix.tags]


def _tag_embeddings(ix: ThematicIndex, cat: Catalog | None = None) -> np.ndarray:
    with _TAG_EMB_LOCK:
        cached = ix.tag_emb
    if cached is None:
        cached = _l2(np.asarray(encode_texts(_tag_texts(cat, ix)), dtype=np.float32))
        with _TAG_EMB_LOCK:
            if ix.tag_emb is None:
                ix.tag_emb = cached
            cached = ix.tag_emb
    return cached


def _tag_hubness(cat: Catalog, ix: ThematicIndex, kx) -> np.ndarray:
    """(K,) r_t of CSLS: mean cosine of each tag to its HUB_K nearest TMDB keywords (other tags if the catalog has none).
    Computed once from the data alone and cached on the index; it never depends on earlier searches."""
    with _TAG_EMB_LOCK:
        hub = ix.tag_hub
    if hub is None:
        emb = _tag_embeddings(ix, cat)
        other = None
        if kx is not None:
            try:
                other = _vocab_embeddings(kx, cat, encode_texts)[1]
            except Exception:
                log.warning("keyword embeddings unavailable: hubness from the tags themselves", exc_info=True)
        if other is None or not len(other):
            other, self_ = emb, True
        else:
            self_ = False
        sim = emb @ np.asarray(other, dtype=np.float32).T
        if self_:
            np.fill_diagonal(sim, -1.0)
        hub = np.sort(sim, axis=1)[:, -HUB_K:].mean(axis=1).astype(np.float32) if sim.shape[1] else np.zeros(len(emb), np.float32)
        with _TAG_EMB_LOCK:
            ix.tag_hub = hub
    return hub


def _stem_slice_match(short_stems: list[str], short_raw: list[str], long_stems: list[str], long_raw: list[str]) -> bool:
    """True when `short_stems` is a contiguous slice of `long_stems` without short-stem length collisions."""
    m = len(short_stems)
    if not m or m > len(long_stems):
        return False
    for i in range(len(long_stems) - m + 1):
        if long_stems[i : i + m] != short_stems:
            continue
        if all(len(st) > 4 or abs(len(wc) - len(wt)) < 3 for st, wc, wt in zip(short_stems, short_raw, long_raw[i : i + m])):
            return True
    return False


def _text_match(concept: str, tag: str, aliases: dict[str, str]) -> float:
    """0..1: exact name/alias 1.0, one contains the other as whole words (compared by Snowball stem) 0.6, else 0."""
    c, t = _norm_tag(concept), _norm_tag(tag)
    if not c or not t:
        return 0.0
    if c == t or aliases.get(c) == tag:
        return 1.0
    if min(len(c), len(t)) < 4:
        return 0.0
    raw_c = [w for w in re.findall(r"[a-z0-9]+", norm_kw(concept)) if len(w) >= 2]
    raw_t = [w for w in re.findall(r"[a-z0-9]+", norm_kw(tag)) if len(w) >= 2]
    sc, st = stems(concept), stems(tag)
    if _stem_slice_match(sc, raw_c, st, raw_t) or _stem_slice_match(st, raw_t, sc, raw_c):
        return 0.6
    return 0.0  # sharing a single word is not enough ("time travel" is not "waste of time"): whole-phrase containment only


def _title_year(cat: Catalog, i: int) -> str:
    y = cat.df["year"][i]
    return f"{cat.df['title'][i]} ({int(y)})" if y is not None else str(cat.df["title"][i])


def _votes_arr(cat: Catalog) -> np.ndarray:
    return cat.df["num_votes"].fill_null(0).to_numpy().astype(np.float64) if "num_votes" in cat.df.columns else np.zeros(cat.df.height)


def tag_examples(cat: Catalog, ix: ThematicIndex, j: int, k: int = 3) -> list[str]:
    """Titles that show what a genome tag means here: the highest-z real-genome films among the well-known ones
    (votes >= p75 of real-genome films). Computed once for all tags."""
    with _TAG_EMB_LOCK:
        ex = ix.tag_examples
    if ex is None:
        votes = _votes_arr(cat)
        real = np.flatnonzero(ix.genome_real)
        pool = real[votes[real] >= np.percentile(votes[real], 75)] if len(real) else real
        ex = np.full((len(ix.tags), 3), -1, dtype=np.int64)
        if len(pool):
            sub = ix.G[pool].astype(np.float32)
            kk = min(3, len(pool))
            top = np.argpartition(-sub, kk - 1, axis=0)[:kk]  # (kk, K)
            for c in range(len(ix.tags)):
                order = top[np.argsort(-sub[top[:, c], c], kind="stable"), c]
                ex[c, :kk] = pool[order]
        with _TAG_EMB_LOCK:
            ix.tag_examples = ex
    return [_title_year(cat, int(i)) for i in ex[j][:k] if i >= 0]


def _rrf_merge(lists: list[tuple[float, list[dict]]]) -> list[dict]:
    """Rank-based fusion of per-source candidate lists (already sorted best first; weights break ties between sources):
    no source can push the others out of a cut, and their score scales never meet."""
    fused: dict[str, tuple[float, dict]] = {}
    for w, items in lists:
        for r, x in enumerate(items, 1):
            prev, first = fused.get(x["tag"], (0.0, x))
            fused[x["tag"]] = (prev + w / (RRF_K + r), first)
    return [x for _, x in sorted(fused.values(), key=lambda t: -t[0])]


def tag_readings(cat: Catalog, ix: ThematicIndex, pool: list[dict]) -> list[dict] | None:
    """Different readings of an ambiguous concept. The tags of one meaning move together in the real genome (0.4-0.9
    correlation) and those of different meanings do not (about 0 +- 0.1), so the theme tags of `pool` are clustered
    (average linkage, distance 1 - Pearson r over real-genome films) and cut at READING_CUT. A group counts if it has
    >= 2 tags or its tag is in the pool's top READING_TOP; >= 2 groups that are really apart (mean r between them
    < READING_MAX_BETWEEN) are readings. None when the concept reads one way."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    cand = [x for x in pool if x.get("kind", "theme") == "theme"]
    if len(cand) < 3:
        return None
    js = [ix.tags.index(x["tag"]) for x in cand]
    real = np.flatnonzero(ix.genome_real)
    if len(real) < 50:
        return None
    X = ix.G[np.ix_(real, js)].astype(np.float32)
    corr = np.nan_to_num(np.corrcoef(X, rowvar=False))
    np.fill_diagonal(corr, 1.0)
    labels = fcluster(linkage(squareform(np.clip(1.0 - corr, 0.0, 2.0), checks=False), method="average"), READING_CUT, criterion="distance")
    groups = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    groups = [g for g in groups if len(g) >= 2 or (g[0] < READING_TOP and cand[g[0]].get("match") != "embedding")]
    if len(groups) < 2:
        return None
    groups.sort(key=lambda g: int(g.min()))
    groups = groups[:MAX_READINGS]
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            if float(corr[np.ix_(groups[a], groups[b])].mean()) >= READING_MAX_BETWEEN:
                return None
    votes = _votes_arr(cat)[real]
    well_known = votes >= np.percentile(votes, 75)
    out = []
    for g in groups:
        score = X[:, g].mean(axis=1)
        score = np.where(well_known, score, -np.inf)
        top = np.argsort(-score, kind="stable")[:READING_EXAMPLES]
        out.append({"tags": [cand[i]["tag"] for i in g][:READING_TAGS],
                    "examples": [_title_year(cat, int(real[i])) for i in top if np.isfinite(score[i])]})
    return out


def find_tags(cat: Catalog, ix: ThematicIndex, concepts: list[str], k: int = FIND_TAGS_K) -> list[dict]:
    """Candidate genome tags for each free-text concept: text matches, TMDB-keyword bridges and embedding neighbours,
    fused by rank so that none hides the others. They are only candidates (embeddings alone confuse "doppelganger" ->
    glbt): the LLM picks. Person tags are never offered. A concept whose candidates split into unrelated groups of tags
    also returns `readings`."""
    concepts = [c.strip() for c in concepts if c and c.strip()]
    if not concepts or not ix.tags:
        return [{"concept": c, "candidates": [], "hint": NO_TAG_HINT} for c in concepts]
    has_encoder = True
    try:
        emb = _tag_embeddings(ix, cat)
        qv = _l2(np.asarray(encode_texts(concepts), dtype=np.float32))
    except (OSError, ImportError, FileNotFoundError):
        log.warning("text encoder unavailable: find_tags uses text matches only", exc_info=True)
        has_encoder = False
        emb, qv = np.zeros((len(ix.tags), 384), np.float32), np.zeros((len(concepts), 384), np.float32)
    meta = np.array([tag_category(ix, t, cat) == "meta" for t in ix.tags])
    place = np.array([is_place(t) for t in ix.tags])  # where a film is set says nothing about its theme (unless named exactly)
    # a tag with only a handful of real-genome films (n_real known, < FIND_TAGS_MIN_FILMS) has no evidence: only an exact name offers it
    thin = (ix.n_real > 0) & (ix.n_real < FIND_TAGS_MIN_FILMS) if len(ix.n_real) == len(ix.tags) else np.zeros(len(ix.tags), bool)
    out = []
    kx = keyword_index(cat)
    top_kws: dict[str, list[str]] = {}
    if kx is not None:
        try:
            tag_keyword_map(kx, ix, cat, lambda t: tag_category(ix, t, cat) == "theme" and not is_place(t))
            top_kws = kx.tag_top or {}
        except Exception:
            log.warning("tag_top unavailable", exc_info=True)
    try:
        hub = _tag_hubness(cat, ix, kx) if has_encoder else np.zeros(len(ix.tags), np.float32)
    except (OSError, ImportError, FileNotFoundError):
        hub = np.zeros(len(ix.tags), np.float32)
    info = lambda t: tag_info(ix, t) or {}
    pool_n = max(k, READING_POOL)
    for c, q in zip(concepts, qv):
        cos = emb @ q
        text = np.array([_text_match(c, t, ix.aliases) for t in ix.tags], dtype=np.float32)
        csls = 2.0 * cos - hub
        score = np.where(text > 0, cos + 0.5 * text, csls)
        # embedding-only candidates: close enough in absolute terms and to the best one, else the concept has no tag
        emb_ok = has_encoder & ~meta & ~place & ~thin & (text == 0) & (csls >= FIND_TAGS_MIN_CSLS)
        best = float(csls[emb_ok].max()) if emb_ok.any() else 0.0
        emb_ok &= csls >= best - FIND_TAGS_WINDOW
        ok = (~meta & (text > 0) & (~place | (text >= 1.0))) | emb_ok
        by_src: dict[str, list[dict]] = {"text": [], "embedding": [], "tmdb": []}
        for j in np.argsort(-score):
            if ok[j] and len(by_src["text" if text[j] > 0 else "embedding"]) < pool_n:
                info_j = info(ix.tags[j])
                by_src["text" if text[j] > 0 else "embedding"].append({
                    "tag": ix.tags[j], "n_real": info_j.get("n_real", 0), "kind": info_j.get("kind", "theme"),
                    "reliable_on_imputed": info_j.get("reliable_on_imputed", True), "score": round(float(score[j]), 3),
                    "match": "text" if text[j] > 0 else "embedding", "j": int(j)})
        entry: dict = {}
        keyword_is_concept = False
        if kx is not None:  # TMDB keywords: bridge to genome tags the name alone does not reach
            kws = match_keywords(kx, cat, c, q, encode_texts)
            votes = _votes_arr(cat)
            entry["keywords"] = [{"keyword": kx.display[k_], "n_films": kx.n(k_),
                                  "examples": [_title_year(cat, i) for i in keyword_examples(kx, votes, k_)]} for k_ in kws]
            name_kw = norm_kw(c)
            sem = csls[~meta & ~place & ~thin & (text == 0)]
            keyword_is_concept = (name_kw in kws and kx.n(name_kw) >= KW_EXACT_MIN_FILMS and not (text > 0).any()
                                  and (not len(sem) or float(sem.max()) < SEMANTIC_STRONG_CSLS))
            min_csls = -np.inf if not has_encoder else BRIDGE_MIN_CSLS  # keep semantic floor when encoder is available
            bridged = bridge_tags(kx, ix, cat, kws, lambda t: tag_category(ix, t, cat) == "theme" and not is_place(t) and not thin[ix.tags.index(t)]
                                 and csls[ix.tags.index(t)] >= min_csls)
            by_src["tmdb"] = [{"tag": b["tag"], "n_real": info(b["tag"]).get("n_real", 0), "kind": info(b["tag"]).get("kind", "theme"),
                               "reliable_on_imputed": info(b["tag"]).get("reliable_on_imputed", True), "score": b["lift"], "match": "tmdb",
                               "j": ix.tags.index(b["tag"])} for b in bridged]
        w_tmdb = FIND_SRC_W["embedding"] if kx is not None and keyword_is_concept else FIND_SRC_W["tmdb"]
        pool = _rrf_merge([(FIND_SRC_W["text"], by_src["text"]), (w_tmdb, by_src["tmdb"]),
                           (FIND_SRC_W["embedding"], by_src["embedding"])])[:pool_n]
        readings = tag_readings(cat, ix, pool) if len(pool) >= 3 else None
        cands = pool[:k]
        for x in cands:
            x["examples"] = tag_examples(cat, ix, x["j"])
            if top_kws.get(x["tag"]):
                x["clues"] = list(top_kws[x["tag"]][:3])
        for x in pool:
            x.pop("j", None)
        entry = {"concept": c, "candidates": cands, **({"readings": readings} if readings else {}), **entry}
        if not cands:
            entry["hint"] = NO_TAG_HINT if not entry.get("keywords") else NO_TAG_HINT + "; or filter with keywords"
        out.append(entry)
    return out


AUDIENCE_MIN_VOTES = 25000  # ~p65 of the catalog: at 5000 (~p50) Star Wars still got "The Big Fat Stone" and "Selfiee" (SVD noise with 8k-15k votes)


def audience_neighbors(ix: ThematicIndex, i: int, k: int = 5, votes: np.ndarray | None = None) -> list[int]:
    """Rows closest to film `i` in SVD (audience) space, itself excluded; [] if the film has no SVD.
    With `votes`, films under AUDIENCE_MIN_VOTES are skipped."""
    if not ix.has_svd[i]:
        return []
    s = ix.S @ ix.S[i]
    s[~ix.has_svd] = -1.0
    if votes is not None:
        s[np.asarray(votes) < AUDIENCE_MIN_VOTES] = -1.0
    return [int(j) for j in np.argsort(-s) if j != i and s[j] > -1.0][:k]
