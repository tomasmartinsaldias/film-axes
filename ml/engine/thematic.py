"""Thematic search by channels: plot (HyDE synopsis), themes (Genome tags), tone (critic reviews), audience (SVD).

Each active channel ranks the candidate films; channels are fused with Reciprocal Rank Fusion. Tags are never
translated by embedding: names outside the closed vocabulary go to `unknown_tags`. Every result carries evidence.
All the maths of the channels lives here; the backend only validates and serializes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml.engine.catalog import Catalog

log = logging.getLogger(__name__)

CHANNELS = ("plot", "themes", "tone", "audience")
RRF_K = 60
REVIEW_MIN_COUNT = 3  # critic reviews needed before a film's mean review embedding is trusted
VOTES_REF = 3000  # votes at which the obscurity damping stops
VOTES_MIN_FACTOR = 0.35
SHARED_TAG_MIN_Z = 0.5
EXCLUDE_Z = 1.0  # a film with a (reliability-weighted) z above this in an excluded tag is filtered out
MAX_MATCHED_TAGS = 5
_RT_FALLBACK = ("cache", "rt_full", "minilm_agg.npz")


@dataclass
class ThematicIndex:
    tags: tuple[str, ...]
    G: np.ndarray  # (N, K) float16 z-scores == cat.genome_z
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


def build_thematic_index(cat: Catalog, data_dir: Path) -> ThematicIndex:
    data_dir = Path(data_dir)
    n = cat.df.height
    tags = tuple(cat.genome_tags)
    G = cat.genome_z if cat.genome_z is not None else np.zeros((n, 0), dtype=np.float16)

    real = (
        cat.df["has_genome"].fill_null(False).to_numpy().astype(bool)
        if "has_genome" in cat.df.columns
        else np.zeros(n, dtype=bool)
    )
    rel = np.ones(len(tags), dtype=np.float32)
    gpath = data_dir / "genome_full.npz"
    if gpath.exists() and tags:
        try:
            with np.load(gpath, allow_pickle=False) as g:
                g_tconst, g_real = g["tconst"].tolist(), np.asarray(g["has_real"], dtype=bool)
                real_aligned, found = _reindex(cat.idx, n, g_tconst, g_real)
                new_real = np.where(found, real_aligned, False)
                new_rel = rel
                if "oof_pearson" in g.files:
                    by_name = dict(zip((str(t) for t in g["tags"].tolist()), g["oof_pearson"].astype(np.float32).tolist()))
                    new_rel = np.array([by_name.get(t, 1.0) for t in tags], dtype=np.float32)
            real, rel = new_real, new_rel
        except Exception:  # corrupted artifact: keep the defaults (has_genome column, reliability 1.0)
            log.warning("could not read %s", gpath, exc_info=True)
    rel = np.clip(np.nan_to_num(rel, nan=1.0), 0.0, 1.0).astype(np.float32)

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
    )


def tag_vocabulary(ix: ThematicIndex, min_reliability: float = 0.0) -> list[str]:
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
    if ix.G.shape[1]:
        za, zb = ix.G[ia].astype(np.float32), ix.G[ib].astype(np.float32)
        m = np.minimum(za, zb)
        for j in np.argsort(-m)[:k]:
            if m[j] >= SHARED_TAG_MIN_Z:
                shared.append({"tag": ix.tags[j], "z_a": round(float(za[j]), 3), "z_b": round(float(zb[j]), 3)})
    tone = None
    if ix.R is not None and ix.has_review[ia] and ix.has_review[ib]:
        tone = round(float(ix.R[ia] @ ix.R[ib]), 4)
    return {
        "shared_tags": shared,
        "shared_people": sorted(_people(cat, a) & _people(cat, b)),
        "tone_similarity": tone,
    }


def film_signature(cat: Catalog, ix: ThematicIndex, tconst: str, k: int = 10) -> list[dict]:
    i = cat.idx[tconst]
    if not ix.G.shape[1]:
        return []
    z = ix.G[i].astype(np.float32)
    real = bool(ix.genome_real[i])
    weight = z if real else z * ix.tag_reliability  # imputed tags rank by how trustworthy the tag is
    return [{"tag": ix.tags[j], "z": round(float(z[j]), 3), "real": real} for j in np.argsort(-weight)[:k]]


def thematic_search(
    cat: Catalog,
    ix: ThematicIndex,
    *,
    candidates: np.ndarray | None = None,
    plot_text: str | None = None,
    tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    tone_text: str | None = None,
    seed_tconsts: list[str] | None = None,
    allow_obscure: bool = False,
    limit: int = 10,
) -> dict:
    n = cat.df.height
    cand = np.arange(n) if candidates is None else np.asarray(candidates, dtype=np.int64)
    tag_pos = {t: j for j, t in enumerate(ix.tags)}
    unknown: list[str] = []

    def resolve(names: list[str] | None) -> list[int]:
        out: list[int] = []
        for name in names or []:
            j = tag_pos.get(name)
            if j is None:
                if name not in unknown:
                    unknown.append(name)
            elif j not in out:
                out.append(j)
        return out

    pos_j, neg_j = resolve(tags), resolve(exclude_tags)
    seeds = [t for t in dict.fromkeys(seed_tconsts or []) if t in cat.idx]
    seed_rows = [cat.idx[t] for t in seeds]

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

    excluded = np.zeros(n, dtype=bool)
    if neg_j:
        w_all = np.where(ix.genome_real[:, None], 1.0, ix.tag_reliability[None, :])[:, neg_j]
        excluded = (ix.G[:, neg_j].astype(np.float32) * w_all).max(axis=1) > EXCLUDE_Z
    if pos_j:
        rel = ix.tag_reliability
        w = np.where(ix.genome_real[:, None], 1.0, rel[None, :]).astype(np.float32)  # (N, K)
        s = np.zeros(n, dtype=np.float32)
        for js, sign in ((pos_j, 1.0), (neg_j, -1.0)):
            if js:
                s += sign * (ix.G[:, js].astype(np.float32) * w[:, js]).sum(axis=1)
        sims["themes"] = s
        ranks["themes"] = _rank(s, in_cand & (s > 0))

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

    used = [c for c in CHANNELS if c in ranks]
    if not used and not neg_j:
        return {"channels_used": [], "unknown_tags": unknown, "results": []}

    if used:
        rrf = np.zeros(n, dtype=np.float32)
        for c in used:
            r = ranks[c]
            rrf += np.where(r > 0, 1.0 / (RRF_K + r), 0.0)
        score = rrf / (len(used) / (RRF_K + 1))  # 1.0 = first in every active channel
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

    results = []
    for i in top:
        i = int(i)
        tconst = str(cat.df["tconst"][i])
        matched = []
        if pos_j:
            z = ix.G[i, pos_j].astype(np.float32)
            for jj in np.argsort(-z)[:MAX_MATCHED_TAGS]:
                if z[jj] > 0:
                    matched.append({"tag": ix.tags[pos_j[jj]], "z": round(float(z[jj]), 3), "real": bool(ix.genome_real[i])})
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
                "tone_similarity": round(float(sims["tone"][i]), 4) if "tone" in sims and ranks["tone"][i] else None,
                "seed_links": links,
                "genome_imputed": bool("themes" in sims and not ix.genome_real[i]),
            },
        })
    return {"channels_used": used, "unknown_tags": unknown, "results": results}
