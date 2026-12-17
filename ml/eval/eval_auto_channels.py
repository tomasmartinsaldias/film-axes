"""Automatic, general evaluation of the thematic-search channels (no hand-written queries).

Eval 1 - known-item search: the query is a critic review of a film (never containing its title or people names);
the target is that film. Tone uses leave-one-out (the review is removed from the film's own tone vector).
Eval 2 - tag recovery: the query is a Genome tag name; the ground truth is the top 30 films by REAL genome value.
Only text channels are scored (plus a trivial "oracle" themes channel for reference).

Channels: plot_doc (doc_minilm), plot_alt (plot_minilm.npz[.off]), lexical (TF-IDF), tone (critic reviews) and
weighted RRF fusions over a grid of weights {0, 0.5, 1}. Seed 17. Candidate pool: num_votes >= 5000.

Usage:
    python -m ml.eval.eval_auto_channels --data-dir C:/dev/austral/film-axes/data/artifacts --out-dir reports
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

SEED = 17
MIN_VOTES = 5000
RRF_K = 60
N_REVIEWS = 600
N_TAGS = 200
REVIEW_WORDS = (15, 60)
GT_SIZE = 30
MIN_TAG_FILMS = 30
LEAK_TOP = 12  # build_doc_text writes the top-12 genome tags of each film into doc_minilm
TONE_MIN = 3
WEIGHT_VALUES = (0.0, 0.5, 1.0)
TEXT_CHANNELS = ("plot", "lexical", "tone")
REPORT_BASENAME = "eval_auto_channels"

# words that make a review purely evaluative (opinion, no content); a review with >= 2 of them is dropped
EVALUATIVE = {
    "masterpiece", "boring", "awful", "terrible", "brilliant", "great", "greatest", "worst", "best", "fun",
    "enjoyable", "disappointing", "disappointment", "amazing", "wonderful", "excellent", "mediocre", "overrated",
    "underrated", "dull", "stunning", "superb", "fantastic", "horrible", "bad", "good", "love", "loved", "hate",
    "hated", "perfect", "flawed", "mess", "waste", "gem", "classic", "recommend", "recommended", "rating",
    "stars", "star", "entertaining", "forgettable", "charming", "delightful", "impressive", "weak", "strong",
}


# ----------------------------------------------------------------------------- pure helpers

def fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))


def _word_re(phrase: str) -> re.Pattern | None:
    p = fold(phrase).strip()
    return re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])") if p else None


def mentions_any(text: str, names: list[str]) -> bool:
    """True if `text` contains any full name or (for people) a surname of >= 4 letters, as whole words."""
    t = fold(text)
    for name in names:
        rx = _word_re(name)
        if rx is not None and rx.search(t):
            return True
    return False


def person_names(people: list[str]) -> list[str]:
    out: list[str] = []
    for p in people:
        p = str(p).strip()
        if not p:
            continue
        out.append(p)
        last = fold(p).split()[-1] if p.split() else ""
        if len(last) >= 4:
            out.append(last)
    return out


def is_descriptive(text: str, max_evaluative: int = 1) -> bool:
    toks = re.findall(r"[a-z']+", fold(text))
    return sum(1 for t in toks if t in EVALUATIVE) <= max_evaluative


def word_count(text: str) -> int:
    return len(str(text).split())


def rank_matrix(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Row-wise 1-based ranks (descending score) over valid entries; 0 where invalid. (nq, M) int32."""
    s = np.where(valid, scores, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    ranks = np.zeros(s.shape, dtype=np.int32)
    pos = np.arange(1, s.shape[1] + 1, dtype=np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(pos, s.shape).copy(), axis=1)
    return np.where(valid, ranks, 0).astype(np.int32)


def rrf_scores(ranks: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted reciprocal-rank fusion. A rank of 0 (not ranked by that channel) contributes nothing."""
    out = None
    for c, w in weights.items():
        if w <= 0 or c not in ranks:
            continue
        r = ranks[c]
        term = np.where(r > 0, w / (RRF_K + r), 0.0).astype(np.float32)
        out = term if out is None else out + term
    if out is None:
        any_r = next(iter(ranks.values()))
        out = np.zeros(any_r.shape, dtype=np.float32)
    return out


def target_ranks(scores: np.ndarray, target_col: np.ndarray) -> np.ndarray:
    """Rank (1-based, ties averaged) of the target in each row; inf when its score is not > 0."""
    t = scores[np.arange(len(scores)), target_col]
    greater = (scores > t[:, None]).sum(axis=1)
    equal = (scores == t[:, None]).sum(axis=1)
    rk = 1.0 + greater + 0.5 * (equal - 1)
    return np.where(t > 0, rk, np.inf)


def known_item_metrics(ranks: np.ndarray) -> dict:
    r = np.asarray(ranks, dtype=float)
    return {
        "n": int(len(r)),
        "hit@1": float((r <= 1).mean()),
        "hit@10": float((r <= 10).mean()),
        "hit@50": float((r <= 50).mean()),
        "mrr": float(np.where(np.isfinite(r), 1.0 / r, 0.0).mean()),
    }


def set_metrics(scores: np.ndarray, valid: np.ndarray, truth: list[np.ndarray]) -> dict:
    """precision@10, nDCG@30 (binary gain) and MRR per query, averaged. `truth[i]` = column indices."""
    p10, ndcg, mrr = [], [], []
    disc = 1.0 / np.log2(np.arange(2, GT_SIZE + 2))
    for i in range(len(scores)):
        s = np.where(valid[i], scores[i], -np.inf)
        s = np.where(s > 0, s, -np.inf)  # score 0 = channel has no opinion
        top = np.argsort(-s, kind="stable")[:GT_SIZE]
        top = top[np.isfinite(s[top])]
        rel = np.isin(top, truth[i])
        p10.append(rel[:10].sum() / 10.0)
        ideal = disc[: min(len(truth[i]), GT_SIZE)].sum()
        ndcg.append(float((rel * disc[: len(rel)]).sum() / ideal) if ideal > 0 else 0.0)
        hit = np.flatnonzero(rel)
        mrr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return {"n": len(scores), "p@10": float(np.mean(p10)), "ndcg@30": float(np.mean(ndcg)), "mrr": float(np.mean(mrr))}


def weight_grid(channels: tuple[str, ...] = TEXT_CHANNELS) -> list[dict[str, float]]:
    out = []
    for combo in itertools.product(WEIGHT_VALUES, repeat=len(channels)):
        if sum(combo) > 0:
            out.append(dict(zip(channels, combo)))
    return out


def wlabel(w: dict[str, float]) -> str:
    return " ".join(f"{k}={v:g}" for k, v in w.items())


def pick_recommended(grid_rows: list[dict], best_single_ndcg: float, tol: float = 0.05) -> dict | None:
    """Best fusion on eval 1 (MRR) whose eval-2 nDCG@30 is within `tol` (relative) of the best single channel."""
    for row in sorted(grid_rows, key=lambda r: -r["eval1"]["mrr"]):
        if row["eval2"]["ndcg@30"] >= (1.0 - tol) * best_single_ndcg:
            return row
    return None


# ----------------------------------------------------------------------------- data

def _center_l2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from ml.engine.thematic import _center

    c, mean, _ = _center(x)
    return c, mean


def load_context(data_dir: Path):
    os.environ["DATA_DIR"] = str(data_dir)  # the ONNX encoder reads it at first use
    from ml.engine.catalog import load_catalog
    from ml.engine.thematic import _reindex, build_thematic_index

    cat = load_catalog(data_dir)
    ix = build_thematic_index(cat, data_dir)
    n = cat.df.height
    alt = None
    for name in ("plot_minilm.npz", "plot_minilm.npz.off"):
        p = data_dir / name
        if p.exists():
            with np.load(p, allow_pickle=False) as g:
                emb, found = _reindex(cat.idx, n, g["tconst"].tolist(), g["emb"].astype(np.float32))
            P_alt, mean_alt = _center_l2(np.where(found[:, None], emb, 0.0))
            alt = {"P": P_alt, "mean": mean_alt, "valid": np.linalg.norm(P_alt, axis=1) > 0, "file": name}
            break
    sums = cnt = None
    for p in (data_dir / "rt_minilm_agg.npz", data_dir.parent.joinpath("cache", "rt_full", "minilm_agg.npz")):
        if p.exists():
            with np.load(p, allow_pickle=False) as g:
                s, c, tc = g["sum_emb"].astype(np.float32), np.asarray(g["cnt"]), g["tconst"].tolist()
            sums, _ = _reindex(cat.idx, n, tc, s)
            cnt, _ = _reindex(cat.idx, n, tc, c)
            break
    return cat, ix, alt, sums, cnt


def load_raw_genome(cat, data_dir: Path):
    from ml.engine.thematic import _reindex

    n = cat.df.height
    with np.load(data_dir / "genome_full.npz", allow_pickle=False) as g:
        tags = [str(t) for t in g["tags"].tolist()]
        vals, found = _reindex(cat.idx, n, g["tconst"].tolist(), g["values"].astype(np.float32))
        real, _ = _reindex(cat.idx, n, g["tconst"].tolist(), np.asarray(g["has_real"], dtype=bool))
    return tags, vals, real & found


def encode(texts: list[str]) -> np.ndarray:
    from ml.engine.thematic import encode_texts

    out = []
    for i in range(0, len(texts), 256):
        out.append(encode_texts(texts[i : i + 256]).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def query_matrix(emb: np.ndarray, mean: np.ndarray) -> np.ndarray:
    q = emb - mean[None, :]
    n = np.linalg.norm(q, axis=1, keepdims=True)
    return np.where(n > 1e-9, q / np.maximum(n, 1e-9), 0.0).astype(np.float32)


def lexical_matrix(cat, texts: list[str], pool: np.ndarray) -> np.ndarray:
    out = np.zeros((len(texts), len(pool)), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i] = cat.theme_lexical_similarity(t)[pool]
    return out


# ----------------------------------------------------------------------------- eval 1

def sample_reviews(cat, reviews, pool_set: set[str], rng: np.random.Generator, n: int = N_REVIEWS) -> tuple[list[dict], dict]:
    """One descriptive review per film from the pool. Returns (rows, filter stats)."""
    tconsts = reviews["tconst"].to_list()
    texts = reviews["review_content"].to_list()
    order = rng.permutation(len(texts))
    stats = {"seen": 0, "bad_length": 0, "not_in_pool": 0, "names": 0, "evaluative": 0}
    rows, used = [], set()
    for i in order:
        t, text = tconsts[i], texts[i]
        if t in used:
            continue
        stats["seen"] += 1
        if t not in pool_set:
            stats["not_in_pool"] += 1
            continue
        if not isinstance(text, str) or not (REVIEW_WORDS[0] <= word_count(text) <= REVIEW_WORDS[1]):
            stats["bad_length"] += 1
            continue
        r = cat.idx[t]
        names = [cat.df["title"][r], cat.df["original_title"][r] if "original_title" in cat.df.columns else None]
        names = [x for x in names if isinstance(x, str) and x.strip()]
        d = cat.df["director_names"][r]
        d = d.to_list() if hasattr(d, "to_list") else list(d or [])
        names += person_names(d + list(cat.cast_by_tconst.get(t, ([], None))[0]))
        if mentions_any(text, names):
            stats["names"] += 1
            continue
        if not is_descriptive(text):
            stats["evaluative"] += 1
            continue
        used.add(t)
        rows.append({"tconst": t, "text": text.strip()})
        if len(rows) >= n:
            break
    return rows, stats


def run_eval1(cat, ix, alt, sums, cnt, reviews, pool: np.ndarray, rng) -> dict:
    t0 = time.time()
    tc_all = cat.df["tconst"].to_list()
    pool_set = {str(tc_all[int(i)]) for i in pool}
    rows, stats = sample_reviews(cat, reviews, pool_set, rng)
    texts = [r["text"] for r in rows]
    col_of = {int(r): j for j, r in enumerate(pool)}
    target = np.array([col_of[cat.idx[r["tconst"]]] for r in rows])
    years = cat.df["year"].to_numpy()[pool][target]
    emb = encode(texts)

    scores, valid = {}, {}
    q = query_matrix(emb, ix.P_mean)
    scores["plot_doc"] = q @ ix.P[pool].T
    valid["plot_doc"] = np.broadcast_to(np.linalg.norm(ix.P[pool], axis=1) > 0, scores["plot_doc"].shape)
    if alt is not None:
        scores["plot_alt"] = query_matrix(emb, alt["mean"]) @ alt["P"][pool].T
        valid["plot_alt"] = np.broadcast_to(alt["valid"][pool], scores["plot_alt"].shape)
    scores["lexical"] = lexical_matrix(cat, texts, pool)
    valid["lexical"] = scores["lexical"] > 0
    if ix.R is not None and sums is not None:
        qt = query_matrix(emb, ix.R_mean)
        tone = qt @ ix.R[pool].T
        v = np.broadcast_to(ix.has_review[pool], tone.shape).copy()
        # leave-one-out: the review is removed from its own film's sum before scoring
        tgt_rows = pool[target]
        for i, r in enumerate(tgt_rows):
            c = int(cnt[r]) - 1
            if c < TONE_MIN:
                v[i, target[i]] = False
                continue
            row = (sums[r] - emb[i]) / c - ix.R_mean
            nr = float(np.linalg.norm(row))
            tone[i, target[i]] = float(row @ qt[i]) / nr if nr > 1e-9 else 0.0
        scores["tone"] = tone
        valid["tone"] = v
    ranks = {c: rank_matrix(scores[c], valid[c]) for c in scores}

    def metrics_for(sc: np.ndarray, mask: np.ndarray | None = None) -> dict:
        tr = target_ranks(sc, target)
        m = known_item_metrics(tr if mask is None else tr[mask])
        return m

    pre = years < 2000
    out = {"n": len(rows), "pool_n": int(len(pool)), "filters": stats, "n_pre2000": int(pre.sum()),
           "n_2000plus": int((~pre).sum()),
           "single": {}, "single_decade": {}}
    if "tone" in valid:
        out["tone_target_has_vector"] = float(valid["tone"][np.arange(len(rows)), target].mean())
    for c in scores:
        sc = np.where(valid[c], scores[c], 0.0)
        out["single"][c] = metrics_for(sc)
        out["single_decade"][c] = {"pre2000": metrics_for(sc, pre), "2000plus": metrics_for(sc, ~pre)}
    out["random_hit@10"] = 10.0 / len(pool)

    # fused grid per plot source
    out["grid"] = {}
    for src in [k for k in ("plot_doc", "plot_alt") if k in scores]:
        rk = {"plot": ranks[src], "lexical": ranks["lexical"]}
        if "tone" in ranks:
            rk["tone"] = ranks["tone"]
        res = []
        for w in weight_grid(tuple(rk)):
            fs = rrf_scores(rk, w)
            res.append({"weights": w, "label": wlabel(w), "metrics": metrics_for(fs),
                        "pre2000": metrics_for(fs, pre), "2000plus": metrics_for(fs, ~pre)})
        out["grid"][src] = res
    out["sample_example_tconsts"] = [r["tconst"] for r in rows[:5]]
    out["runtime_s"] = round(time.time() - t0, 1)
    out["_ranks"] = ranks  # not serialized
    out["_target"] = target
    return out


# ----------------------------------------------------------------------------- eval 2

def run_eval2(cat, ix, alt, sums, cnt, raw, pool_all: np.ndarray, rng, n_tags: int = N_TAGS) -> dict:
    t0 = time.time()
    raw_tags, vals, real = raw
    reception_kind = {t: k for t, k in zip(ix.tags, ix.tag_kinds)}
    raw_index = {t: j for j, t in enumerate(raw_tags)}
    votes = cat.df["num_votes"].fill_null(0).to_numpy()
    pool = np.array([i for i in pool_all if real[i]], dtype=np.int64)
    eligible = [t for t, nr in zip(ix.tags, ix.n_real) if nr >= MIN_TAG_FILMS and reception_kind.get(t) == "theme" and t in raw_index]
    eligible = sorted(eligible)
    pick = rng.choice(len(eligible), size=min(n_tags, len(eligible)), replace=False)
    tags = [eligible[i] for i in sorted(pick)]
    # top-12 genome tags per film in the pool: what build_doc_text wrote into doc_minilm
    V = vals[pool]  # (M, T)
    top12 = np.argpartition(-V, LEAK_TOP, axis=1)[:, :LEAK_TOP]
    tag_j = np.array([raw_index[t] for t in tags])
    leaked = np.zeros((len(tags), len(pool)), dtype=bool)
    for k, j in enumerate(tag_j):
        leaked[k] = (top12 == j).any(axis=1)
    kw = cat.df["tmdb_keywords"].to_list() if "tmdb_keywords" in cat.df.columns else [None] * cat.df.height

    out = {"n_tags": len(tags), "pool_n": int(len(pool)), "variants": {}}
    for vname, fmt in (("tag", "{t}"), ("about", "a film about {t}")):
        texts = [fmt.format(t=t) for t in tags]
        emb = encode(texts)
        scores, chan_valid = {}, {}
        scores["plot_doc"] = query_matrix(emb, ix.P_mean) @ ix.P[pool].T
        chan_valid["plot_doc"] = np.broadcast_to(np.linalg.norm(ix.P[pool], axis=1) > 0, scores["plot_doc"].shape)
        if alt is not None:
            scores["plot_alt"] = query_matrix(emb, alt["mean"]) @ alt["P"][pool].T
            chan_valid["plot_alt"] = np.broadcast_to(alt["valid"][pool], scores["plot_alt"].shape)
        scores["lexical"] = lexical_matrix(cat, texts, pool)
        chan_valid["lexical"] = scores["lexical"] > 0
        if ix.R is not None:
            scores["tone"] = query_matrix(emb, ix.R_mean) @ ix.R[pool].T
            chan_valid["tone"] = np.broadcast_to(ix.has_review[pool], scores["tone"].shape)
        # oracle: z-score of the very tag (same source as the ground truth -> upper bound, not an evaluation)
        scores["oracle_themes"] = ix.G[pool][:, [ix.tags.index(t) for t in tags]].T.astype(np.float32)
        chan_valid["oracle_themes"] = np.ones_like(scores["oracle_themes"], dtype=bool)

        res = {}
        for mode in ("all", "leakfree"):
            base = np.ones((len(tags), len(pool)), dtype=bool) if mode == "all" else ~leaked
            truth = []
            for k, j in enumerate(tag_j):
                v = np.where(base[k], vals[pool, j], -np.inf)
                top = np.argsort(-v, kind="stable")[:GT_SIZE]
                truth.append(top[np.isfinite(v[top])])
            ranks = {c: rank_matrix(scores[c], chan_valid[c] & base) for c in scores if c != "oracle_themes"}
            single = {}
            for c in scores:
                m = chan_valid[c] & base
                # the oracle's z-scores are shifted to stay positive (0 means "no opinion" for the other channels)
                sc = np.where(m, scores[c] + (100.0 if c == "oracle_themes" else 0.0), 0.0)
                single[c] = set_metrics(sc, m, truth)
            grid = {}
            for src in [k for k in ("plot_doc", "plot_alt") if k in scores]:
                rk = {"plot": ranks[src], "lexical": ranks["lexical"]}
                if "tone" in ranks:
                    rk["tone"] = ranks["tone"]
                grid[src] = []
                for w in weight_grid(tuple(rk)):
                    fs = rrf_scores(rk, w)
                    grid[src].append({"weights": w, "label": wlabel(w), "metrics": set_metrics(fs, base, truth)})
            res[mode] = {"single": single, "grid": grid, "gt_size_mean": float(np.mean([len(t) for t in truth]))}
        out["variants"][vname] = res
    # leakage diagnostics over the (un-excluded) ground truth
    gt_leak, gt_kw = [], []
    for k, j in enumerate(tag_j):
        top = np.argsort(-vals[pool, j], kind="stable")[:GT_SIZE]
        gt_leak.append(float(leaked[k, top].mean()))
        word = _word_re(tags[k])
        hits = 0
        for r in pool[top]:
            ks = kw[r]
            ks = ks.to_list() if hasattr(ks, "to_list") else (ks or [])
            hits += int(word is not None and any(word.search(fold(x)) for x in ks if isinstance(x, str)))
        gt_kw.append(hits / max(len(top), 1))
    out["leak"] = {"gt_share_tag_in_doc_top12": float(np.mean(gt_leak)), "gt_share_tag_in_tmdb_keywords": float(np.mean(gt_kw)),
                   "pool_share_excluded_leakfree": float(leaked.mean())}
    out["tags_sample"] = tags[:10]
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


# ----------------------------------------------------------------------------- report

def _fmt(v: float) -> str:
    return f"{v:.3f}"


def recommend(e1: dict, e2: dict) -> dict:
    """Pick weights: best eval-1 fusion not worse than the best single text channel of eval 2 (leak-free, tag name) by > 5%."""
    leakfree = e2["variants"]["tag"]["leakfree"]
    best_single = max(v["ndcg@30"] for c, v in leakfree["single"].items() if c != "oracle_themes")
    cands = []
    for src, rows in e1["grid"].items():
        e2rows = {r["label"]: r for r in leakfree["grid"][src]}
        for r in rows:
            cands.append({"source": src, "weights": r["weights"], "label": r["label"], "eval1": r["metrics"], "eval2": e2rows[r["label"]]["metrics"]})
    pick = pick_recommended(cands, best_single)
    return {"best_single_ndcg30_leakfree": best_single, "pick": pick,
            "top_by_eval1": sorted(cands, key=lambda r: -r["eval1"]["mrr"])[:5]}


def write_report(out_dir: Path, meta: dict, e1: dict, e2: dict, rec: dict) -> None:
    L = ["# Evaluación automática de canales (búsqueda por reseña y recuperación de tags)", ""]
    L += [f"Semilla {SEED}. Pool: películas con >= {MIN_VOTES} votos. DATA_DIR: `{meta['data_dir']}`. Tiempo total: {meta['runtime_s']} s.", ""]
    L += ["## Eval 1 - búsqueda de ítem conocido desde el texto de una reseña", ""]
    f = e1["filters"]
    L += [f"n = {e1['n']} reseñas (una por película), pool = {e1['pool_n']} películas (azar: hit@10 = {_fmt(e1['random_hit@10'])}). "
          f"Pre-2000: {e1['n_pre2000']}, 2000+: {e1['n_2000plus']}. Filtros (reseñas vistas = {f['seen']}): "
          f"fuera del pool {f['not_in_pool']}, largo fuera de 15-60 palabras {f['bad_length']}, nombra título/director/reparto {f['names']}, "
          f"demasiado evaluativa (>= 2 palabras de opinión) {f['evaluative']}.", ""]
    if "tone_target_has_vector" in e1:
        L += [f"Tono con leave-one-out: la película objetivo tiene vector de tono (cnt-1 >= 3) en {_fmt(e1['tone_target_has_vector'])} de los casos; sin vector, el canal no la rankea (cuenta como fallo).", ""]
    L += ["### Canales solos", "", "| canal | hit@1 | hit@10 | hit@50 | MRR | MRR pre-2000 | MRR 2000+ |", "|---|---|---|---|---|---|---|"]
    for c, m in e1["single"].items():
        d = e1["single_decade"][c]
        L.append(f"| {c} | {_fmt(m['hit@1'])} | {_fmt(m['hit@10'])} | {_fmt(m['hit@50'])} | {_fmt(m['mrr'])} | {_fmt(d['pre2000']['mrr'])} | {_fmt(d['2000plus']['mrr'])} |")
    L.append("")
    for src, rows in e1["grid"].items():
        L += [f"### Fusión RRF ponderada, trama = {src} (5 mejores por MRR de 26)", "", "| pesos | hit@1 | hit@10 | hit@50 | MRR | MRR pre-2000 | MRR 2000+ |", "|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["metrics"]["mrr"])[:5]:
            m = r["metrics"]
            L.append(f"| {r['label']} | {_fmt(m['hit@1'])} | {_fmt(m['hit@10'])} | {_fmt(m['hit@50'])} | {_fmt(m['mrr'])} | {_fmt(r['pre2000']['mrr'])} | {_fmt(r['2000plus']['mrr'])} |")
        eq = next(r for r in rows if all(v == 1.0 for v in r["weights"].values()))
        L.append(f"| (pesos iguales, referencia) | {_fmt(eq['metrics']['hit@1'])} | {_fmt(eq['metrics']['hit@10'])} | {_fmt(eq['metrics']['hit@50'])} | {_fmt(eq['metrics']['mrr'])} | {_fmt(eq['pre2000']['mrr'])} | {_fmt(eq['2000plus']['mrr'])} |")
        L.append("")
    L += ["## Eval 2 - recuperación de tags desde su nombre", ""]
    lk = e2["leak"]
    L += [f"n = {e2['n_tags']} tags de tipo tema (>= {MIN_TAG_FILMS} películas reales con valor >= 0,5, sin tags de recepción). Candidatas: {e2['pool_n']} películas con genome real y >= {MIN_VOTES} votos. "
          f"Verdad = top {GT_SIZE} por valor real de genome. Solo canales de texto; `oracle_themes` es el canal de temas sobre la misma fuente que la verdad (cota superior trivial, no una evaluación).", "",
          f"**Fuga.** `doc_minilm` incluye los 12 tags de genome principales de cada película y `lexical` las keywords de TMDB. En la verdad: el tag está en el top-12 de la película en {_fmt(lk['gt_share_tag_in_doc_top12'])} de los casos y en sus keywords TMDB en {_fmt(lk['gt_share_tag_in_tmdb_keywords'])}. "
          f"Por eso se reporta también la variante **sin fuga**: se sacan del pool las películas que tienen el tag en su top-12 (el {_fmt(lk['pool_share_excluded_leakfree'])} del pool por tag, en promedio) y la verdad se arma con el resto (el top 30 de las películas restantes: son verdades de valor algo menor, por eso no son comparables en absoluto con la variante con fuga, solo entre canales). `plot_alt` (plot_minilm) no tiene fuga de tags; `lexical` conserva la fuga por keywords. Tono no tiene fuga.", ""]
    for vname, vtitle in (("tag", "consulta = nombre del tag"), ("about", "consulta = \"a film about <tag>\"")):
        for mode, mtitle in (("all", "con fuga (todo el pool)"), ("leakfree", "sin fuga de top-12")):
            r = e2["variants"][vname][mode]
            L += [f"### {vtitle}; {mtitle}", "", "| canal | precision@10 | nDCG@30 | MRR |", "|---|---|---|---|"]
            for c, m in r["single"].items():
                L.append(f"| {c} | {_fmt(m['p@10'])} | {_fmt(m['ndcg@30'])} | {_fmt(m['mrr'])} |")
            for src, rows in r["grid"].items():
                for row in sorted(rows, key=lambda x: -x["metrics"]["ndcg@30"])[:2]:
                    m = row["metrics"]
                    L.append(f"| fusión ({src}) {row['label']} | {_fmt(m['p@10'])} | {_fmt(m['ndcg@30'])} | {_fmt(m['mrr'])} |")
            L.append("")
    L += ["## Pesos recomendados", ""]
    p = rec["pick"]
    L += [f"Regla: mayor MRR en la eval 1 con nDCG@30 de la eval 2 (sin fuga, consulta = nombre del tag) de al menos 95% del mejor canal de texto solo ({_fmt(rec['best_single_ndcg30_leakfree'])}).", ""]
    if p:
        L += [f"**Recomendado: trama = {p['source']}, {p['label']}** (eval 1: hit@10 {_fmt(p['eval1']['hit@10'])}, MRR {_fmt(p['eval1']['mrr'])}; eval 2: nDCG@30 {_fmt(p['eval2']['ndcg@30'])}, MRR {_fmt(p['eval2']['mrr'])}).", ""]
    else:
        L += ["Ninguna fusión cumple la regla.", ""]
    L += ["Cinco mejores por MRR de la eval 1:", "", "| trama | pesos | eval1 hit@10 | eval1 MRR | eval2 nDCG@30 | eval2 MRR |", "|---|---|---|---|---|---|"]
    for r in rec["top_by_eval1"]:
        L.append(f"| {r['source']} | {r['label']} | {_fmt(r['eval1']['hit@10'])} | {_fmt(r['eval1']['mrr'])} | {_fmt(r['eval2']['ndcg@30'])} | {_fmt(r['eval2']['mrr'])} |")
    L += ["", "## Advertencias", "",
          "- Las reseñas de la eval 1 son texto de críticos; el canal de tono se construye con reseñas de críticos, así que le favorece la similitud de género textual (aun con leave-one-out). No se compara bien contra trama/léxico en términos absolutos.",
          "- Se descartan reseñas que nombran título, director o reparto (nombre completo o apellido de >= 4 letras): los títulos de una palabra común (p. ej. pronombres) quedan sub-muestreados. El filtro de reseñas evaluativas es una heurística de lista de palabras.",
          "- El léxico (TF-IDF sobre título, overview, keywords) y doc_minilm contienen el overview de la película, y las reseñas de críticos suelen parafrasearlo: la eval 1 mide búsqueda por descripción, no por tema.",
          "- Eval 2: la verdad sale del genome (valores reales de MovieLens, opiniones de usuarios con sesgo de popularidad); las candidatas están limitadas a películas con genome real y >= 5000 votos. `doc_minilm` y `lexical` están contaminados (ver Fuga); la variante sin fuga cubre doc_minilm pero no las keywords TMDB.",
          "- El oracle de temas es trivial (misma fuente que la verdad) y solo sirve de referencia de techo.",
          "- La elección de pesos sale de 600 y 200 casos con semilla fija; las diferencias de unos pocos puntos están dentro del ruido (n de 600: error estándar de hit@10 cercano a 0,02). La eval 1 tiene pocas películas anteriores a 2000 (las reseñas de críticos son sobre todo modernas): el corte por década es indicativo.", ""]
    (out_dir / f"{REPORT_BASENAME}.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--reviews", default=None, help="rt_matched.parquet (default: <data-dir>/../cache/rt_full/rt_matched.parquet)")
    ap.add_argument("--n-reviews", type=int, default=N_REVIEWS)
    ap.add_argument("--n-tags", type=int, default=N_TAGS)
    args = ap.parse_args(argv)
    t0 = time.time()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import polars as pl

    cat, ix, alt, sums, cnt = load_context(data_dir)
    votes = cat.df["num_votes"].fill_null(0).to_numpy()
    pool = np.flatnonzero(votes >= MIN_VOTES)
    rpath = Path(args.reviews) if args.reviews else data_dir.parent / "cache" / "rt_full" / "rt_matched.parquet"
    reviews = pl.read_parquet(rpath, columns=["tconst", "review_content"]).drop_nulls()
    rng = np.random.default_rng(SEED)
    e1 = run_eval1(cat, ix, alt, sums, cnt, reviews, pool, rng)
    e1.pop("_ranks")
    e1.pop("_target")
    e2 = run_eval2(cat, ix, alt, sums, cnt, load_raw_genome(cat, data_dir), pool, np.random.default_rng(SEED), args.n_tags)
    rec = recommend(e1, e2)
    meta = {"data_dir": str(data_dir), "seed": SEED, "min_votes": MIN_VOTES, "runtime_s": round(time.time() - t0, 1),
            "plot_source_main": ix.plot_source, "plot_alt_file": alt["file"] if alt else None}
    write_report(out_dir, meta, e1, e2, rec)
    (out_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps({"meta": meta, "eval1": e1, "eval2": e2, "recommended": rec}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"done in {meta['runtime_s']} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
