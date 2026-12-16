"""Second-round evaluation of review-based bridges on full Rotten Tomatoes corpus (issue #104, D-161).

Evaluates two leave-one-out (LOO) bridges on top of the frozen hybrid scorer (`hybrid_scorer.score`):
  1. `tfidf`: lexical bridge from `review_words.distinctive_words` to LOO RT movie reviews.
  2. `minilm`: dense semantic bridge using `paraphrase-multilingual-MiniLM-L12-v2`, contrasting
     loved vs other user reviews against LOO centered movie embeddings.

Usage:
    python -m ml.eval.review_bridge_full --data-dir data/artifacts --cache-dir data/cache/rt_full --out reports/review_bridge_full.json
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import os
import random
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from contracts.schemas import HistoryItem, UserVector
from ml.engine import review_words as rw
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import MIN_VOTES, score
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history

BRIDGE_WEIGHT = 0.10
DIAGNOSTIC_WEIGHTS = (0.05, 0.20)
TOP_K_WORDS = 30
MIN_MOVIE_REVIEWS = 5
PANEL_SIZE = 30
MIN_CRITIC_REVIEWS = 400
MIN_CRITIC_STD = 0.85
MIN_CRITIC_FAVS = 20
N_FAVORITES = 15
SEED = 42
MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MINILM_CHUNK_SIZE = 16_384
MINILM_BATCH_SIZE = 128

CURATED_CRITICS_MAP: dict[str, str] = {
    "brussat": "frederic and mary ann brussat",
    "rob_gonsalves": "rob gonsalves",
    "tony_medley": "tony medley",
    "eric_lurio": "eric lurio",
}


def match_unique_titles(
    titles: list[str | None],
    tconsts: list[str],
    norm_fn: Callable[[str], str],
) -> dict[str, str]:
    """Map normalized title -> tconst only for titles that appear exactly once in the catalog."""
    counts: Counter[str] = Counter()
    first_tconst: dict[str, str] = {}
    for title, tc in zip(titles, tconsts):
        if not title:
            continue
        norm = norm_fn(title)
        if not norm:
            continue
        counts[norm] += 1
        if norm not in first_tconst:
            first_tconst[norm] = tc
    return {norm: tc for norm, tc in first_tconst.items() if counts[norm] == 1}


def compute_rating_5(
    review_score: str | None,
    label: int | float | None,
    scale_points: int | float | None,
    normalize_fn: Callable[[str | None], float | None],
) -> float | None:
    """Convert RT score or multiscale label to Letterboxd [0.5, 5.0] in 0.5 steps."""
    val = normalize_fn(review_score)
    if val is not None:
        return val
    if label is not None and scale_points is not None and scale_points > 1:
        raw = 0.5 + 4.5 * (float(label) / (float(scale_points) - 1.0))
        return max(0.5, min(5.0, round(raw * 2.0) / 2.0))
    return None


def load_and_match_rt(cat: Catalog, cache_dir: Path) -> tuple[pl.DataFrame, dict]:
    """Load `frankier/processed_multiscale_rt_critics` and conservatively match to unique catalog titles."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "rt_matched.parquet"
    stats_path = cache_dir / "rt_matched_stats.json"

    if parquet_path.is_file() and stats_path.is_file():
        print(f"[rt_full] Reusing cached matched dataset from {parquet_path}")
        df = pl.read_parquet(parquet_path)
        stats = json.loads(stats_path.read_text("utf-8"))
        return df, stats

    from datasets import concatenate_datasets, load_dataset

    norm_extra = importlib.import_module("pipeline.05_sanitize_public_profiles").norm_extra
    normalize_rt_score = importlib.import_module("pipeline.06_explore_rt_critics").normalize_rt_score

    print("[rt_full] Downloading/loading frankier/processed_multiscale_rt_critics...")
    ds_dict = load_dataset("frankier/processed_multiscale_rt_critics")
    splits = [ds_dict[k] for k in ("train", "test") if k in ds_dict]
    if not splits:
        splits = list(ds_dict.values())
    ds = concatenate_datasets(splits) if len(splits) > 1 else splits[0]
    hf_total_rows = len(ds)

    unique_title_map = match_unique_titles(
        cat.df["title"].to_list(),
        cat.df["tconst"].to_list(),
        norm_extra,
    )

    seen_pairs: set[tuple[str, str]] = set()
    rows: list[dict] = []
    for row in ds:
        m_title = row.get("movie_title")
        if not m_title:
            continue
        tconst = unique_title_map.get(norm_extra(m_title))
        if tconst is None:
            continue
        c_name = row.get("critic_name")
        if not c_name or not str(c_name).strip():
            continue
        c_name_str = str(c_name).strip()
        c_norm = c_name_str.lower()
        rev = row.get("review_content")
        if not rev or len(str(rev).strip()) < 16:
            continue
        rev_str = str(rev).strip()
        rating_5 = compute_rating_5(
            row.get("review_score"),
            row.get("label"),
            row.get("scale_points"),
            normalize_rt_score,
        )
        if rating_5 is None:
            continue
        pair = (c_norm, tconst)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        rows.append(
            {
                "tconst": tconst,
                "critic_name": c_name_str,
                "critic_name_norm": c_norm,
                "rating_5": float(rating_5),
                "review_content": rev_str,
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "tconst": pl.Utf8,
            "critic_name": pl.Utf8,
            "critic_name_norm": pl.Utf8,
            "rating_5": pl.Float64,
            "review_content": pl.Utf8,
        },
    )
    df.write_parquet(parquet_path)

    rec_set = {
        t
        for t, v in zip(cat.df["tconst"].to_list(), cat.df["num_votes"].to_numpy())
        if v >= MIN_VOTES
    }
    movie_counts = df.group_by("tconst").len()
    rec_min5 = int(
        movie_counts.filter(
            (pl.col("len") >= MIN_MOVIE_REVIEWS) & pl.col("tconst").is_in(list(rec_set))
        ).height
    )
    stats = {
        "hf_total_rows": int(hf_total_rows),
        "matched_rows": int(df.height),
        "unique_movies": int(movie_counts.height),
        "recommendable_movies_min5": rec_min5,
        "unique_critics": int(df["critic_name_norm"].n_unique()),
    }
    stats_path.write_text(json.dumps(stats, indent=2), "utf-8")
    print(f"[rt_full] Matched {stats['matched_rows']}/{hf_total_rows} rows across {stats['unique_movies']} movies")
    return df, stats


def _zip_critic(critic_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(critic_dir / "ratings.csv", "ratings.csv")
        zf.write(critic_dir / "reviews.csv", "reviews.csv")
    return buf.getvalue()


def _load_curated_panel(
    cat: Catalog,
    critics_dir: Path = Path("data/curated/critics_profiles"),
) -> list[dict]:
    """Load the 4 reference critics from data/curated/critics_profiles."""
    panel = []
    for pdir in sorted(critics_dir.iterdir()):
        if not pdir.is_dir():
            continue
        slug = pdir.name
        if slug not in CURATED_CRITICS_MAP:
            continue
        hist, _, _ = parse_letterboxd_zip(_zip_critic(pdir), cat)
        user = user_from_history(hist, [], cat)
        with (pdir / "favorites.csv").open(encoding="utf-8") as f:
            fav_tconsts = [r["tconst"] for r in csv.DictReader(f)]
        panel.append(
            {
                "id": slug,
                "critic_name_norm": CURATED_CRITICS_MAP[slug],
                "hist": hist,
                "user": user,
                "fav_tconsts": fav_tconsts,
                "is_curated": True,
            }
        )
    return panel


def _select_rt_panel(
    rt_df: pl.DataFrame,
    cat: Catalog,
    exclude_norms: set[str],
) -> list[dict]:
    """Select PANEL_SIZE eligible RT critics with held-out 5-star recommendable covered favorites."""
    votes = cat.df["num_votes"].to_numpy()
    tconsts_cat = cat.df["tconst"].to_list()
    recommendable_set = {t for t, v in zip(tconsts_cat, votes) if v >= MIN_VOTES}

    movie_totals: dict[str, int] = dict(
        rt_df.group_by("tconst").len().iter_rows()
    )

    by_critic: dict[str, list[tuple[str, float, str]]] = {}
    for tc, c_norm, r5, rev in rt_df.select(
        ["tconst", "critic_name_norm", "rating_5", "review_content"]
    ).iter_rows():
        if c_norm in exclude_norms:
            continue
        by_critic.setdefault(c_norm, []).append((tc, float(r5), rev))

    eligible: list[str] = []
    eligible_favs: dict[str, list[str]] = {}
    for c_norm, items in by_critic.items():
        if len(items) < MIN_CRITIC_REVIEWS:
            continue
        ratings = np.array([x[1] for x in items], dtype=np.float64)
        if float(np.std(ratings)) < MIN_CRITIC_STD:
            continue
        fav_cands = sorted(
            {
                tc
                for tc, r5, _ in items
                if r5 == 5.0
                and tc in recommendable_set
                and (movie_totals.get(tc, 0) - 1) >= MIN_MOVIE_REVIEWS
            }
        )
        if len(fav_cands) >= MIN_CRITIC_FAVS:
            eligible.append(c_norm)
            eligible_favs[c_norm] = fav_cands

    eligible.sort()
    rng = random.Random(SEED)
    chosen = rng.sample(eligible, min(PANEL_SIZE, len(eligible)))
    print(f"[rt_full] Eligible RT critics: {len(eligible)}; selected {len(chosen)}")

    panel: list[dict] = []
    for idx, c_norm in enumerate(chosen):
        if idx % 5 == 0:
            print(f"[rt_full] Building user vectors for rt_panel_30: {idx}/{len(chosen)}...")
        fav_tconsts = rng.sample(eligible_favs[c_norm], N_FAVORITES)
        fav_set = set(fav_tconsts)
        hist = [
            HistoryItem(
                tconst=tc,
                rating=r5,
                watched_date=None,
                review=rev,
                liked=False,
            )
            for tc, r5, rev in by_critic[c_norm]
            if tc not in fav_set
        ]
        user = user_from_history(hist, [], cat)
        panel.append(
            {
                "id": f"critic_{idx:02d}",
                "critic_name_norm": c_norm,
                "hist": hist,
                "user": user,
                "fav_tconsts": fav_tconsts,
                "is_curated": False,
            }
        )
    print(f"[rt_full] Finished user vectors for rt_panel_30 ({len(chosen)}/{len(chosen)})")
    return panel


def _prepare_tfidf_structures(
    rt_df: pl.DataFrame,
    cat: Catalog,
    target_norms: set[str],
) -> tuple[Counter[str], dict[str, Counter[str]], dict[int, Counter[str]], dict[str, dict[int, Counter[str]]]]:
    """Pre-tokenize RT reviews once for O(1) LOO background and movie TF counters."""
    print("[rt_full] Pre-tokenizing RT reviews for LOO TF-IDF...")
    global_df: Counter[str] = Counter()
    critic_df: dict[str, Counter[str]] = {n: Counter() for n in target_norms}
    global_movie_tf: dict[int, Counter[str]] = {}
    critic_movie_tf: dict[str, dict[int, Counter[str]]] = {n: {} for n in target_norms}

    idx_map = cat.idx
    for tc, c_norm, rev in rt_df.select(["tconst", "critic_name_norm", "review_content"]).iter_rows():
        r_idx = idx_map.get(tc)
        if r_idx is None:
            continue
        raw_toks = rw.tokenize(rev)
        if not raw_toks:
            continue
        unique_raw = set(raw_toks)
        global_df.update(unique_raw)
        folded_toks = [rw.fold(w, "en") for w in raw_toks]
        m_counter = global_movie_tf.get(r_idx)
        if m_counter is None:
            m_counter = Counter()
            global_movie_tf[r_idx] = m_counter
        m_counter.update(folded_toks)

        if c_norm in target_norms:
            critic_df[c_norm].update(unique_raw)
            cm_map = critic_movie_tf[c_norm]
            cm_counter = cm_map.get(r_idx)
            if cm_counter is None:
                cm_counter = Counter()
                cm_map[r_idx] = cm_counter
            cm_counter.update(folded_toks)

    return global_df, critic_df, global_movie_tf, critic_movie_tf


def compute_tfidf_bridge(
    hist: list[HistoryItem],
    target_norm: str,
    covered_mask: np.ndarray,
    global_df: Counter[str],
    critic_df: dict[str, Counter[str]],
    global_movie_tf: dict[int, Counter[str]],
    critic_movie_tf: dict[str, dict[int, Counter[str]]],
    n_cat: int,
) -> np.ndarray:
    """Compute LOO TF-IDF cosine bridge from distinctive words to covered movies."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfTransformer

    out = np.zeros(n_cat, dtype=np.float64)
    if not covered_mask.any():
        return out

    c_df = critic_df.get(target_norm)
    loo_df = global_df - c_df if c_df else global_df
    bg_loo = rw.ReviewBackground(sources={"rt_loo": {"lang": {"en": loo_df}}})
    words = rw.distinctive_words(hist, bg_loo, k=TOP_K_WORDS)
    query_tokens = [rw.fold(w, "en") for w in words]
    if not query_tokens:
        return out

    cov_indices = np.flatnonzero(covered_mask)
    c_movies = critic_movie_tf.get(target_norm, {})
    empty_c: Counter[str] = Counter()
    movie_dicts = [
        dict(global_movie_tf.get(int(r), empty_c) - c_movies.get(int(r), empty_c))
        for r in cov_indices
    ]

    vec = DictVectorizer(sparse=True)
    x_counts = vec.fit_transform(movie_dicts)
    df_counts = np.asarray((x_counts > 0).sum(axis=0)).ravel()
    keep = df_counts >= 2
    if not keep.any():
        return out

    x_counts = x_counts[:, keep]
    tfidf = TfidfTransformer(sublinear_tf=True, norm="l2")
    x_tfidf = tfidf.fit_transform(x_counts)

    q_counts = vec.transform([Counter(query_tokens)])[:, keep]
    q_tfidf = tfidf.transform(q_counts)
    sims = (x_tfidf @ q_tfidf.T).toarray().ravel()
    out[cov_indices] = sims
    return out


def _encode_minilm_corpus(
    rt_df: pl.DataFrame,
    cat: Catalog,
    target_norms: set[str],
    curated_panel: list[dict],
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict], dict[str, np.ndarray]]:
    """Encode RT reviews in fp16 chunks on CUDA (if available) and aggregate LOO-ready sums."""
    import torch
    from sentence_transformers import SentenceTransformer

    n_cat = cat.df.height
    agg_cache = cache_dir / "minilm_agg.npz"
    critics_cache = cache_dir / "minilm_critics.npz"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[rt_full] MiniLM device: {device}")

    if agg_cache.is_file() and critics_cache.is_file():
        print(f"[rt_full] Reusing cached MiniLM embeddings from {agg_cache}")
        agg_data = np.load(agg_cache)
        sum_emb = agg_data["sum_emb"]
        cnt = agg_data["cnt"]
        crit_data = np.load(critics_cache, allow_pickle=False)
        # Reconstruct per-target dicts from saved flat arrays
        target_reviews = _unpack_critic_cache(crit_data, target_norms)
        curated_embs = {
            c["id"]: crit_data[f"curated__{c['id']}"]
            for c in curated_panel
            if f"curated__{c['id']}" in crit_data
        }
        if len(curated_embs) == len(curated_panel) and set(target_reviews.keys()) == target_norms:
            return sum_emb, cnt, target_reviews, curated_embs

    model = SentenceTransformer(MINILM_MODEL, device=device)
    if device == "cuda":
        model.half()
    dim = model.get_sentence_embedding_dimension()

    sum_emb = np.zeros((n_cat, dim), dtype=np.float32)
    cnt = np.zeros(n_cat, dtype=np.int32)

    target_buf: dict[str, dict[str, list]] = {
        n: {"row_idx": [], "tconst": [], "emb": []} for n in target_norms
    }

    tconsts_col = rt_df["tconst"].to_list()
    norms_col = rt_df["critic_name_norm"].to_list()
    revs_col = rt_df["review_content"].to_list()
    idx_map = cat.idx

    total = len(revs_col)
    for start in range(0, total, MINILM_CHUNK_SIZE):
        end = min(start + MINILM_CHUNK_SIZE, total)
        chunk_revs = revs_col[start:end]
        chunk_tcs = tconsts_col[start:end]
        chunk_norms = norms_col[start:end]
        embs = model.encode(
            chunk_revs,
            batch_size=MINILM_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)

        row_indices = np.array([idx_map.get(tc, -1) for tc in chunk_tcs], dtype=np.int32)
        valid = row_indices >= 0
        if valid.any():
            np.add.at(sum_emb, row_indices[valid], embs[valid])
            np.add.at(cnt, row_indices[valid], 1)

        for i, c_norm in enumerate(chunk_norms):
            if c_norm in target_norms and row_indices[i] >= 0:
                buf = target_buf[c_norm]
                buf["row_idx"].append(int(row_indices[i]))
                buf["tconst"].append(chunk_tcs[i])
                buf["emb"].append(embs[i])

        print(f"[rt_full] Encoded MiniLM chunk {end}/{total}")

    target_reviews: dict[str, dict] = {}
    for n, buf in target_buf.items():
        if buf["emb"]:
            target_reviews[n] = {
                "row_idx": np.array(buf["row_idx"], dtype=np.int32),
                "tconst": np.array(buf["tconst"], dtype=object),
                "emb": np.vstack(buf["emb"]).astype(np.float32),
            }
        else:
            target_reviews[n] = {
                "row_idx": np.empty(0, dtype=np.int32),
                "tconst": np.empty(0, dtype=object),
                "emb": np.empty((0, dim), dtype=np.float32),
            }

    curated_embs: dict[str, np.ndarray] = {}
    for c in curated_panel:
        revs = [h.review.strip() for h in c["hist"] if h.review and h.review.strip()]
        if revs:
            curated_embs[c["id"]] = model.encode(
                revs,
                batch_size=MINILM_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32, copy=False)
        else:
            curated_embs[c["id"]] = np.empty((0, dim), dtype=np.float32)

    np.savez(agg_cache, sum_emb=sum_emb, cnt=cnt)
    save_dict: dict[str, np.ndarray] = {}
    norm_list = sorted(target_norms)
    save_dict["__norms__"] = np.array(norm_list, dtype="U200")
    for idx_n, n in enumerate(norm_list):
        tr = target_reviews[n]
        save_dict[f"t_{idx_n}_row_idx"] = tr["row_idx"]
        save_dict[f"t_{idx_n}_tconst"] = tr["tconst"].astype("U32")
        save_dict[f"t_{idx_n}_emb"] = tr["emb"]
    for cid, c_emb in curated_embs.items():
        save_dict[f"curated__{cid}"] = c_emb
    np.savez(critics_cache, **save_dict)

    return sum_emb, cnt, target_reviews, curated_embs


def _unpack_critic_cache(crit_data: np.lib.npyio.NpzFile, target_norms: set[str]) -> dict[str, dict]:
    if "__norms__" not in crit_data:
        return {}
    norm_list = [str(x) for x in crit_data["__norms__"]]
    out: dict[str, dict] = {}
    for idx_n, n in enumerate(norm_list):
        if n not in target_norms:
            continue
        out[n] = {
            "row_idx": crit_data[f"t_{idx_n}_row_idx"],
            "tconst": crit_data[f"t_{idx_n}_tconst"].astype(object),
            "emb": crit_data[f"t_{idx_n}_emb"],
        }
    return out


def loo_centered_movie_vectors(
    sum_emb: np.ndarray,
    cnt: np.ndarray,
    critic_row_idx: np.ndarray,
    critic_embs: np.ndarray,
    covered_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a critic's embeddings from global sums, mean-pool, center, and L2-normalize."""
    sum_loo = sum_emb.copy()
    cnt_loo = cnt.copy()
    if len(critic_row_idx) > 0:
        np.add.at(sum_loo, critic_row_idx, -critic_embs)
        np.add.at(cnt_loo, critic_row_idx, -1)

    cov_idx = np.flatnonzero(covered_mask)
    dim = sum_emb.shape[1]
    if len(cov_idx) == 0:
        return np.empty((0, dim), dtype=np.float32), np.zeros(dim, dtype=np.float32)

    c_loo = np.maximum(cnt_loo[cov_idx], 1)[:, None]
    movie_mean = sum_loo[cov_idx] / c_loo
    mu_movies = movie_mean.mean(axis=0)
    centered = movie_mean - mu_movies
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    v_movie_loo = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    return v_movie_loo.astype(np.float32), mu_movies.astype(np.float32)


def build_contrastive_user_vector(
    embs: np.ndarray,
    loved_flags: list[bool] | np.ndarray,
    mu_movies: np.ndarray,
    min_other: int = rw.MIN_OTHER_REVIEWS,
) -> np.ndarray | None:
    """Build L2-normalized contrastive user embedding: mean(loved) - mean(other) or mu_movies fallback."""
    if len(embs) == 0:
        return None
    loved_arr = np.asarray(loved_flags, dtype=bool)
    if not loved_arr.any():
        return None
    v_loved = embs[loved_arr].mean(axis=0)
    other_mask = ~loved_arr
    if int(other_mask.sum()) >= min_other:
        v_user = v_loved - embs[other_mask].mean(axis=0)
    else:
        v_user = v_loved - mu_movies
    norm = float(np.linalg.norm(v_user))
    if norm <= 0.0:
        return None
    return (v_user / norm).astype(np.float32)


def compute_minilm_bridge(
    entry: dict,
    covered_mask: np.ndarray,
    sum_emb: np.ndarray,
    cnt: np.ndarray,
    target_reviews: dict[str, dict],
    curated_embs: dict[str, np.ndarray],
    n_cat: int,
) -> np.ndarray:
    """Compute LOO MiniLM contrastive cosine bridge over covered_mask."""
    out = np.zeros(n_cat, dtype=np.float64)
    if not covered_mask.any():
        return out

    t_norm = entry["critic_name_norm"]
    tr = target_reviews.get(t_norm)
    c_row_idx = tr["row_idx"] if tr is not None else np.empty(0, dtype=np.int32)
    c_embs_rt = tr["emb"] if tr is not None else np.empty((0, sum_emb.shape[1]), dtype=np.float32)

    v_movie_loo, mu_movies = loo_centered_movie_vectors(
        sum_emb, cnt, c_row_idx, c_embs_rt, covered_mask
    )

    hist: list[HistoryItem] = entry["hist"]
    loved_full = rw._loved_mask(hist)
    review_flags = [bool(h.review and h.review.strip()) for h in hist]
    loved_for_revs = [lv for lv, has_rev in zip(loved_full, review_flags) if has_rev]

    if entry["is_curated"]:
        user_embs = curated_embs.get(entry["id"], np.empty((0, sum_emb.shape[1]), dtype=np.float32))
    else:
        # Match RT review embeddings for hist (which excludes fav_tconsts)
        fav_set = set(entry["fav_tconsts"])
        emb_by_tc = {str(tc): emb for tc, emb in zip(tr["tconst"], tr["emb"])} if tr is not None else {}
        matched_embs = [
            emb_by_tc[h.tconst]
            for h, has_rev in zip(hist, review_flags)
            if has_rev and h.tconst not in fav_set and h.tconst in emb_by_tc
        ]
        loved_for_revs = [
            lv
            for h, lv, has_rev in zip(hist, loved_full, review_flags)
            if has_rev and h.tconst not in fav_set and h.tconst in emb_by_tc
        ]
        user_embs = (
            np.vstack(matched_embs).astype(np.float32)
            if matched_embs
            else np.empty((0, sum_emb.shape[1]), dtype=np.float32)
        )

    v_user = build_contrastive_user_vector(user_embs, loved_for_revs, mu_movies)
    if v_user is None:
        return out

    cov_idx = np.flatnonzero(covered_mask)
    out[cov_idx] = (v_movie_loo @ v_user).astype(np.float64)
    return out


def mean_percentile(scores: np.ndarray, mask: np.ndarray, fav_rows: list[int]) -> float:
    """D-133 percentile: share of mask candidates scored lower (ties count half); 0.5 = random."""
    if not fav_rows or not mask.any():
        return float("nan")
    s = scores[mask]
    vals = [float(np.mean(s < scores[r]) + 0.5 * np.mean(s == scores[r])) for r in fav_rows]
    return float(np.mean(vals))


def recall_at_k(scores: np.ndarray, mask: np.ndarray, fav_rows: list[int], k: int = 50) -> float:
    """Share of fav_rows ranked within the top k of mask candidates."""
    if not fav_rows or not mask.any():
        return 0.0
    masked = np.where(mask, scores, -np.inf)
    order = np.argsort(-masked, kind="mergesort")
    rank_of = np.empty(len(scores), dtype=int)
    rank_of[order] = np.arange(1, len(scores) + 1)
    return float(sum(int(rank_of[r]) <= k for r in fav_rows) / len(fav_rows))


def combine_scores(
    motor: np.ndarray,
    bridge: np.ndarray,
    covered_mask: np.ndarray,
    weight: float,
) -> np.ndarray:
    """Standardize bridge over covered_mask and add `weight * std(motor[covered]) * z_bridge`."""
    if not covered_mask.any():
        return motor.copy()
    b_cov = bridge[covered_mask]
    b_std = float(np.std(b_cov))
    if b_std <= 0.0:
        return motor.copy()
    z_bridge = np.zeros_like(bridge, dtype=np.float64)
    z_bridge[covered_mask] = (b_cov - float(np.mean(b_cov))) / b_std
    m_std = float(np.std(motor[covered_mask]))
    return motor + weight * m_std * z_bridge


def bootstrap_ci(
    deltas: list[float] | np.ndarray,
    n_boot: int = 10_000,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval for the mean of deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    return (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))


def passes_d161(deltas: list[float] | np.ndarray) -> dict:
    """Pre-registered D-161 gate: mean delta_covered >= +0.005 and 95% bootstrap CI lower bound > 0."""
    arr = np.asarray(deltas, dtype=np.float64)
    mean_delta = float(np.mean(arr)) if len(arr) > 0 else float("nan")
    ci_low, ci_high = bootstrap_ci(arr)
    passed = bool(np.isfinite(mean_delta) and np.isfinite(ci_low) and mean_delta >= 0.005 and ci_low > 0.0)
    return {
        "passes_d161": passed,
        "mean_delta_covered": round(mean_delta, 6),
        "ci95": [round(ci_low, 6), round(ci_high, 6)],
    }


def _evaluate_arm_for_critic(
    motor: np.ndarray,
    bridge: np.ndarray,
    cand_mask: np.ndarray,
    covered_mask: np.ndarray,
    fav_rows: list[int],
    covered_fav_rows: list[int],
) -> dict:
    combined = combine_scores(motor, bridge, covered_mask, BRIDGE_WEIGHT)
    pct_motor_cov = mean_percentile(motor, covered_mask, covered_fav_rows)
    pct_comb_cov = mean_percentile(combined, covered_mask, covered_fav_rows)
    pct_bridge_cov = mean_percentile(bridge, covered_mask, covered_fav_rows)
    pct_motor_all = mean_percentile(motor, cand_mask, fav_rows)
    pct_comb_all = mean_percentile(combined, cand_mask, fav_rows)

    diag: dict[str, float] = {}
    for w_d in DIAGNOSTIC_WEIGHTS:
        c_d = combine_scores(motor, bridge, covered_mask, w_d)
        diag[str(w_d)] = round(mean_percentile(c_d, covered_mask, covered_fav_rows) - pct_motor_cov, 6)

    nz_share = float(np.mean(bridge[covered_mask] != 0.0)) if covered_mask.any() else 0.0
    return {
        "pct_motor_covered": round(pct_motor_cov, 6),
        "pct_combined_covered": round(pct_comb_cov, 6),
        "delta_covered": round(pct_comb_cov - pct_motor_cov, 6),
        "pct_bridge_only_covered": round(pct_bridge_cov, 6),
        "pct_motor_all": round(pct_motor_all, 6),
        "pct_combined_all": round(pct_comb_all, 6),
        "delta_all": round(pct_comb_all - pct_motor_all, 6),
        "recall50_motor_all": round(recall_at_k(motor, cand_mask, fav_rows, 50), 5),
        "recall50_combined_all": round(recall_at_k(combined, cand_mask, fav_rows, 50), 5),
        "bridge_nonzero_share_covered": round(nz_share, 5),
        "diagnostic_deltas": diag,
    }


def _summarize_panel(rows: list[dict], arm: str) -> dict:
    deltas_cov = [r[arm]["delta_covered"] for r in rows]
    gate = passes_d161(deltas_cov)
    diag_summary = {}
    for w_d in DIAGNOSTIC_WEIGHTS:
        key = str(w_d)
        d_vals = [r[arm]["diagnostic_deltas"][key] for r in rows]
        diag_summary[key] = {
            "mean_delta_covered": round(float(np.mean(d_vals)), 6),
            "n_improved": int(sum(d > 0 for d in d_vals)),
        }
    return {
        **gate,
        "n_critics": len(rows),
        "n_improved": int(sum(d > 0 for d in deltas_cov)),
        "mean_pct_motor_covered": round(float(np.mean([r[arm]["pct_motor_covered"] for r in rows])), 6),
        "mean_pct_combined_covered": round(float(np.mean([r[arm]["pct_combined_covered"] for r in rows])), 6),
        "mean_bridge_only": round(float(np.mean([r[arm]["pct_bridge_only_covered"] for r in rows])), 6),
        "mean_nonzero_share": round(float(np.mean([r[arm]["bridge_nonzero_share_covered"] for r in rows])), 5),
        "mean_pct_motor_all": round(float(np.mean([r[arm]["pct_motor_all"] for r in rows])), 6),
        "mean_pct_combined_all": round(float(np.mean([r[arm]["pct_combined_all"] for r in rows])), 6),
        "mean_delta_all": round(float(np.mean([r[arm]["delta_all"] for r in rows])), 6),
        "mean_recall50_motor_all": round(float(np.mean([r[arm]["recall50_motor_all"] for r in rows])), 5),
        "mean_recall50_combined_all": round(float(np.mean([r[arm]["recall50_combined_all"] for r in rows])), 5),
        "diagnostic_weights": diag_summary,
    }


def run_evaluation(
    data_dir: Path,
    cache_dir: Path,
    critics_dir: Path = Path("data/curated/critics_profiles"),
) -> dict:
    """Run the full D-161 evaluation across curated_4 and rt_panel_30."""
    cat = load_catalog(data_dir)
    rt_df, dataset_stats = load_and_match_rt(cat, cache_dir)

    curated_panel = _load_curated_panel(cat, critics_dir)
    exclude_norms = set(CURATED_CRITICS_MAP.values())
    rt_panel = _select_rt_panel(rt_df, cat, exclude_norms)

    all_panel = curated_panel + rt_panel
    target_norms = {entry["critic_name_norm"] for entry in all_panel}

    # Global movie review counts in RT
    n_cat = cat.df.height
    global_movie_cnt = np.zeros(n_cat, dtype=np.int32)
    for tc, cnt_val in rt_df.group_by("tconst").len().iter_rows():
        r_idx = cat.idx.get(tc)
        if r_idx is not None:
            global_movie_cnt[r_idx] = int(cnt_val)

    # Critic movie review counts in RT for LOO
    critic_movie_cnt: dict[str, np.ndarray] = {}
    for t_norm in target_norms:
        arr = np.zeros(n_cat, dtype=np.int32)
        critic_movie_cnt[t_norm] = arr
    for tc, c_norm, cnt_val in (
        rt_df.filter(pl.col("critic_name_norm").is_in(list(target_norms)))
        .group_by(["tconst", "critic_name_norm"])
        .len()
        .iter_rows()
    ):
        r_idx = cat.idx.get(tc)
        if r_idx is not None:
            critic_movie_cnt[c_norm][r_idx] = int(cnt_val)

    global_df, critic_df, global_movie_tf, critic_movie_tf = _prepare_tfidf_structures(
        rt_df, cat, target_norms
    )
    sum_emb, cnt_emb, target_reviews, curated_embs = _encode_minilm_corpus(
        rt_df, cat, target_norms, curated_panel, cache_dir
    )

    votes = cat.df["num_votes"].to_numpy()
    tconsts = cat.df["tconst"].to_list()
    recommendable = votes >= MIN_VOTES

    curated_rows: list[dict] = []
    rt_rows: list[dict] = []

    for idx, entry in enumerate(all_panel):
        if idx % 5 == 0:
            print(f"[rt_full] Evaluating critic {idx + 1}/{len(all_panel)} ({entry['id']})...")
        user: UserVector = entry["user"]
        seen_set = set(user.seen)
        cand_mask = recommendable & np.array([t not in seen_set for t in tconsts], dtype=bool)
        loo_cnt = global_movie_cnt - critic_movie_cnt[entry["critic_name_norm"]]
        covered_mask = cand_mask & (loo_cnt >= MIN_MOVIE_REVIEWS)

        fav_rows = [cat.idx[t] for t in entry["fav_tconsts"] if t in cat.idx and cand_mask[cat.idx[t]]]
        covered_fav_rows = [r for r in fav_rows if covered_mask[r]]

        motor = score(user, cat)
        b_tfidf = compute_tfidf_bridge(
            entry["hist"],
            entry["critic_name_norm"],
            covered_mask,
            global_df,
            critic_df,
            global_movie_tf,
            critic_movie_tf,
            n_cat,
        )
        b_minilm = compute_minilm_bridge(
            entry,
            covered_mask,
            sum_emb,
            cnt_emb,
            target_reviews,
            curated_embs,
            n_cat,
        )

        row_res = {
            "id": entry["id"],
            "n_cand": int(cand_mask.sum()),
            "n_covered": int(covered_mask.sum()),
            "n_fav_all": len(fav_rows),
            "n_fav_covered": len(covered_fav_rows),
            "tfidf": _evaluate_arm_for_critic(
                motor, b_tfidf, cand_mask, covered_mask, fav_rows, covered_fav_rows
            ),
            "minilm": _evaluate_arm_for_critic(
                motor, b_minilm, cand_mask, covered_mask, fav_rows, covered_fav_rows
            ),
        }
        if entry["is_curated"]:
            curated_rows.append(row_res)
        else:
            rt_rows.append(row_res)

    return {
        "config": {
            "bridge_weight": BRIDGE_WEIGHT,
            "diagnostic_weights": list(DIAGNOSTIC_WEIGHTS),
            "top_k_words": TOP_K_WORDS,
            "min_movie_reviews": MIN_MOVIE_REVIEWS,
            "panel_size": PANEL_SIZE,
            "min_critic_reviews": MIN_CRITIC_REVIEWS,
            "min_critic_std": MIN_CRITIC_STD,
            "min_critic_favs": MIN_CRITIC_FAVS,
            "n_favorites": N_FAVORITES,
            "seed": SEED,
            "minilm_model": MINILM_MODEL,
        },
        "dataset": dataset_stats,
        "rt_panel_30": {
            "summary": {
                "tfidf": _summarize_panel(rt_rows, "tfidf"),
                "minilm": _summarize_panel(rt_rows, "minilm"),
            },
            "per_critic": rt_rows,
        },
        "curated_4": {
            "summary": {
                "tfidf": _summarize_panel(curated_rows, "tfidf"),
                "minilm": _summarize_panel(curated_rows, "minilm"),
            },
            "per_critic": curated_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="D-161 review bridge evaluation on full RT corpus.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/rt_full"))
    parser.add_argument("--critics-dir", type=Path, default=Path("data/curated/critics_profiles"))
    parser.add_argument("--out", type=Path, default=Path("reports/review_bridge_full.json"))
    args = parser.parse_args()

    os.environ["DATA_DIR"] = str(args.data_dir)
    report = run_evaluation(args.data_dir, args.cache_dir, args.critics_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"[rt_full] Report written to {args.out}")
    print("[rt_full] rt_panel_30 summary:", json.dumps(report["rt_panel_30"]["summary"], indent=2))
    print("[rt_full] curated_4 summary:", json.dumps(report["curated_4"]["summary"], indent=2))


if __name__ == "__main__":
    main()
