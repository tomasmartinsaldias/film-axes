"""Select 4 maximally distinct critics using Rating + Weighted TF-IDF (pos/neg dictionary + SVD).

Reads:
- data/cache/rt_critics_clean.parquet

Usage:
    python pipeline/06b_select_critics_tfidf.py
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "cache" / "rt_critics_clean.parquet"

MIN_REVIEWS = 800
MIN_STD = 0.95
MIN_SHARED_MOVIES = 100
N_POS_WORDS = 400
N_NEG_WORDS = 400
N_VAR_WORDS = 400
SVD_K = 12
W_RATING = 0.65
W_TEXT = 0.35

_TOKEN_RE = re.compile(r"[a-z]{3,}")
STOPWORDS = {
    "the", "and", "that", "this", "with", "for", "are", "but", "not", "you",
    "all", "can", "had", "her", "was", "one", "our", "out", "has", "have",
    "his", "how", "its", "may", "new", "now", "old", "see", "two", "way",
    "who", "boy", "did", "she", "use", "him", "more", "than", "them", "been",
    "from", "into", "just", "like", "make", "many", "over", "such", "take",
    "then", "they", "very", "well", "were", "what", "when", "will", "would",
    "about", "after", "could", "first", "other", "their", "there", "these",
    "thing", "those", "which", "while", "where", "being", "most", "much",
    "only", "some", "even", "also", "back", "good", "know", "look", "best",
    "bad", "worse", "worst", "better", "pretty", "trying", "minutes", "minute",
    "pixar", "disney", "marvel", "film", "movie", "movies", "films", "story",
    "director", "cast", "characters", "character", "plot", "time", "still",
    "never", "really", "little", "does", "doesn", "isn", "don", "didn",
    "wasn", "aren", "too", "yet", "off", "own", "here", "both", "each",
    "few", "might", "must", "should", "same", "through", "between", "because",
    "though", "without", "another", "around", "before", "every", "found",
    "going", "great", "having", "however", "seems", "something", "sometimes",
    "until", "whose", "within", "years", "year", "either", "nothing", "enough",
    "makes", "made", "feel", "feels", "seen", "watch", "watching", "work",
    "works", "way", "things", "comes", "gets", "give", "gives", "put", "set",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def build_pos_neg_dictionary(
    df: pl.DataFrame,
) -> tuple[dict[str, int], np.ndarray, list[tuple[str, float]], set[str]]:
    """Build a dictionary of 400 pos + 400 neg (log-odds) + 400 high-variance aesthetic words."""
    pos_texts = df.filter(pl.col("rating_5") >= 4.5)["review_content"].to_list()
    neg_texts = df.filter(pl.col("rating_5") <= 1.5)["review_content"].to_list()

    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()
    df_counts: Counter[str] = Counter()

    for t in pos_texts:
        toks = set(tokenize(t))
        pos_counts.update(toks)
        df_counts.update(toks)
    for t in neg_texts:
        toks = set(tokenize(t))
        neg_counts.update(toks)
        df_counts.update(toks)

    n_pos = len(pos_texts)
    n_neg = len(neg_texts)
    alpha = 10.0  # Laplace smoothing to suppress rare-word noise

    scored: list[tuple[str, float]] = []
    for word, total_df in df_counts.items():
        if total_df < 60:
            continue
        p_pos = (pos_counts[word] + alpha) / (n_pos + 2 * alpha)
        p_neg = (neg_counts[word] + alpha) / (n_neg + 2 * alpha)
        log_odds = math.log(p_pos / p_neg)
        scored.append((word, log_odds))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_pos = scored[:N_POS_WORDS]
    top_neg = scored[-N_NEG_WORDS:]
    used = {w for w, _ in top_pos} | {w for w, _ in top_neg}

    # High-variance words across all reviews (words used in both 5-star and 1-star reviews)
    sum_r: dict[str, float] = {}
    sum_r2: dict[str, float] = {}
    cnt_all: dict[str, int] = {}
    for rating, text in df.select("rating_5", "review_content").iter_rows():
        r = float(rating)
        for tok in set(tokenize(text)):
            if tok in used:
                continue
            cnt_all[tok] = cnt_all.get(tok, 0) + 1
            sum_r[tok] = sum_r.get(tok, 0.0) + r
            sum_r2[tok] = sum_r2.get(tok, 0.0) + r * r

    var_scored: list[tuple[str, float]] = []
    for tok, c in cnt_all.items():
        if c < 400:
            continue
        mean = sum_r[tok] / c
        var = max(0.0, (sum_r2[tok] / c) - mean * mean)
        var_scored.append((tok, math.sqrt(var)))

    var_scored.sort(key=lambda x: x[1], reverse=True)
    top_var = var_scored[:N_VAR_WORDS]
    var_words = {w for w, _ in top_var}

    selected = top_pos + top_neg + top_var
    vocab = {w: idx for idx, (w, _) in enumerate(selected)}

    # IDF over full corpus
    n_total = df.height
    idf = np.array(
        [
            math.log((1.0 + n_total) / (1.0 + (cnt_all.get(w) or df_counts[w]))) + 1.0
            for w, _ in selected
        ],
        dtype=np.float64,
    )
    return vocab, idf, selected, var_words


def build_critic_tfidf_vectors(
    df: pl.DataFrame,
    critics: list[str],
    vocab: dict[str, int],
    idf: np.ndarray,
) -> np.ndarray:
    """Weighted average of review TF-IDF vectors per critic, weighted by centered rating."""
    v_size = len(vocab)
    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []

    critic_map = {c: i for i, c in enumerate(critics)}
    sub = df.filter(pl.col("critic_name").is_in(critics))

    # Mean rating per critic for centering
    means = dict(
        sub.group_by("critic_name").agg(pl.col("rating_5").mean()).iter_rows()
    )

    acc = np.zeros((len(critics), v_size), dtype=np.float64)
    weight_sum = np.zeros(len(critics), dtype=np.float64)

    for c_name, rating, text in sub.select("critic_name", "rating_5", "review_content").iter_rows():
        ci = critic_map[c_name]
        w = float(rating) - means[c_name]
        if abs(w) < 1e-6:
            continue
        counts: Counter[int] = Counter()
        for tok in tokenize(text):
            if tok in vocab:
                counts[vocab[tok]] += 1
        if not counts:
            continue
        idxs = np.array(list(counts.keys()), dtype=np.int32)
        tfs = np.array(list(counts.values()), dtype=np.float64)
        vec = tfs * idf[idxs]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
            acc[ci, idxs] += w * vec
            weight_sum[ci] += abs(w)

    for ci in range(len(critics)):
        if weight_sum[ci] > 0:
            acc[ci] /= weight_sum[ci]

    # Compress with TruncatedSVD (scipy.sparse.linalg.svds)
    mat = csr_matrix(acc)
    u, s, _vt = svds(mat, k=SVD_K)
    # svds returns singular values in ascending order; reverse and scale by s
    u = u[:, ::-1] * s[::-1]
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return u / norms, acc


def compute_rating_distance_matrix(df: pl.DataFrame, critics: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise 1 - Pearson(r_A, r_B) on shared movies, plus shared counts."""
    n = len(critics)
    sub = df.filter(pl.col("critic_name").is_in(critics)).select("critic_name", "tconst", "rating_5")
    by_critic: dict[str, dict[str, float]] = {c: {} for c in critics}
    for c, tc, r in sub.iter_rows():
        by_critic[c][tc] = float(r)

    d_rat = np.full((n, n), np.nan, dtype=np.float64)
    shared = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        d_rat[i, i] = 0.0
        di = by_critic[critics[i]]
        for j in range(i + 1, n):
            dj = by_critic[critics[j]]
            common = di.keys() & dj.keys()
            shared[i, j] = shared[j, i] = len(common)
            if len(common) >= MIN_SHARED_MOVIES:
                va = np.array([di[k] for k in common])
                vb = np.array([dj[k] for k in common])
                if va.std() > 0 and vb.std() > 0:
                    r = float(np.corrcoef(va, vb)[0, 1])
                    d = 1.0 - r
                    d_rat[i, j] = d_rat[j, i] = d
    return d_rat, shared


def select_quartet_maxmin(dist: np.ndarray, valid: np.ndarray) -> tuple[list[int], float]:
    """Greedy farthest-first seeded from every valid pair + 1-swap local search."""
    n = dist.shape[0]
    best_q: list[int] = []
    best_min_d = -1.0

    # Try every valid pair as starting seed
    for i in range(n):
        for j in range(i + 1, n):
            if not valid[i, j]:
                continue
            q = [i, j]
            while len(q) < 4:
                best_cand = -1
                best_cand_d = -1.0
                for c in range(n):
                    if c in q:
                        continue
                    if not all(valid[c, m] for m in q):
                        continue
                    md = min(dist[c, m] for m in q)
                    if md > best_cand_d:
                        best_cand_d = md
                        best_cand = c
                if best_cand == -1:
                    break
                q.append(best_cand)
            if len(q) == 4:
                min_d = min(dist[q[a], q[b]] for a in range(4) for b in range(a + 1, 4))
                if min_d > best_min_d:
                    best_min_d = min_d
                    best_q = q

    return best_q, best_min_d


def select_quartet_kmedoids(dist_full: np.ndarray, n_clusters: int = 4, n_restarts: int = 30) -> tuple[list[int], list[int], float]:
    """Run PAM / K-Medoids on the NxN distance matrix with deterministic restarts."""
    n = dist_full.shape[0]
    rng = np.random.default_rng(42)
    best_medoids: list[int] = []
    best_labels: list[int] = []
    best_cost = float("inf")

    for r in range(n_restarts):
        if r == 0:
            # Farthest-first init from most central critic
            first = int(np.argmin(dist_full.mean(axis=1)))
            medoids = [first]
            while len(medoids) < n_clusters:
                nxt = int(np.argmax(np.min(dist_full[:, medoids], axis=1)))
                medoids.append(nxt)
        else:
            medoids = rng.choice(n, size=n_clusters, replace=False).tolist()

        for _ in range(50):
            labels = np.argmin(dist_full[:, medoids], axis=1)
            new_medoids = []
            for k in range(n_clusters):
                members = np.where(labels == k)[0]
                if len(members) == 0:
                    new_medoids.append(medoids[k])
                    continue
                sub_d = dist_full[np.ix_(members, members)].sum(axis=1)
                new_medoids.append(int(members[int(np.argmin(sub_d))]))
            if set(new_medoids) == set(medoids):
                break
            medoids = new_medoids

        labels = np.argmin(dist_full[:, medoids], axis=1)
        cost = float(sum(dist_full[i, medoids[labels[i]]] for i in range(n)))
        if cost < best_cost:
            best_cost = cost
            best_medoids = medoids
            best_labels = labels.tolist()

    return best_medoids, best_labels, best_cost


def _print_quartet_report(
    title: str,
    indices: list[int],
    critics: list[str],
    cand_df: pl.DataFrame,
    df: pl.DataFrame,
    raw_acc: np.ndarray,
    inv_vocab: dict[int, str],
    var_idx: list[int],
    d_rat: np.ndarray,
    d_text: np.ndarray,
    d_comb: np.ndarray,
    shared: np.ndarray,
    cluster_sizes: dict[int, int] | None = None,
) -> None:
    print(f"\n==================== {title} ====================")
    for idx in indices:
        c = critics[idx]
        row = cand_df.filter(pl.col("critic_name") == c).row(0, named=True)
        vec = raw_acc[idx]
        var_scores = [(inv_vocab[k], vec[k]) for k in var_idx]
        var_scores.sort(key=lambda x: x[1], reverse=True)
        var_pos = [w for w, _ in var_scores[:5]]
        var_neg = [w for w, _ in var_scores[-5:][::-1]]

        cdf = df.filter(pl.col("critic_name") == c)
        base_res = float(cdf["residual_10"].mean())
        g_res = []
        for g in ["Horror", "Documentary", "Action", "Comedy", "Sci-Fi", "Drama", "Animation"]:
            gdf = cdf.filter(pl.col("genres").list.contains(g))
            if gdf.height >= 20:
                g_res.append((g, round(float(gdf["residual_10"].mean()) - base_res, 2)))
        g_res.sort(key=lambda x: x[1], reverse=True)

        loves = cdf.sort("residual_10", descending=True).head(4)["cat_title"].to_list()
        hates = cdf.sort("residual_10").head(4)["cat_title"].to_list()
        c_info = f" | cluster_size={cluster_sizes[idx]}" if cluster_sizes else ""
        print(f"\n* {c} ({row['pub']}) | n={row['n']}, std={row['std_r']:.2f}{c_info}")
        print(f"  High-var words (+): {var_pos} | (-): {var_neg}")
        print(f"  Genre contrast: {g_res}")
        print(f"  +residual: {loves} | -residual: {hates}")

    print("\n  Pairwise breakdown:")
    for a_i in range(len(indices)):
        for b_i in range(a_i + 1, len(indices)):
            ia, ib = indices[a_i], indices[b_i]
            r_rat = 1.0 - d_rat[ia, ib] if not np.isnan(d_rat[ia, ib]) else float("nan")
            cos_txt = 1.0 - d_text[ia, ib]
            print(
                f"    {critics[ia][:22]:22s} vs {critics[ib][:22]:22s}: "
                f"r_rating={r_rat:+.3f} | cos_text={cos_txt:+.3f} | "
                f"D={d_comb[ia, ib]:.3f} (shared={shared[ia, ib]})"
            )


def main() -> None:
    df = pl.read_parquet(CACHE_PATH)
    vocab, idf, scored, var_words = build_pos_neg_dictionary(df)
    inv_vocab = {idx: w for w, idx in vocab.items()}

    cand_df = (
        df.group_by("critic_name")
        .agg([
            pl.len().alias("n"),
            pl.col("rating_5").std().alias("std_r"),
            pl.col("rating_5").mean().alias("mean_r"),
            pl.col("publisher_name").first().alias("pub"),
        ])
        .filter((pl.col("n") >= MIN_REVIEWS) & (pl.col("std_r") >= MIN_STD))
        .sort("n", descending=True)
    )
    critics = cand_df["critic_name"].to_list()
    print(f"Candidate critics (n>={MIN_REVIEWS}, std>={MIN_STD}): {len(critics)}")

    text_svd, raw_acc = build_critic_tfidf_vectors(df, critics, vocab, idf)
    d_text = 1.0 - (text_svd @ text_svd.T)
    d_rat, shared = compute_rating_distance_matrix(df, critics)

    valid = (~np.isnan(d_rat)) & (shared >= MIN_SHARED_MOVIES)
    median_d_rat = float(np.nanmedian(d_rat))
    d_rat_filled = np.where(valid, d_rat, median_d_rat)
    d_comb_full = W_RATING * d_rat_filled + W_TEXT * d_text
    np.fill_diagonal(d_comb_full, 0.0)
    d_comb = np.where(valid, d_comb_full, -1.0)

    var_idx = [vocab[w] for w in var_words]

    # Method 1: Max-Min (extremes)
    quartet_mm, min_d = select_quartet_maxmin(d_comb, valid)
    _print_quartet_report(
        f"METHOD 1: MAX-MIN (min pairwise D = {min_d:.3f})",
        quartet_mm, critics, cand_df, df, raw_acc, inv_vocab, var_idx,
        d_rat, d_text, d_comb_full, shared,
    )

    # Method 2: K-Medoids (4 cluster exponents)
    medoids, labels, total_cost = select_quartet_kmedoids(d_comb_full, n_clusters=4)
    cluster_sizes = {m: int(sum(1 for lb in labels if lb == k)) for k, m in enumerate(medoids)}
    _print_quartet_report(
        f"METHOD 2: K-MEDOIDS (4 clusters, total cost = {total_cost:.2f})",
        medoids, critics, cand_df, df, raw_acc, inv_vocab, var_idx,
        d_rat, d_text, d_comb_full, shared, cluster_sizes=cluster_sizes,
    )


if __name__ == "__main__":
    main()
