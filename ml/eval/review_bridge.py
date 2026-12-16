"""Bounded D-160 evaluation: lexical bridge from distinctive review words to LOO critic reviews.

    python -m ml.eval.review_bridge --data-dir data/artifacts
"""

import argparse
import copy
import csv
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from contracts.schemas import HistoryItem
from ml.engine import review_words as rw
from ml.engine.catalog import Catalog, load_catalog
from ml.engine.hybrid_scorer import MIN_VOTES, score
from ml.engine.letterboxd_parser import parse_letterboxd_zip, user_from_history
from ml.eval.critics import _rank_metrics, _zip_critic

BRIDGE_WEIGHT = 0.10
TOP_K_WORDS = 30


def background_without_critic(bg: rw.ReviewBackground, hist: list[HistoryItem]) -> rw.ReviewBackground:
    """Return a copy of `bg` with the target critic's review token document frequencies subtracted."""
    sources = copy.deepcopy(bg.sources)
    en_counts = sources.get("critics", {}).get("lang", {}).get("en")
    if isinstance(en_counts, dict):
        for item in hist:
            text = (item.review or "").strip()
            if not text:
                continue
            for token in set(rw.tokenize(text)):
                if token in en_counts:
                    remaining = en_counts[token] - 1
                    if remaining > 0:
                        en_counts[token] = remaining
                    else:
                        del en_counts[token]
    return rw.ReviewBackground(sources=sources)


def build_loo_corpus(
    histories: Mapping[str, list[HistoryItem]],
    target_slug: str,
    valid_tconsts: Iterable[str] | set[str] | Mapping[str, int],
) -> dict[str, list[str]]:
    """Build leave-one-out tokenized+folded review corpus per tconst from all other critics."""
    valid = valid_tconsts if isinstance(valid_tconsts, (set, Mapping)) else set(valid_tconsts)
    reviews_by_tconst: dict[str, list[str]] = {}
    for slug, hist in histories.items():
        if slug == target_slug:
            continue
        for item in hist:
            if item.tconst in valid and item.review and item.review.strip():
                reviews_by_tconst.setdefault(item.tconst, []).append(item.review)

    corpus: dict[str, list[str]] = {}
    for tconst, revs in reviews_by_tconst.items():
        tokens = [rw.fold(w, "en") for rev in revs for w in rw.tokenize(rev)]
        if tokens:
            corpus[tconst] = tokens
    return corpus


def bridge_scores(
    query_words: list[str],
    loo_corpus: Mapping[str, list[str]],
    idx: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """TF-IDF cosine similarity between folded query words and LOO corpus docs."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    n_films = len(idx)
    scores = np.zeros(n_films, dtype=np.float64)
    has_other_review = np.zeros(n_films, dtype=bool)
    for tconst in loo_corpus:
        if tconst in idx:
            has_other_review[idx[tconst]] = True

    query_tokens = [rw.fold(w, "en") for w in query_words]
    n_query_words = len(query_tokens)
    if not loo_corpus or not query_tokens:
        return scores, has_other_review, n_query_words, 0

    tconsts = list(loo_corpus.keys())
    docs = [loo_corpus[t] for t in tconsts]

    vec = TfidfVectorizer(
        analyzer=lambda toks: toks,
        lowercase=False,
        sublinear_tf=True,
        norm="l2",
        min_df=1,
    )
    doc_matrix = vec.fit_transform(docs)
    query_vec = vec.transform([query_tokens])
    sims = np.asarray((doc_matrix @ query_vec.T).toarray()).ravel()

    for tconst, sim in zip(tconsts, sims):
        if tconst in idx:
            scores[idx[tconst]] = float(sim)

    n_query_in_vocab = sum(1 for t in query_tokens if t in vec.vocabulary_)
    return scores, has_other_review, n_query_words, n_query_in_vocab


def mean_percentile(scores: np.ndarray, mask: np.ndarray, relevant_rows: list[int]) -> float:
    """Mean D-133 percentile over relevant_rows within mask (0.5 = random, higher = better)."""
    if not relevant_rows or not np.any(mask):
        return float("nan")
    s = scores[mask]
    out = [float(np.mean(s < scores[r]) + 0.5 * np.mean(s == scores[r])) for r in relevant_rows]
    return float(np.mean(out))


def passes_d160(per_critic: Mapping[str, Mapping[str, float]]) -> bool:
    """D-160 decision rule: >= 3 of 4 critics improve on covered candidates and mean delta >= 0."""
    if not per_critic:
        return False
    deltas = [float(m["delta_covered"]) for m in per_critic.values()]
    n_improved = sum(1 for d in deltas if d > 0.0)
    mean_delta = float(np.mean(deltas))
    return bool(n_improved >= 3 and mean_delta >= 0.0)


def evaluate_review_bridge(
    cat: Catalog,
    bg: rw.ReviewBackground,
    critics_dir: Path = Path("data/curated/critics_profiles"),
) -> dict:
    """Run the D-160 leave-one-out lexical bridge evaluation across the 4 critics."""
    votes = cat.df["num_votes"].to_numpy()
    tconsts = cat.df["tconst"].to_list()
    recommendable = votes >= MIN_VOTES

    histories: dict[str, list[HistoryItem]] = {}
    users = {}
    favs_by_slug: dict[str, list[str]] = {}

    for pdir in sorted(critics_dir.iterdir()):
        if not pdir.is_dir():
            continue
        slug = pdir.name
        hist, _, _ = parse_letterboxd_zip(_zip_critic(pdir), cat)
        histories[slug] = hist
        users[slug] = user_from_history(hist, [], cat)
        with (pdir / "favorites.csv").open(encoding="utf-8") as f:
            favs_by_slug[slug] = [r["tconst"] for r in csv.DictReader(f)]

    per_critic: dict[str, dict[str, float | int]] = {}
    for slug in sorted(histories):
        hist = histories[slug]
        user = users[slug]
        seen_set = set(user.seen)
        cand_mask = recommendable & np.array([t not in seen_set for t in tconsts])

        loo_corpus = build_loo_corpus(histories, slug, cat.idx)
        query_words = rw.distinctive_words(hist, background_without_critic(bg, hist), k=TOP_K_WORDS)
        bridge, has_other_review, n_query_words, n_query_in_vocab = bridge_scores(query_words, loo_corpus, cat.idx)

        covered_mask = cand_mask & has_other_review
        fav_rows = [cat.idx[t] for t in favs_by_slug[slug] if t in cat.idx and cand_mask[cat.idx[t]]]
        covered_fav_rows = [r for r in fav_rows if covered_mask[r]]

        motor = score(user, cat)
        if covered_mask.any():
            b_cov = bridge[covered_mask]
            b_mean = float(b_cov.mean())
            b_std = float(b_cov.std())
            # Note: *_all is diagnostic only (covered items with bridge 0 get -b_mean/b_std vs 0.0 for uncovered, without affecting delta_covered).
            z_bridge = np.where(covered_mask, (bridge - b_mean) / b_std, 0.0) if b_std > 0.0 else np.zeros_like(bridge)
            motor_std_cov = float(motor[covered_mask].std())
            nonzero_share_cov = float(np.mean(b_cov > 0.0))
        else:
            z_bridge = np.zeros_like(bridge)
            motor_std_cov = 0.0
            nonzero_share_cov = 0.0

        combined = motor + BRIDGE_WEIGHT * motor_std_cov * z_bridge

        pct_motor_cov = mean_percentile(motor, covered_mask, covered_fav_rows)
        pct_comb_cov = mean_percentile(combined, covered_mask, covered_fav_rows)
        pct_bridge_cov = mean_percentile(bridge, covered_mask, covered_fav_rows)

        pct_motor_all = mean_percentile(motor, cand_mask, fav_rows)
        pct_comb_all = mean_percentile(combined, cand_mask, fav_rows)

        rank_motor = _rank_metrics(motor, cand_mask, fav_rows)
        rank_comb = _rank_metrics(combined, cand_mask, fav_rows)

        per_critic[slug] = {
            "pct_motor_covered": round(pct_motor_cov, 5),
            "pct_combined_covered": round(pct_comb_cov, 5),
            "delta_covered": round(pct_comb_cov - pct_motor_cov, 5),
            "pct_bridge_only_covered": round(pct_bridge_cov, 5),
            "pct_motor_all": round(pct_motor_all, 5),
            "pct_combined_all": round(pct_comb_all, 5),
            "delta_all": round(pct_comb_all - pct_motor_all, 5),
            "recall50_motor_all": rank_motor["recall50"],
            "recall50_combined_all": rank_comb["recall50"],
            "n_query_words": n_query_words,
            "n_query_in_vocab": n_query_in_vocab,
            "n_candidates_all": int(cand_mask.sum()),
            "n_candidates_covered": int(covered_mask.sum()),
            "n_favorites_all": len(fav_rows),
            "n_favorites_covered": len(covered_fav_rows),
            "bridge_nonzero_share_covered": round(nonzero_share_cov, 5),
        }

    deltas = [float(m["delta_covered"]) for m in per_critic.values()]
    return {
        "bridge_weight": BRIDGE_WEIGHT,
        "top_k_words": TOP_K_WORDS,
        "passes_d160": passes_d160(per_critic),
        "n_improved": sum(1 for d in deltas if d > 0.0),
        "mean_delta_covered": round(float(np.mean(deltas)), 5) if deltas else 0.0,
        "critics": per_critic,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--critics-dir", type=Path, default=Path("data/curated/critics_profiles"))
    parser.add_argument("--out", type=Path, default=Path("reports/review_bridge.json"))
    args = parser.parse_args()

    os.environ["DATA_DIR"] = str(args.data_dir)
    cat = load_catalog(args.data_dir)
    bg = rw.load_background(args.data_dir)
    report = evaluate_review_bridge(cat, bg, args.critics_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"D-160 pass={report['passes_d160']} "
        f"({report['n_improved']}/{len(report['critics'])} improved, "
        f"mean_delta_covered={report['mean_delta_covered']:+.5f})"
    )
    for slug, m in report["critics"].items():
        print(
            f"  {slug}: motor={m['pct_motor_covered']:.5f} comb={m['pct_combined_covered']:.5f} "
            f"delta={m['delta_covered']:+.5f} bridge_only={m['pct_bridge_only_covered']:.5f} "
            f"cov_favs={m['n_favorites_covered']}/{m['n_favorites_all']} "
            f"cov_cands={m['n_candidates_covered']}/{m['n_candidates_all']} "
            f"vocab={m['n_query_in_vocab']}/{m['n_query_words']}"
        )


if __name__ == "__main__":
    main()
