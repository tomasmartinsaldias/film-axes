"""Which way of reading a review agrees more with the film it is about: anchors plus affine, or a Ridge (D-113).

Each review of the local Letterboxd exports is read by both methods and compared with the axes of its film
(catalog_7axes). The Ridge is fit on the doc_text of the 500 labelled films, never on the reviewed film or its
director. Prints aggregates only; people are P1..Pn, ordered by number of reviews.

Criterion, fixed before looking at any review: the Ridge is adopted only if its mean across people (Spearman per
person and axis, averaged) is higher than the anchors' with all reviews and with reviews of 100+ characters, and it
is higher for most people.

Usage: python ml/offline/compare_review_readers.py [--artifacts data/artifacts] [--exports data/raw/letterboxd]
"""

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from calibrate_minilm import fit_ridge, gold_films, predict
from compare_doc_text import director_groups
from contracts.schemas import AXES
from ml.engine import letterboxd_parser
from ml.engine.catalog import load_catalog
from ml.engine.text_encoder_onnx import REVIEW_CHUNKS, encode_texts

ROOT = Path(__file__).resolve().parents[2]
MIN_REVIEWS = 10
SHORT = 100  # characters


def anchor_reader(x: np.ndarray, y: np.ndarray):
    """The method being challenged: similarity to the positive anchor minus to the negative one, then a per-axis
    affine map fit on the labelled films."""
    spec = yaml.safe_load((ROOT / "data/curated/anchors_14.yaml").read_text(encoding="utf-8"))["axes"]
    difference = np.zeros((len(AXES), x.shape[1]))
    for k, axis in enumerate(AXES):
        poles = []
        for pole in ("pos", "neg"):
            mean = encode_texts([spec[axis][pole]["es"], spec[axis][pole]["en"]]).mean(0)
            poles.append(mean / np.linalg.norm(mean))
        difference[k] = poles[0] - poles[1]
    maps = [np.polyfit(x @ difference[k], y[:, k], 1) for k in range(len(AXES))]

    def read(texts):
        z = encode_texts(texts) @ difference.T
        return np.clip(np.column_stack([np.polyval(m, z[:, k]) for k, m in enumerate(maps)]), -1, 1).astype(np.float32)

    return read


def agreement(people: list[dict], method: str, keep, truth: str = "m") -> tuple[np.ndarray, list]:
    """(n people, 7) Spearman, only people with MIN_REVIEWS in the subset; and which ones."""
    rows, used = [], []
    for n, person in enumerate(people):
        mask = keep(person)
        if mask.sum() >= MIN_REVIEWS:
            p, t = person[method][mask], person[truth][mask]
            rows.append([spearmanr(p[:, k], t[:, k]).statistic for k in range(len(AXES))])
            used.append(n + 1)
    return np.array(rows).reshape(-1, len(AXES)), used


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--exports", type=Path, default=ROOT / "data/raw/letterboxd")
    args = parser.parse_args()
    os.environ["DATA_DIR"] = str(args.artifacts)
    cat = load_catalog(args.artifacts)

    gold, x, y = gold_films(args.artifacts)
    truth_by_film = dict(zip(gold["tconst"], y))

    exports = []
    for path in sorted(args.exports.glob("*.zip")):
        history, watchlist, _ = letterboxd_parser.parse_letterboxd_zip(path.read_bytes(), cat)
        exports.append((history, watchlist, [h for h in history if h.review]))
    exports.sort(key=lambda e: len(e[2]))

    directors = cat.df["director_ids"].to_list()
    reviewed = sorted({h.tconst for *_, items in exports for h in items})
    films = gold["tconst"].to_list() + reviewed
    groups = director_groups([directors[cat.idx[t]] for t in films])
    gold_groups, film_group = groups[:gold.height], dict(zip(reviewed, groups[gold.height:]))
    models = []  # (models, director groups they never saw)
    for train, held in GroupKFold(5).split(x, y, gold_groups):
        models.append((fit_ridge(x[train], y[train]), set(gold_groups[held])))
    everything = fit_ridge(x, y)

    def ridge_reader(items, max_chunks=None):
        """The model that did not see the film's director, for films whose director is among the 500."""
        def read(texts):
            vectors = encode_texts(texts, max_chunks)
            out = np.zeros((len(texts), len(AXES)), dtype=np.float32)
            film_of = {h.review: h.tconst for h in items}
            for i, text in enumerate(texts):
                group = film_group[film_of[text]]
                chosen = next((m for m, unseen in models if group in unseen), everything)
                out[i] = predict(chosen, vectors[i:i + 1])[0]
            return out

        return read

    anchors = anchor_reader(x, y)
    people = []
    for _, _, items in exports:
        texts = [h.review for h in items]
        people.append({
            "anchors": anchors(texts).astype(np.float64),
            "ridge": ridge_reader(items)(texts).astype(np.float64),
            "m": cat.M[[cat.idx[h.tconst] for h in items]].astype(np.float64),
            "gold": np.array([truth_by_film.get(h.tconst, np.full(7, np.nan)) for h in items]),
            "length": np.array([len(t) for t in texts]),
            "in_gold": np.array([h.tconst in truth_by_film for h in items]),
        })
    print("reviews per person:", {f"P{n + 1}": len(p["length"]) for n, p in enumerate(people)},
          "| total", sum(len(p["length"]) for p in people))
    print("median characters:", [int(np.median(p["length"])) for p in people])

    subsets = [("all reviews vs film axes", lambda p: np.ones(len(p["length"]), bool), "m"),
               (f"reviews of {SHORT}+ characters vs film axes", lambda p: p["length"] >= SHORT, "m"),
               ("films among the 500 vs their labels", lambda p: p["in_gold"], "gold")]
    for title, keep, truth in subsets:
        print(f"\n== {title} (Spearman, mean across people)")
        print(f"{'':10s}" + "".join(f"{a[:8]:>10s}" for a in AXES) + f"{'mean':>10s}")
        results = {}
        for method in ("anchors", "ridge"):
            table, used = agreement(people, method, keep, truth)
            results[method] = table.mean(1)
            print(f"{method:10s}" + "".join(f"{v:10.2f}" for v in table.mean(0)) + f"{table.mean():10.3f}")
        print("per person:", "  ".join(f"P{n} {a:.2f}/{r:.2f}"
                                       for n, a, r in zip(used, results["anchors"], results["ridge"])))
        print(f"ridge higher for {(results['ridge'] > results['anchors']).sum()} of {len(used)} people")
        pooled = {k: np.vstack([p[k][keep(p)] for p in people]) for k in ("anchors", "ridge", truth)}
        print(f"pooled (dominated by the heaviest reviewer, n={len(pooled[truth])}): " + "  ".join(
            f"{m} {np.mean([spearmanr(pooled[m][:, k], pooled[truth][:, k]).statistic for k in range(7)]):.3f}"
            for m in ("anchors", "ridge")))

    print("\n== cutting long reviews: ridge, mean across people; seconds to read all the reviews")
    for max_chunks in (1, 2, 3, 4, None):
        seconds = 0.0
        for person, (_, _, items) in zip(people, exports):
            start = time.perf_counter()
            person["cut"] = ridge_reader(items, max_chunks)([h.review for h in items]).astype(np.float64)
            seconds += time.perf_counter() - start
        totals = [agreement(people, "cut", keep, truth)[0].mean() for _, keep, truth in subsets[:2]]
        print(f"{max_chunks or 'all'} chunks: all {totals[0]:.3f}, {SHORT}+ characters {totals[1]:.3f}, {seconds:.1f} s")

    print("\n== effect on the profile (not a truth): mean absolute change of u against the numeric u")
    for n, (history, watchlist, items) in enumerate(exports, 1):
        numeric = [replace(h, review=None) for h in history]
        vectors = {"numeric": np.array(letterboxd_parser.user_from_history(numeric, watchlist, cat).u)}
        for name, reader in (("anchors", anchors), ("ridge", ridge_reader(items, REVIEW_CHUNKS))):
            letterboxd_parser.project_reviews = reader
            vectors[name] = np.array(letterboxd_parser.user_from_history(history, watchlist, cat).u)
        change = {m: np.abs(vectors[m] - vectors["numeric"]) for m in ("anchors", "ridge")}
        print(f"P{n}: anchors mean {change['anchors'].mean():.3f} max {change['anchors'].max():.3f} | "
              f"ridge mean {change['ridge'].mean():.3f} max {change['ridge'].max():.3f} | "
              f"anchors vs ridge max {np.abs(vectors['anchors'] - vectors['ridge']).max():.3f}")


if __name__ == "__main__":
    main()
