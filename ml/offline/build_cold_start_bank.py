"""Build the duel bank of the cold start test (doc 4 §4.2, contracts.md §4.1).

Per axis, pairs of well known films with similar rating that differ a lot on that axis and as little as possible on
the other six. No film or director appears twice, so duels do not repeat and a franchise cannot fill the bank.

Usage: python -m ml.offline.build_cold_start_bank [data_dir]
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import AXES

MIN_VOTES = 100_000
MIN_VOTES_PREFERRED = 300_000  # D-167
MIN_VOTES_FALLBACK = (200_000, 100_000)
MIN_RATING = 6.8
MIN_RATING_FALLBACK = 6.5
MAX_RATING_GAP = 0.5  # D-66
MIN_SEPARATION = 1.2
PAIRS_PER_AXIS = 15  # 105 unique pairs (210 films/directors); contract asks for >= 4
TIERS = (
    (MIN_VOTES_PREFERRED, MIN_RATING),
    (MIN_VOTES_FALLBACK[0], MIN_RATING_FALLBACK),
    (MIN_VOTES_FALLBACK[1], 0.0),
)


def build_bank(catalog: pl.DataFrame, pairs_per_axis: int = PAIRS_PER_AXIS) -> pl.DataFrame:
    films = catalog.filter(
        (pl.col("num_votes") >= MIN_VOTES) & pl.col("poster_path").is_not_null()
    ).sort("num_votes", "tconst", descending=[True, False])
    m = films.select([f"ax_{a}" for a in AXES]).to_numpy().astype(np.float64)
    rating = films["average_rating"].to_numpy()
    votes = films["num_votes"].to_numpy().astype(np.float64)
    tconsts, directors = films["tconst"].to_list(), films["director_ids"].to_list()

    candidates = []  # per axis, (off-axis distance, separation, row of the high film, row of the low film)
    similar = np.abs(rating[:, None] - rating[None, :]) <= MAX_RATING_GAP + 1e-6
    total = np.abs(m[:, None, :] - m[None, :, :]).sum(2)
    for k in range(len(AXES)):
        gap = m[:, k][:, None] - m[:, k][None, :]
        high, low = np.nonzero((gap > MIN_SEPARATION) & similar)
        off = total[high, low] - gap[high, low]
        score_pair = off - 0.15 * np.log10(np.minimum(votes[high], votes[low]) / 100_000.0)
        order = np.lexsort((low, high, -gap[high, low], score_pair))
        candidates.append([(float(off[i]), float(gap[high[i], low[i]]), int(high[i]), int(low[i])) for i in order])

    used_films: set[int] = set()
    used_directors: set[str] = set()
    rows: list[dict] = []
    axis_count = [0] * len(AXES)
    # Fill from the highest recognizability tier first; only fall back per axis when needed.
    for min_votes, min_rating in TIERS:
        elig = (votes >= min_votes) & (rating >= min_rating)
        cursor = [0] * len(AXES)
        for _ in range(pairs_per_axis):
            for k, axis in enumerate(AXES):
                if axis_count[k] >= pairs_per_axis:
                    continue
                while cursor[k] < len(candidates[k]):
                    off, separation, a, b = candidates[k][cursor[k]]
                    cursor[k] += 1
                    if not (elig[a] and elig[b]):
                        continue
                    people = set(directors[a]) | set(directors[b])
                    if {a, b} & used_films or people & used_directors or set(directors[a]) & set(directors[b]):
                        continue
                    used_films.update((a, b))
                    used_directors.update(people)
                    n = axis_count[k]
                    axis_count[k] += 1
                    hi, lo = (b, a) if n % 2 else (a, b)
                    rows.append({
                        "pair_id": f"{axis}-{n + 1:02d}",
                        "target_axis": axis,
                        "tconst_a": tconsts[hi],
                        "tconst_b": tconsts[lo],
                        "separation": separation,
                        "off_axis_dist": off,
                    })
                    break
    return pl.DataFrame(rows, schema={"pair_id": pl.String, "target_axis": pl.String, "tconst_a": pl.String,
                                      "tconst_b": pl.String, "separation": pl.Float32, "off_axis_dist": pl.Float32})


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/artifacts")
    catalog = pl.read_parquet(folder / "catalog_7axes.parquet")
    bank = build_bank(catalog)
    bank.write_parquet(folder / "cold_start_bank.parquet")
    names = {r["tconst"]: f"{r['title']} ({r['year']})"
             for r in catalog.select("tconst", "title", "year").iter_rows(named=True)}
    for r in bank.sort("target_axis", "pair_id").iter_rows(named=True):
        print(f"{r['pair_id']:14s} sep={r['separation']:.2f} off={r['off_axis_dist']:.2f}  "
              f"{names[r['tconst_a']]}  |  {names[r['tconst_b']]}")
    short = [a for a in AXES if bank.filter(pl.col("target_axis") == a).height < 4]
    if short:
        sys.exit(f"fewer than 4 pairs for: {', '.join(short)}")


if __name__ == "__main__":
    main()
