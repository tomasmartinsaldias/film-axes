"""Draw a second batch of 250 films, to test the Ridge on films that played no part in choosing it (D-74).

Same eligibility, era x vote cells and floors as the first sample; no director shared with the first 250.
Writes data/curated/gold_extra_250.csv and one chat prompt per batch of 25 in data/cache/review/gold_extra_prompts/.

    python -m ml.offline.build_gold_extra
"""

import random
import re
from collections import Counter

import polars as pl

from ml.offline.build_gold_sample import CELLS, CURATED, ROOT, add_languages, load_films, resolve_candidates, weighted_order

SEED = 20261214
BATCH = 25
MIN_NON_ENGLISH = 65  # same floors as the first sample (D-37, D-38)
MIN_MID_RATED = 60
MAX_PER_COUNTRY_ERA = 5
MAX_PER_DIRECTOR = 2


def main() -> None:
    rng = random.Random(SEED)
    films = load_films()
    groups = resolve_candidates(films)
    first = pl.read_csv(CURATED / "gold_standard_250.csv")["tconst"].to_list()
    pairs = pl.read_csv(CURATED / "gold_pairs_210.csv")
    excluded = set(first) | set(groups["reference"]) | set(pairs["tconst_a"]) | set(pairs["tconst_b"])
    excluded |= set(pl.read_csv(CURATED / "gold_replacements.csv")["out_tconst"])
    used_directors = {d for t in first if t in films for d in films[t]["director_ids"]}
    available = [t for t, f in films.items()
                 if t not in excluded and f["year"] < 2025 and f["director_ids"]
                 and not used_directors.intersection(f["director_ids"])]

    pools = {cell: weighted_order(films, [t for t in available if films[t]["cell"] == cell], rng)[: target * 8]
             for cell, target in CELLS.items()}
    add_languages(films, [t for pool in pools.values() for t in pool])

    chosen: list[str] = []
    cells, directors, countries = Counter(), Counter(), Counter()

    def can_add(t: str) -> bool:
        f = films[t]
        country_full = f["country"] not in ("US", "GB") and countries[f["country"], f["era"]] >= MAX_PER_COUNTRY_ERA
        return (t not in chosen and cells[f["cell"]] < CELLS[f["cell"]] and not country_full
                and all(directors[d] < MAX_PER_DIRECTOR for d in f["director_ids"]))

    def add(t: str) -> None:
        f = films[t]
        chosen.append(t)
        cells[f["cell"]] += 1
        directors.update(f["director_ids"])
        countries[f["country"], f["era"]] += 1

    def non_english(f: dict) -> bool:
        return f.get("language") not in (None, "en")

    def mid_rated(f: dict) -> bool:
        return 6.0 <= round(f["average_rating"], 1) <= 6.9

    # each cell gets its share of both floors first, then anything
    for matches, floor in ((non_english, MIN_NON_ENGLISH), (mid_rated, MIN_MID_RATED), (lambda f: True, None)):
        for cell, target in CELLS.items():
            quota = target if floor is None else -(-floor * target // 250)
            for t in pools[cell]:
                have = sum(films[c]["cell"] == cell and matches(films[c]) for c in chosen)
                if have >= quota:
                    break
                if matches(films[t]) and can_add(t):
                    add(t)

    rows = [{"tconst": t, "title": f["title"], "year": f["year"], "stratum": f["era"], "num_votes": f["num_votes"],
             "average_rating": round(f["average_rating"], 1), "language": f["language"], "country": f["country"],
             "genres": "|".join(f["genres"])} for t in chosen for f in [films[t]]]
    table = pl.DataFrame(rows).sort("stratum", "title")
    table.write_csv(CURATED / "gold_extra_250.csv")

    # the exact message used for the first sample, with another list of films
    source = (CURATED / "gold_llm" / "chat_hydrogen_prompt.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    message = re.search(r"````\n(.*?)\n````", source, re.DOTALL).group(1)
    head = message[: message.index("\n1. ")]
    order = rng.sample(chosen, len(chosen))
    out = ROOT / "data" / "cache" / "review" / "gold_extra_prompts"
    out.mkdir(parents=True, exist_ok=True)
    for n, start in enumerate(range(0, len(order), BATCH), 1):
        batch = order[start:start + BATCH]
        listing = "\n".join(f"{i}. {films[t]['title']} ({films[t]['year']}), dir. {', '.join(films[t]['director_names'])}"
                            for i, t in enumerate(batch, 1))
        (out / f"lote_{n:02d}.txt").write_text(f"{head}\n{listing}\n", encoding="utf-8")
        pl.DataFrame({"i": range(1, len(batch) + 1), "tconst": batch}).write_csv(out / f"lote_{n:02d}_ids.csv")

    print(f"films: {len(chosen)} | non-English: {sum(non_english(films[t]) for t in chosen)}"
          f" | rated 6.0-6.9: {sum(mid_rated(films[t]) for t in chosen)}")
    print({f"{era}-{band}": cells[era, band] for era, band in CELLS})


if __name__ == "__main__":
    main()
