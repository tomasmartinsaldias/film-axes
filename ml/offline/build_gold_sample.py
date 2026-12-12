"""Build the Gold Standard sample (250 films). The comparison pairs come from build_pairs.py.

Quotas come from data/curated/gold_standard_rubric.md. Semantic strata (types, crosses,
poles) come from data/curated/gold_candidates.csv; everything else is drawn with a fixed seed.
TMDB responses are cached in data/cache/tmdb/, so reruns are offline and reproducible.

    python -m ml.offline.build_gold_sample
"""

import json
import os
import random
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from contracts.schemas import AXES

ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "data" / "curated"
CACHE = ROOT / "data" / "cache" / "tmdb"
SEED = 20261213

# (era, vote band) -> films
CELLS = {
    ("classic", 1): 10, ("classic", 2): 25, ("classic", 3): 30,
    ("modern", 1): 20, ("modern", 2): 45, ("modern", 3): 40,
    ("recent", 1): 10, ("recent", 2): 30, ("recent", 3): 40,
}
HYBRIDS = ["absurd_comedy", "clockwork_thriller", "contemplative", "classic_melodrama",
           "documentary", "expository_blockbuster"]
CROSSES = ["stylized_chamber", "naturalist_epic", "mythic_comedy", "open_thriller"]
EXTRAS = ["extra_myth_pos", "extra_myth_neg", "extra_opacity_pos", "extra_catharsis_neg"]
TAKE = {**{g: 11 for g in HYBRIDS}, **{g: 9 for g in CROSSES}, **{g: 5 for g in EXTRAS}}
GENRE_FLOOR = {g: 10 for g in ["Documentary", "Animation", "Horror", "Comedy", "Musical", "Western",
                               "War", "Sci-Fi", "Fantasy", "Romance", "Action", "Family", "History"]}
MIN_LOW_RATED = 36
MIN_NON_ENGLISH = 65
MIN_TOPS = 55
MAX_TOPS = 60
MAX_PER_DIRECTOR = 3
# A film is "well known" if it is in a top list, or has this many votes, or its director does elsewhere.
KNOWN_VOTES = 50_000
KNOWN_DIRECTOR_VOTES = 200_000
KNOWN_WEIGHT = 3  # well known films are drawn more often within each cell
CELL_SLACK = 4  # only for hand-proposed strata; the rubric allows +-5 per cell
N_SAMPLE = 250
N_PAIR_FILMS = 150


def normalize(title: str) -> str:
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_films() -> dict[str, dict]:
    """Eligible films (titleType=movie, numVotes >= 5000) keyed by tconst."""
    basics = pl.read_csv(ROOT / "data/raw/imdb/title.basics.tsv.gz", separator="\t", quote_char=None,
                         columns=["tconst", "titleType"], infer_schema_length=0)
    catalog = (
        pl.read_parquet(ROOT / "data/artifacts/catalog_base.parquet")
        .join(basics, on="tconst")
        .filter((pl.col("titleType") == "movie") & (pl.col("num_votes") >= 5000))
        .sort("tconst")
    )
    tops = set(
        pl.read_csv(ROOT / "data/raw/tops/tops.csv")
        .filter(pl.col("list").is_in(["imdb250", "lb_rating"]))["tconst"]
    )
    films = {}
    for row in catalog.iter_rows(named=True):
        votes, year = row["num_votes"], row["year"]
        row["band"] = 1 if votes < 20_000 else 2 if votes < 100_000 else 3
        row["era"] = "classic" if year < 1980 else "modern" if year < 2020 else "recent"
        row["cell"] = (row["era"], row["band"])
        row["top"] = row["tconst"] in tops
        row["low"] = row["average_rating"] < 6.0 and votes >= 20_000
        row["genres"] = row["genres"] or []
        row["director_ids"] = row["director_ids"] or []
        films[row["tconst"]] = row

    director_votes: Counter = Counter()
    for f in films.values():
        for d in f["director_ids"]:
            director_votes[d] += f["num_votes"]
    for f in films.values():
        elsewhere = max((director_votes[d] - f["num_votes"] for d in f["director_ids"]), default=0)
        f["director_votes"] = elsewhere
        f["known"] = f["top"] or f["num_votes"] >= KNOWN_VOTES or elsewhere >= KNOWN_DIRECTOR_VOTES
    return films


def resolve_candidates(films: dict, path: Path = CURATED / "gold_candidates.csv") -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for tconst, f in films.items():
        for name in {normalize(f["title"]), normalize(f["original_title"])}:
            if name:
                index.setdefault(name, []).append(tconst)
    groups: dict[str, list[str]] = {}
    for row in pl.read_csv(path).iter_rows(named=True):
        hits = [t for t in index.get(normalize(row["title"]), []) if abs(films[t]["year"] - row["year"]) <= 1]
        if not hits:
            print(f"  unresolved: {row['group']} | {row['title']} ({row['year']})")
            continue
        best = max(hits, key=lambda t: (films[t]["year"] == row["year"], films[t]["num_votes"]))
        groups.setdefault(row["group"], []).append(best)
    return groups


def api_key() -> str:
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() == "TMDB_API_KEY":
            return value.strip().strip("\"'")
    return os.environ["TMDB_API_KEY"]


def tmdb_get(path: str, key: str) -> dict | None:
    url = f"https://api.themoviedb.org/3/{path}"
    headers = {}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    else:
        url += ("&" if "?" in url else "?") + f"api_key={key}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code != 429:
                raise RuntimeError(f"TMDB error {error.code} on {path}") from None
            time.sleep(2 ** attempt)
        except urllib.error.URLError:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"TMDB unreachable on {path}")


def fetch_movie(film: dict, key: str) -> dict:
    path = CACHE / f"{film['tconst']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    query = "?append_to_response=keywords"
    data = tmdb_get(f"movie/{film['tmdb_id']}{query}", key) if film["tmdb_id"] else None
    if not data or data.get("imdb_id") != film["tconst"]:
        found = tmdb_get(f"find/{film['tconst']}?external_source=imdb_id", key)
        results = (found or {}).get("movie_results", [])
        if results:
            data = tmdb_get(f"movie/{results[0]['id']}{query}", key)
    data = data or {}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def add_languages(films: dict, tconsts: list[str]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = api_key()
    with ThreadPoolExecutor(8) as pool:
        for tconst, data in zip(tconsts, pool.map(lambda t: fetch_movie(films[t], key), tconsts)):
            films[tconst]["language"] = data.get("original_language")
            films[tconst]["country"] = (data.get("origin_country") or [""])[0]


def weighted_order(films: dict, tconsts, rng: random.Random) -> list[str]:
    """Random order where more voted and well known films tend to come first."""

    def weight(t: str) -> float:
        return films[t]["num_votes"] ** 0.5 * (KNOWN_WEIGHT if films[t]["known"] else 1)

    return sorted(sorted(tconsts), key=lambda t: rng.random() ** (1 / weight(t)), reverse=True)


class Sample:
    def __init__(self, films: dict):
        self.films = films
        self.chosen: dict[str, str] = {}  # tconst -> type
        self.cells: Counter = Counter()
        self.directors: Counter = Counter()
        self.genres: Counter = Counter()

    def can_add(self, tconst: str, slack: int = 0) -> bool:
        f = self.films[tconst]
        return (
            len(self.chosen) < N_SAMPLE
            and tconst not in self.chosen
            and self.cells[f["cell"]] < CELLS[f["cell"]] + slack
            and all(self.directors[d] < MAX_PER_DIRECTOR for d in f["director_ids"])
            and not (f["top"] and self.count("top") >= MAX_TOPS)
        )

    def add(self, tconst: str, kind: str = "other") -> None:
        f = self.films[tconst]
        self.chosen[tconst] = kind
        self.cells[f["cell"]] += 1
        self.directors.update(f["director_ids"])
        self.genres.update(f["genres"])

    def count(self, what: str) -> int:
        if what == "non_english":
            return sum(self.films[t].get("language") not in (None, "en") for t in self.chosen)
        return sum(bool(self.films[t][what]) for t in self.chosen)


def build_sample(films: dict, groups: dict, pool: list[str], rng: random.Random) -> Sample:
    sample = Sample(films)
    for group, take in TAKE.items():
        options = [t for t in groups.get(group, []) if t in pool]
        rng.shuffle(options)
        kind = "other" if group in EXTRAS else group
        for _ in range(take):
            fits = [t for t in options if sample.can_add(t, CELL_SLACK)]
            if not fits:
                break
            # Fill the emptiest cell first so hand-proposed films do not crowd one of them.
            pick = max(fits, key=lambda t: 1 - sample.cells[films[t]["cell"]] / CELLS[films[t]["cell"]])
            sample.add(pick, kind)
            options.remove(pick)

    handmade = {t for group in groups.values() for t in group}
    rest = weighted_order(films, [t for t in pool if t not in handmade], rng)

    def fill(matches, target: int, current) -> None:
        for t in rest:
            if current() >= target:
                return
            if matches(films[t]) and sample.can_add(t):
                sample.add(t)

    fill(lambda f: f["low"], MIN_LOW_RATED, lambda: sample.count("low"))
    fill(lambda f: f["top"], MIN_TOPS, lambda: sample.count("top"))
    for genre, floor in GENRE_FLOOR.items():
        fill(lambda f: genre in f["genres"], floor, lambda: sample.genres[genre])
    fill(lambda f: f.get("language") not in (None, "en"), MIN_NON_ENGLISH, lambda: sample.count("non_english"))
    fill(lambda f: True, N_SAMPLE, lambda: len(sample.chosen))
    return sample


def build_pair_films(films: dict, groups: dict, rng: random.Random) -> list[str]:
    """Films kept out of the sample. They no longer feed the pairs, but changing this would redraw it."""
    taken = set(groups["reference"]) | {t for g in TAKE for t in groups.get(g, [])}
    chosen: list[str] = []
    for group, tconsts in groups.items():
        if group.startswith("pair_"):
            for t in tconsts:
                if films[t]["num_votes"] >= 100_000 and t not in taken and t not in chosen:
                    chosen.append(t)
                else:
                    print(f"  pair film dropped: {group} | {films[t]['title']} ({films[t]['num_votes']} votes)")
    others = [t for t, f in films.items() if f["num_votes"] >= 100_000 and t not in taken and t not in chosen]
    chosen += weighted_order(films, others, rng)[: N_PAIR_FILMS - len(chosen)]
    return chosen


def build_pairs(films: dict, groups: dict, pair_films: list[str], rng: random.Random) -> list[dict]:
    used: Counter = Counter()
    seen: set[frozenset] = set()
    rows = []
    for axis in AXES:
        pos = [t for t in groups[f"pair_{axis}_pos"] if t in pair_films]
        neg = [t for t in groups[f"pair_{axis}_neg"] if t in pair_films]
        in_axis: Counter = Counter()
        picked = []

        def take(a: str, b: str, kind: str) -> None:
            seen.add(frozenset((a, b)))
            used.update((a, b))
            in_axis.update((a, b))
            picked.append((kind, *rng.sample([a, b], 2)))

        options = [(a, b) for a in pos for b in neg]
        rng.shuffle(options)
        for a, b in sorted(options, key=lambda p: used[p[0]] + used[p[1]]):
            if len(picked) < 10 and in_axis[a] < 2 and in_axis[b] < 2 and frozenset((a, b)) not in seen:
                take(a, b, "clear")

        while len(picked) < 30:
            free = [t for t in pair_films if not in_axis[t]]
            rng.shuffle(free)
            free.sort(key=lambda t: used[t])
            a = free[0]
            b = next(t for t in free[1:]
                     if set(films[t]["genres"]) != set(films[a]["genres"]) and frozenset((a, t)) not in seen)
            take(a, b, "even")

        double = set(rng.sample([i for i, p in enumerate(picked) if p[0] == "clear"], 2))
        double |= set(rng.sample([i for i, p in enumerate(picked) if p[0] == "even"], 3))
        order = rng.sample(range(30), 30)
        for n, i in enumerate(order, 1):
            kind, a, b = picked[i]
            rows.append({
                "pair_id": f"{axis}-{n:02d}", "axis": axis, "kind": kind, "double": i in double,
                "tconst_a": a, "title_a": films[a]["title"], "year_a": films[a]["year"],
                "tconst_b": b, "title_b": films[b]["title"], "year_b": films[b]["year"],
                "answer_1": "", "answer_2": "",
            })
    return rows


def apply_replacements(sample: Sample) -> None:
    """Swap films listed in gold_replacements.csv without redrawing the rest of the sample."""
    path = CURATED / "gold_replacements.csv"
    if not path.exists():
        return
    for row in pl.read_csv(path).iter_rows(named=True):
        kind = sample.chosen.pop(row["out_tconst"], None)
        if kind is None:
            raise ValueError(f"{row['out_tconst']} is not in the sample; rebuild gold_replacements.csv")
        old, new = sample.films[row["out_tconst"]], sample.films[row["in_tconst"]]
        sample.cells[old["cell"]] -= 1
        sample.directors.subtract(old["director_ids"])
        sample.genres.subtract(old["genres"])
        sample.add(row["in_tconst"], kind)


def report(sample: Sample) -> None:
    n = len(sample.chosen)
    print(f"\nsample: {n} films")
    for cell, target in CELLS.items():
        print(f"  {cell[0]:8} band {cell[1]}: {sample.cells[cell]:3} (target {target})")
    print(f"  low rated: {sample.count('low')} | non-English: {sample.count('non_english')} | "
          f"tops: {sample.count('top')} | max per director: {max(sample.directors.values())}")
    print(f"  unknown language: {sum(sample.films[t].get('language') is None for t in sample.chosen)}")
    print("  types:", dict(Counter(sample.chosen.values())))
    print("  genres:", dict(sample.genres.most_common()))


def main() -> None:
    rng = random.Random(SEED)
    films = load_films()
    groups = resolve_candidates(films)
    pair_films = build_pair_films(films, groups, rng)

    excluded = set(groups["reference"]) | set(pair_films)
    handmade = [t for g in TAKE for t in groups.get(g, []) if t not in excluded]
    # Draw a pool per cell (plus low rated and documentaries) to limit TMDB calls.
    drawn: set[str] = set(handmade)
    available = [t for t in films if t not in excluded]
    for cell, target in CELLS.items():
        drawn.update(weighted_order(films, [t for t in available if films[t]["cell"] == cell], rng)[: target * 5])
    drawn.update(weighted_order(films, [t for t in available if films[t]["low"]], rng)[:150])
    for genre in GENRE_FLOOR:
        drawn.update(weighted_order(films, [t for t in available if genre in films[t]["genres"]], rng)[:40])
    drawn.update(t for t in available if films[t]["top"])
    pool = sorted(drawn)
    print(f"fetching TMDB data for {len(pool)} films")
    replacements = CURATED / "gold_replacements.csv"
    extra = pl.read_csv(replacements)["in_tconst"].to_list() if replacements.exists() else []
    add_languages(films, sorted(set(pool) | set(extra)))

    sample = build_sample(films, groups, pool, rng)
    apply_replacements(sample)

    rows = [
        {
            "tconst": t, "title": f["title"], "year": f["year"], "stratum": f"{f['era']}:{kind}",
            "num_votes": f["num_votes"], "average_rating": round(f["average_rating"], 1),
            "language": f["language"], "country": f["country"], "genres": "|".join(f["genres"]),
            "in_tops": int(f["top"]), "known": int(f["known"]),
        }
        for t, kind in sample.chosen.items()
        for f in [films[t]]
    ]
    pl.DataFrame(rows).sort("stratum", "title").write_csv(CURATED / "gold_sample_250.csv")
    report(sample)


if __name__ == "__main__":
    main()
