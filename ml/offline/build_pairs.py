"""Draw the 210 comparison pairs from films the rater has watched (Letterboxd export).

Excludes the 250 sample, the rubric references and releases after 2024. Pole films for the
"clear" pairs come from data/curated/gold_pair_poles.csv.

    python -m ml.offline.build_pairs data/raw/letterboxd-<user>-<date>.zip
"""

import csv
import io
import random
import sys
import zipfile
from pathlib import Path

import polars as pl

from ml.offline import build_gold_sample as build

MIN_VOTES = 50_000  # for the random fill; pole films are hand picked
MAX_YEAR = 2024


def watched_films(export: str, films: dict) -> set[str]:
    index: dict[str, list[str]] = {}
    for tconst, f in films.items():
        for name in {build.normalize(f["title"]), build.normalize(f["original_title"])}:
            if name:
                index.setdefault(name, []).append(tconst)
    seen = set()
    with zipfile.ZipFile(export) as archive, archive.open("watched.csv") as file:
        for row in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8")):
            if not row["Year"].isdigit():
                continue
            year = int(row["Year"])
            hits = [t for t in index.get(build.normalize(row["Name"]), []) if abs(films[t]["year"] - year) <= 1]
            if hits:
                seen.add(max(hits, key=lambda t: (films[t]["year"] == year, films[t]["num_votes"])))
    return seen


def keep_answers(pairs: list[dict], path: Path) -> None:
    """Carry over the answers already typed in the pairs file."""
    if not path.exists():
        return
    old = pl.read_csv(path, infer_schema_length=0)
    answers = {(r["axis"], r["tconst_a"], r["tconst_b"]): (r["answer_1"], r["answer_2"]) for r in old.iter_rows(named=True)}
    for p in pairs:
        key = (p["axis"], p["tconst_a"], p["tconst_b"])
        first, second = answers.pop(key, ("", ""))
        p["answer_1"], p["answer_2"] = first or "", second or ""
    if any(a or b for a, b in answers.values()):
        raise ValueError("some answered pairs are no longer generated; not overwriting " + path.name)


def main() -> None:
    rng = random.Random(build.SEED)
    films = build.load_films()
    sample = set(pl.read_csv(build.CURATED / "gold_sample_250.csv")["tconst"])
    references = set(build.resolve_candidates(films)["reference"])
    free = {t for t in watched_films(sys.argv[1], films) - sample - references if films[t]["year"] <= MAX_YEAR}

    poles = build.resolve_candidates(films, build.CURATED / "gold_pair_poles.csv")
    groups = {group: [t for t in tconsts if t in free] for group, tconsts in poles.items()}
    chosen = sorted({t for tconsts in groups.values() for t in tconsts})
    others = [t for t in free if t not in chosen and films[t]["num_votes"] >= MIN_VOTES]
    chosen += build.weighted_order(films, others, rng)[: build.N_PAIR_FILMS - len(chosen)]

    pairs = build.build_pairs(films, groups, chosen, rng)
    path = build.CURATED / "gold_pairs_210.csv"
    keep_answers(pairs, path)
    pl.DataFrame(pairs).write_csv(path)

    used = {p[k] for p in pairs for k in ("tconst_a", "tconst_b")}
    clear = build.Counter(p["axis"] for p in pairs if p["kind"] == "clear")
    print(f"watched and free: {len(free)} | films used: {len(used)} | pairs: {len(pairs)} | clear per axis: {dict(clear)}")


if __name__ == "__main__":
    main()
