"""Validate the chat answers for the second batch and write gold_extra_250_labels.csv.

    python -m ml.offline.import_gold_extra
"""

import re

import polars as pl

from contracts.schemas import AXES
from ml.offline.build_gold_sample import CURATED, normalize

LEVELS = [x / 4 for x in range(-4, 5)]


def main() -> None:
    folder = CURATED / "gold_llm" / "extra"
    sample = {r["tconst"]: r for r in pl.read_csv(CURATED / "gold_extra_250.csv").iter_rows(named=True)}
    rows, seen = [], {}
    for n in range(1, 11):
        path = folder / f"respuesta_{n:02d}.txt"
        if not path.exists():
            print(f"lote {n}: no answer yet")
            continue
        text = path.read_text(encoding="utf-8-sig")
        assert text not in seen, f"lote {n}: same file as lote {seen[text]}"
        seen[text] = n
        # markdown table: an optional row number, "Title (year)" and the seven scores
        cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines()]
        answers = [c[-8:] for c in cells if len(c) >= 8 and re.search(r"\(\d{4}\)$", c[-8])]
        ids = pl.read_csv(folder / f"lote_{n:02d}_ids.csv")["tconst"].to_list()
        assert len(answers) == len(ids), f"lote {n}: {len(answers)} rows for {len(ids)} films"
        for tconst, (name, *values) in zip(ids, answers):
            film = sample[tconst]
            name = re.sub(r"^\d+\.\s+", "", name)  # some tables repeat the list number
            assert normalize(name) == normalize(f"{film['title']} ({film['year']})"), f"lote {n}: {name} != {film['title']}"
            scores = [float(v.replace("+", "")) for v in values]
            assert all(x in LEVELS for x in scores), f"lote {n}, {name}: off scale {scores}"
            rows.append({"tconst": tconst, "title": film["title"], "year": film["year"], "batch": n}
                        | {f"ax_{axis}": x for axis, x in zip(AXES, scores)})
    table = pl.DataFrame(rows)
    assert table.height == table["tconst"].n_unique()
    table.write_csv(CURATED / "gold_extra_250_labels.csv")

    first = pl.read_csv(CURATED / "gold_standard_250.csv")
    print(f"{table.height} of {len(sample)} films")
    print("axis        mean new/first   std new/first   zeros")
    for x in AXES:
        new, old = table[f"ax_{x}"], first[f"ax_{x}"]
        print(f"{x:10s} {new.mean():+.2f} / {old.mean():+.2f}    {new.std():.2f} / {old.std():.2f}    {(new == 0).mean():.0%}")
    corr = table.select([f"ax_{x}" for x in AXES]).corr().to_numpy()
    pairs = [(abs(corr[i, j]), AXES[i], AXES[j]) for i in range(7) for j in range(i)]
    print("max |r| between axes: %.2f (%s, %s)" % max(pairs))


if __name__ == "__main__":
    main()
