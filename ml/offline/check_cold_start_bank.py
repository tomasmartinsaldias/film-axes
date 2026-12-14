"""Confirm the duel bank with an LLM (D-79): write the chat prompts, then keep only the confirmed pairs.

A pair stays if the LLM puts the two films at least 1.0 apart on the target axis, in the same direction as the model.
12 candidate pairs per axis are asked about and the first 8 that pass make the bank. Films already in the Gold Standard
keep their labels and are not asked again. Answers only filter pairs; they never change the catalog.

    python -m ml.offline.check_cold_start_bank prompts
    python -m ml.offline.check_cold_start_bank apply     (after saving respuesta_1.txt ... next to the prompts)
"""

import json
import re
import sys

import polars as pl

from contracts.schemas import AXES
from ml.offline.build_cold_start_bank import PAIRS_PER_AXIS, build_bank
from ml.offline.build_gold_sample import CURATED, ROOT

ASKED_PER_AXIS = 12
MIN_GAP = 1.0
BATCH = 25
FOLDER = CURATED / "gold_llm" / "bank"
ARTIFACTS = ROOT / "data" / "artifacts"
CANDIDATES = FOLDER / "candidates.csv"


def gold_labels() -> dict[str, list[float]]:
    columns = ["tconst", *[f"ax_{a}" for a in AXES]]
    return {row[0]: list(row[1:]) for name in ("gold_standard_250", "gold_extra_250_labels")
            for row in pl.read_csv(CURATED / f"{name}.csv").select(columns).iter_rows()}


def parse(text: str, films: list[str]) -> list[list[float]]:
    """Scores in list order, from a JSON answer or from a markdown table with the seven values last.

    `films` are the "Title (year)" sent, in order. A table must name the same ones, so that swapped rows or the answer
    of another batch are not read as these films.
    """
    found = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
    if found:
        answers = sorted(json.loads(found.group(0)), key=lambda a: a["i"])
        assert [a["i"] for a in answers] == list(range(1, len(films) + 1)), "missing or repeated films"
        for answer, sent in zip(answers, films):
            assert plain(answer["film"]) == plain(sent), f"expected {sent}, got {answer['film']}"
        scores = [[float(a[axis]) for axis in AXES] for a in answers]
    else:
        cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines()]
        rows = [(c[-8], c[-7:]) for c in cells if len(c) >= 8 and re.search(r"\(\d{4}\)$", c[-8])]
        assert len(rows) == len(films), f"{len(rows)} rows for {len(films)} films"
        for (name, _), sent in zip(rows, films):
            assert plain(name) == plain(sent), f"expected {sent}, got {name}"
        scores = [[float(v.replace("+", "").replace("\u2212", "-")) for v in values] for _, values in rows]
    assert all(-1 <= v <= 1 for row in scores for v in row), "score out of [-1, 1]"
    return scores


def plain(name: str) -> str:
    return re.sub(r"[\W_]+", "", name).casefold()


def confirmed(bank: pl.DataFrame, model: dict[str, list[float]], llm: dict[str, list[float]],
              per_axis: int = PAIRS_PER_AXIS) -> pl.DataFrame:
    """First `per_axis` pairs of each axis whose difference the LLM confirms."""
    def holds(row) -> bool:
        k = AXES.index(row["target_axis"])
        ours = model[row["tconst_a"]][k] - model[row["tconst_b"]][k]
        theirs = llm[row["tconst_a"]][k] - llm[row["tconst_b"]][k]
        return abs(theirs) >= MIN_GAP and (theirs > 0) == (ours > 0)

    keep = pl.Series([holds(r) for r in bank.iter_rows(named=True)])
    return bank.filter(keep).sort("pair_id").group_by("target_axis", maintain_order=True).head(per_axis).select(
        bank.columns)


def main() -> None:
    catalog = pl.read_parquet(ARTIFACTS / "catalog_7axes.parquet")
    films = {r["tconst"]: r for r in catalog.iter_rows(named=True)}
    FOLDER.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["prompts"]:
        bank = build_bank(catalog, ASKED_PER_AXIS)
        bank.write_csv(CANDIDATES)
        known = gold_labels()
        asked = [t for t in sorted(set(bank["tconst_a"]) | set(bank["tconst_b"])) if t not in known]
        source = (CURATED / "gold_llm" / "chat_hydrogen_prompt.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        message = re.search(r"````\n(.*?)\n````", source, re.DOTALL).group(1)
        head = message[: message.rindex("\n1. ")]  # the film list comes after the numbered rules
        # each answer names its film, so the answer of another batch cannot pass for this one
        head = head.replace('{"i": int, ', '{"i": int, "film": "Título (año)", ')
        for n, start in enumerate(range(0, len(asked), BATCH), 1):
            batch = asked[start:start + BATCH]
            listing = "\n".join(
                f"{i}. {films[t]['title']} ({films[t]['year']}), dir. {', '.join(films[t]['director_names'])}"
                for i, t in enumerate(batch, 1))
            (FOLDER / f"lote_{n}.txt").write_text(f"{head}\n{listing}\n", encoding="utf-8")
            pl.DataFrame({"tconst": batch}).write_csv(FOLDER / f"lote_{n}_ids.csv")
        print(f"{bank.height} candidate pairs; {len(asked)} films to ask about in {n} batches, in {FOLDER}")
    elif sys.argv[1:] == ["apply"]:
        llm = gold_labels()
        for ids in sorted(FOLDER.glob("lote_*_ids.csv")):
            n = ids.stem.split("_")[1]
            tconsts = pl.read_csv(ids)["tconst"].to_list()
            answer = (FOLDER / f"respuesta_{n}.txt").read_text(encoding="utf-8-sig")
            sent = [f"{films[t]['title']} ({films[t]['year']})" for t in tconsts]
            llm |= dict(zip(tconsts, parse(answer, sent)))
        candidates = pl.read_csv(CANDIDATES, schema_overrides={"separation": pl.Float32, "off_axis_dist": pl.Float32})
        current = build_bank(catalog, ASKED_PER_AXIS).select("pair_id", "tconst_a", "tconst_b")
        if not candidates.select(current.columns).equals(current):
            sys.exit("the catalog changed since the prompts were written: run `prompts` again")
        model = {t: [f[f"ax_{a}"] for a in AXES] for t, f in films.items()}
        all_passing = confirmed(candidates, model, llm, per_axis=ASKED_PER_AXIS)
        bank = confirmed(candidates, model, llm)
        for axis in AXES:
            asked, passed, used = (f.filter(pl.col("target_axis") == axis).height
                                   for f in (candidates, all_passing, bank))
            print(f"{axis:10s} asked={asked} confirmed={passed} in the bank={used}")
        short = [a for a in AXES if bank.filter(pl.col("target_axis") == a).height < 4]
        if short:
            sys.exit(f"bank not written, fewer than 4 confirmed pairs for: {', '.join(short)}")
        bank.write_parquet(ARTIFACTS / "cold_start_bank.parquet")
    else:
        sys.exit("usage: check_cold_start_bank prompts | apply")


if __name__ == "__main__":
    main()
