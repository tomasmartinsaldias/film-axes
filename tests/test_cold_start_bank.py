import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES
from ml.offline.build_cold_start_bank import MAX_RATING_GAP, MIN_SEPARATION, MIN_VOTES, PAIRS_PER_AXIS, build_bank
from ml.offline.check_cold_start_bank import FOLDER, confirmed, parse


def fake_catalog(n: int = 600) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    m = rng.uniform(-1, 1, (n, len(AXES)))
    return pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "num_votes": np.where(np.arange(n) % 5 == 0, MIN_VOTES - 1, MIN_VOTES + np.arange(n)),
        "average_rating": rng.uniform(5.5, 8.5, n).round(1),
        "director_ids": [[f"nm{i % 400}"] for i in range(n)],
        "poster_path": ["/a.jpg"] * n,
    } | {f"ax_{a}": m[:, k] for k, a in enumerate(AXES)})


def test_bank_follows_the_contract():
    catalog = fake_catalog()
    bank = build_bank(catalog)
    films = {r["tconst"]: r for r in catalog.iter_rows(named=True)}

    shown = bank["tconst_a"].to_list() + bank["tconst_b"].to_list()
    assert len(shown) == len(set(shown))
    directors = [d for t in shown for d in films[t]["director_ids"]]
    assert len(directors) == len(set(directors))
    for r in bank.iter_rows(named=True):
        a, b = films[r["tconst_a"]], films[r["tconst_b"]]
        axis = f"ax_{r['target_axis']}"
        assert min(a["num_votes"], b["num_votes"]) >= MIN_VOTES
        assert abs(a["average_rating"] - b["average_rating"]) <= MAX_RATING_GAP + 1e-6
        assert abs(a[axis] - b[axis]) > MIN_SEPARATION
        assert abs(abs(a[axis] - b[axis]) - r["separation"]) < 1e-5
    assert bank.group_by("target_axis").len()["len"].min() >= 4
    assert bank["pair_id"].n_unique() == bank.height


def test_llm_confirmation_keeps_only_agreeing_pairs():
    catalog = fake_catalog()
    bank = build_bank(catalog, 12)
    model = {r["tconst"]: [r[f"ax_{a}"] for a in AXES] for r in catalog.iter_rows(named=True)}
    assert confirmed(bank, model, model).group_by("target_axis").len()["len"].max() == PAIRS_PER_AXIS
    opposite = {t: [-v for v in values] for t, values in model.items()}
    assert confirmed(bank, model, opposite).height == 0
    assert confirmed(bank, model, {t: [0.0] * len(AXES) for t in model}).height == 0
    table = "| Película | a | b | c | d | e | f | g |\n|---|---|---|---|---|---|---|---|\n| X (1999) | +0.5 | 0 | 0 | 0 | 0 | 0 | -1 |"
    assert parse(table, ["X (1999)"]) == [[0.5, 0, 0, 0, 0, 0, -1]]
    answer = '[{"i": 1, "film": "X (1999)", ' + ", ".join(f'"{a}": 0.25' for a in AXES) + "}]"
    assert parse(answer, ["X (1999)"]) == [[0.25] * len(AXES)]
    for bad, sent in ((table, "Y (1999)"), (table.replace("+0.5", "5"), "X (1999)"), (answer, "Y (1999)")):
        with pytest.raises(AssertionError):
            parse(bad, [sent])
    barely = {t: [v * 0.5 for v in values] for t, values in model.items()}
    for row in confirmed(bank, model, barely).iter_rows(named=True):
        assert row["separation"] >= 2.0 - 1e-5  # half the gap must still reach 1.0


def test_prompts_keep_rules_and_answer_format():
    batches = sorted(FOLDER.glob("lote_*.txt"))
    assert batches
    for batch in batches:
        text = batch.read_text(encoding="utf-8")
        assert "## Tarea" in text and "lista JSON" in text and '"film"' in text
