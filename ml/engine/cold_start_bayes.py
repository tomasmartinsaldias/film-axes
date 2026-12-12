"""STUB (doc 4 §4.2): fixed pair order and a plain step towards the choice instead of the ADF update."""

from typing import Literal

import numpy as np
import polars as pl

from contracts.schemas import BayesState, UserVector
from ml.engine.catalog import Catalog

MAX_DUELS = 10
_STEP = 0.2


def cold_start_init(cat: Catalog) -> BayesState:
    return BayesState(mu=[0.0] * 7, sigma=cat.sigma0.tolist(), asked=[], liked=[])


def cold_start_next(state: BayesState, cat: Catalog) -> str | None:
    if len(state.asked) >= MAX_DUELS:
        return None
    shown = set(state.asked) | set(state.skipped)
    return next((p for p in cat.bank["pair_id"] if p not in shown), None)


def cold_start_update(
    state: BayesState,
    pair_id: str,
    choice: Literal["a", "b", "both", "neither", "skip"],
    seen: list[str],
    cat: Catalog,
) -> BayesState:
    if pair_id not in cat.bank["pair_id"]:
        raise ValueError(f"unknown pair_id: {pair_id}")
    new = state.model_copy(deep=True)
    new.seen = list(dict.fromkeys(state.seen + seen))
    if pair_id in state.asked or pair_id in state.skipped:
        return new
    if choice == "skip":
        new.skipped.append(pair_id)
        return new
    pair = cat.bank.row(by_predicate=pl.col("pair_id") == pair_id, named=True)
    a, b = pair["tconst_a"], pair["tconst_b"]
    new.asked.append(pair_id)
    new.liked += {"a": [a], "b": [b], "both": [a, b], "neither": []}[choice]
    if choice in ("a", "b"):
        d = cat.M[cat.idx[a]] - cat.M[cat.idx[b]]
        new.mu = (np.array(state.mu) + _STEP * (d if choice == "a" else -d)).tolist()
    return new


def cold_start_result(state: BayesState) -> UserVector:
    return UserVector(
        u=np.clip(state.mu, -1, 1).tolist(),
        source="coldstart",
        anchors_pool=state.liked,
        seen=state.seen,
    )
