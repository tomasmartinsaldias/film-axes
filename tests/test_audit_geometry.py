import numpy as np
import polars as pl

from contracts.schemas import AXES
from ml.offline.audit_geometry import failures


def catalog(values: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({f"ax_{a}": values[:, k] for k, a in enumerate(AXES)})


def report(rho: float = 0.8) -> dict:
    return {"per_axis": {a: {"rho": rho} for a in AXES}, "rho_mean": rho}


GOOD = np.random.default_rng(0).uniform(-1, 1, (500, len(AXES)))


def test_passes_and_catches_low_or_missing_rho():
    assert failures(catalog(GOOD), report()) == []
    assert failures(catalog(GOOD), report(0.5))
    assert failures(catalog(GOOD), report(float("nan")))


def test_catches_constant_and_redundant_axes():
    constant, redundant = GOOD.copy(), GOOD.copy()
    constant[:, 0] = 0.1
    redundant[:, 1] = redundant[:, 0]
    assert failures(catalog(constant), report())
    assert failures(catalog(redundant), report())
