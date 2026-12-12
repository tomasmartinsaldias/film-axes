"""STUB (doc 4 §4.3): axis affinity only; w2-w4 are not applied yet."""

import numpy as np

from contracts.schemas import UserVector
from ml.engine.catalog import Catalog

WEIGHTS = {"w1": 0.55, "w2": 0.25, "w3": 0.12, "w4": 0.08}


def score(user: UserVector, cat: Catalog, mask: np.ndarray | None = None) -> np.ndarray:
    """(N,) scores; rows outside the hard-filter mask get -inf."""
    scores = cat.M @ np.array(user.u, dtype=np.float32) / 7
    return scores if mask is None else np.where(mask, scores, -np.inf)
