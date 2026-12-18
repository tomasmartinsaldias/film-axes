"""Which of the films the user has already seen looks most like a given one."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ml.engine.catalog import Catalog


def _cosine(matrix: np.ndarray, rows: list[int], target: int) -> np.ndarray:
    sub = np.asarray(matrix[rows], dtype=np.float32)
    vec = np.asarray(matrix[target], dtype=np.float32)
    norms = np.linalg.norm(sub, axis=1) * np.linalg.norm(vec)
    return np.divide(sub @ vec, norms, out=np.zeros(len(rows), dtype=np.float32), where=norms > 0)


def closest_seen(cat: Catalog, tconst: str, seen: Iterable[str], k: int = 5) -> list[tuple[str, float]]:
    """Top-k seen films by genome_z cosine plus text (cat.D) cosine; text only if the target genome is imputed."""
    target = cat.idx.get(tconst)
    ids = sorted({t for t in seen if t in cat.idx and t != tconst})
    if target is None or not ids:
        return []
    rows = [cat.idx[t] for t in ids]
    score = _cosine(cat.D, rows, target)
    # An imputed target has no measured genome: text only. Candidates keep theirs (z-scored apart from the real ones).
    if cat.genome_z is not None and (cat.genome_real is None or cat.genome_real[target]):
        score = score + _cosine(cat.genome_z, rows, target)
    order = np.argsort(-score, kind="stable")[:k]
    return [(ids[i], float(score[i])) for i in order]
