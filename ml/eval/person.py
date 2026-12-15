"""Experiment (D-121): variants of the engine's person affinity (one role only, other shrinkage, propagation).

The lift itself is the engine's (`hybrid_scorer.person_lift`).
"""

import numpy as np
import scipy.sparse as sp

from contracts.schemas import UserVector
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import person_lift

ROLES = ("director", "writer")  # order of Catalog.credits


def graph(films: sp.csr_matrix) -> sp.csr_matrix:
    """(people, people) row-normalized collaboration graph: films shared by two different people."""
    shared = (films.T @ films).tocsr()
    shared = (shared - sp.diags(shared.diagonal())).tocsr()
    shared.eliminate_zeros()
    total = np.asarray(shared.sum(axis=1)).ravel()
    return sp.diags(np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)) @ shared


class PersonAffinity:
    def __init__(self, cat: Catalog):
        self.idx = cat.idx
        self.credits = dict(zip(ROLES, cat.credits))
        self._graphs: dict[str, sp.csr_matrix] = {}

    def signal(self, user: UserVector, roles: tuple[str, ...], tau: float, spread: float = 0.0) -> np.ndarray:
        """(N,) in [-1, 1]. `spread` adds that share of the collaborators' mean lift to each person."""
        total = 0.0
        for role in roles:
            films, mean = self.credits[role]
            lift = person_lift(user, self.idx, films, tau)
            if spread:
                if role not in self._graphs:
                    self._graphs[role] = graph(films)
                lift = (lift + spread * (self._graphs[role] @ lift)) / (1 + spread)
            total = total + mean @ lift
        return total / len(roles)
