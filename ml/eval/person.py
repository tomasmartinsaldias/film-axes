"""Experiment (D-121): variants of person lift (one role only, other shrinkage, propagation)."""

from collections.abc import Mapping

import numpy as np
import scipy.sparse as sp

from contracts.schemas import UserVector
from ml.engine.catalog import Catalog


def person_lift(user: UserVector, idx: Mapping[str, int], films, tau: float = 3.0) -> np.ndarray:
    """(people,) in [-1, 1]: share of the person's seen films that are anchors, against the user's own share."""
    anchors = [idx[t] for t in dict.fromkeys(user.anchors_pool) if t in idx]
    seen = list(dict.fromkeys([idx[t] for t in user.seen if t in idx] + anchors))
    if not seen:
        return np.zeros(films.shape[1])
    watched = np.asarray(films[seen].sum(axis=0)).ravel()
    liked = np.asarray(films[anchors].sum(axis=0)).ravel()
    return (liked - len(anchors) / len(seen) * watched) / (watched + tau)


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
        self.credits = {}
        for role, films in cat.credits.items():
            count = np.maximum(np.asarray(films.sum(axis=1)).ravel(), 1.0)
            self.credits[role] = (films, (sp.diags(1.0 / count) @ films).tocsr())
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
