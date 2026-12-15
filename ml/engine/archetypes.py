"""Archetype membership and affinity with critics (doc 2 §2.3, contracts.md §5)."""

import numpy as np

from contracts.schemas import AXES, ArchetypeMatch, CriticMatch, ProfileView, UserVector
from ml.engine.catalog import Catalog

_PLACEHOLDER = {"id": "stub", "name": "Sin arquetipos", "description": "Falta archetypes_gmm.json.",
                "weight": 1.0, "mean": [0.0] * 7, "cov": np.eye(7).tolist()}


def _membership(u: np.ndarray, archetypes: list[dict]) -> np.ndarray:
    """P(archetype | u) under the Gaussian mixture, in log space: far from every cluster all densities underflow."""
    log_p = np.empty(len(archetypes))
    for k, archetype in enumerate(archetypes):
        cov = np.array(archetype["cov"])
        d = u - np.array(archetype["mean"])
        log_p[k] = np.log(archetype["weight"]) - 0.5 * (np.linalg.slogdet(cov)[1] + d @ np.linalg.solve(cov, d))
    p = np.exp(log_p - log_p.max())
    return p / p.sum()


def profile_view(user: UserVector, cat: Catalog) -> ProfileView:
    data = cat.archetypes or {"archetypes": [_PLACEHOLDER], "critics": []}
    u = np.array(user.u)
    # a duel result is shrunk and noisy: it is compared with where each archetype's duel results fall
    space = data["archetypes"]
    if user.source == "coldstart" and all("coldstart" in a for a in space):
        space = [a["coldstart"] for a in space]
    membership = _membership(u, space)
    best = data["archetypes"][int(np.argmax(membership))]
    critics = []
    for critic in data["critics"]:
        other = np.array(critic["u"])
        norm = np.linalg.norm(u) * np.linalg.norm(other)
        critics.append(CriticMatch(
            slug=critic["slug"],
            name=critic["name"],
            similarity=float(u @ other / norm) if norm else 0.0,
            divergent_axis=AXES[int(np.argmax(np.abs(u - other)))],
            u=critic["u"],
        ))
    return ProfileView(
        user=user,
        archetype=ArchetypeMatch(
            id=best["id"],
            name=best["name"],
            description=best["description"],
            membership={a["id"]: float(m) for a, m in zip(data["archetypes"], membership)},
        ),
        critics=sorted(critics, key=lambda c: -c.similarity),
    )
