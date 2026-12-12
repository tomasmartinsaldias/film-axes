"""STUB (doc 2 §2.3): nearest archetype by Euclidean distance instead of GMM membership."""

import numpy as np

from contracts.schemas import AXES, ArchetypeMatch, CriticMatch, ProfileView, UserVector
from ml.engine.catalog import Catalog

_PLACEHOLDER = {"id": "stub", "name": "Sin arquetipos", "description": "Stub: falta archetypes_gmm.json.", "mean": [0.0] * 7}


def profile_view(user: UserVector, cat: Catalog) -> ProfileView:
    data = cat.archetypes or {"archetypes": [_PLACEHOLDER], "critics": []}
    u = np.array(user.u)
    weights = np.exp([-np.sum((u - np.array(a["mean"])) ** 2) for a in data["archetypes"]])
    membership = weights / weights.sum()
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
