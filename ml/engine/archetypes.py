"""Archetype membership and affinity with critics (doc 2 §2.3, contracts.md §5, D-189, D-197)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from contracts.schemas import AXES, ArchetypeMatch, CriticMatch, ProfileView, UserVector
from ml.engine.catalog import Catalog

if TYPE_CHECKING:
    from ml.engine.taste_profile import TasteProfile

_PLACEHOLDER = {"id": "stub", "name": "Sin arquetipos", "description": "Falta archetypes_gmm.json.",
                "weight": 1.0, "mean": [0.0] * 7, "cov": np.eye(7).tolist()}

_MODEL_CACHE: dict[tuple[str, int], ArchetypesV2Model] = {}


@dataclass(frozen=True)
class ArchetypesV2Model:
    """Loaded archetypes v2 clustering & temperature-calibration model (D-189, D-197)."""

    archetype_ids: tuple[str, ...]
    centroids: np.ndarray  # (K, 32 + 64) float64, unit L2-norm
    pca_components: np.ndarray  # (32, T) float64
    pca_mean: np.ndarray  # (T,) float64
    motif_tags: tuple[str, ...]
    weight_motifs: float
    weight_collab: float
    temperature: float


def _default_data_dir() -> Path:
    return Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parents[2] / "data" / "mocks")


def load_archetypes_v2_model(data_dir: Path | str | None = None) -> ArchetypesV2Model:
    """Load `archetypes_v2_model.npz` from `data_dir` (or `DATA_DIR`), raising FileNotFoundError if missing."""
    base = Path(data_dir) if data_dir is not None else _default_data_dir()
    path = base / "archetypes_v2_model.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Archetypes v2 model artifact not found: {path}. "
            "Run ml/offline/export_archetypes_v2_model.py or fetch from Drive."
        )
    cache_key = (str(path.resolve()), path.stat().st_mtime_ns)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with np.load(path, allow_pickle=False) as data:
        model = ArchetypesV2Model(
            archetype_ids=tuple(str(x) for x in data["archetype_ids"].tolist()),
            centroids=np.asarray(data["centroids"], dtype=np.float64),
            pca_components=np.asarray(data["pca_components"], dtype=np.float64),
            pca_mean=np.asarray(data["pca_mean"], dtype=np.float64),
            motif_tags=tuple(str(x) for x in data["motif_tags"].tolist()),
            weight_motifs=float(data["weight_motifs"]),
            weight_collab=float(data["weight_collab"]),
            temperature=float(data["temperature"]),
        )
    _MODEL_CACHE[cache_key] = model
    return model


def _l2_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0.0 else np.zeros_like(v)


def _align_motifs(profile: TasteProfile, target_tags: tuple[str, ...]) -> np.ndarray:
    motifs = np.asarray(profile.motifs, dtype=np.float64)
    if motifs.size == 0:
        raise ValueError("TasteProfile.motifs is empty; genome_full.npz is required for v2 archetype assignment.")
    if not profile.motif_tags:
        if motifs.shape[0] != len(target_tags):
            raise ValueError(
                f"Motif dimension mismatch: profile has {motifs.shape[0]}, model expects {len(target_tags)}."
            )
        return motifs
    if profile.motif_tags == target_tags:
        return motifs

    idx_map = {tag: i for i, tag in enumerate(profile.motif_tags)}
    aligned = np.zeros(len(target_tags), dtype=np.float64)
    matched = 0
    for j, tag in enumerate(target_tags):
        if tag in idx_map:
            aligned[j] = motifs[idx_map[tag]]
            matched += 1
    if matched == 0:
        raise ValueError("No overlap between TasteProfile.motif_tags and model motif_tags.")
    return aligned


def assign_archetypes(
    profile: TasteProfile,
    k: int = 3,
    *,
    model: ArchetypesV2Model | None = None,
    data_dir: Path | str | None = None,
) -> list[tuple[str, float]]:
    """Assign top-`k` v2 archetypes `(archetype_id, percentage)` from a `TasteProfile` (motifs + collab)."""
    if k <= 0:
        return []
    m = model if model is not None else load_archetypes_v2_model(data_dir)
    if m.temperature <= 0.0:
        raise ValueError(f"Archetypes v2 model temperature must be positive, got {m.temperature}.")
    m_vec = _align_motifs(profile, m.motif_tags)
    motifs_pca = (m_vec - m.pca_mean) @ m.pca_components.T

    collab_raw = np.asarray(profile.collab, dtype=np.float64)
    expected_collab = m.centroids.shape[1] - m.pca_components.shape[0]
    if collab_raw.ndim != 1 or collab_raw.shape[0] != expected_collab:
        raise ValueError(
            f"Collab dimension mismatch: profile has {collab_raw.shape}, model expects ({expected_collab},)."
        )

    m_n = _l2_vec(motifs_pca)
    c_n = _l2_vec(collab_raw)
    combined = _l2_vec(np.concatenate([m.weight_motifs * m_n, m.weight_collab * c_n]))
    if float(np.linalg.norm(combined)) == 0.0:
        raise ValueError("TasteProfile has zero norm in both motifs and collab layers.")

    d2 = np.maximum(2.0 - 2.0 * (m.centroids @ combined), 0.0)
    logits = -d2 / m.temperature
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    top_n = min(k, len(m.archetype_ids))
    order = np.argsort(-probs, kind="stable")[:top_n]
    result = [(m.archetype_ids[int(i)], round(float(probs[i] * 100.0), 2)) for i in order]
    total_pct = sum(pct for _, pct in result)
    if total_pct > 100.0 and result:
        first_id, first_pct = result[0]
        result[0] = (first_id, round(first_pct - (total_pct - 100.0), 2))
    return result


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
