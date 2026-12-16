"""Unit tests for Cohen's kappa evaluation and gate logic (D-204)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score

from ml.offline.archetypes_v3_paso1b import (
    bootstrap_kappa_ci,
    cohen_kappa_stats,
    evaluate_gate_and_select_winner,
)


def test_cohen_kappa_matches_sklearn_on_concentrated_marginals() -> None:
    rng = np.random.default_rng(123)
    # Simulate concentrated marginals (~75% in cluster 0)
    y1 = rng.choice(8, size=111, p=[0.75, 0.10, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01])
    y2 = y1.copy()
    flip_idx = rng.choice(111, size=20, replace=False)
    y2[flip_idx] = rng.choice(8, size=20, p=[0.70, 0.10, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01])

    kappa, p_o, p_e = cohen_kappa_stats(y1, y2, k=8)
    expected = float(cohen_kappa_score(y1, y2))
    assert np.isclose(kappa, expected, atol=1e-12)
    assert p_e > 0.50
    assert np.isclose(p_o, float(np.mean(y1 == y2)))


def test_bootstrap_kappa_ci_reproducible_and_ordered() -> None:
    rng = np.random.default_rng(7)
    y1 = rng.choice(8, size=111, p=[0.50, 0.20, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03])
    y2 = y1.copy()
    y2[:25] = rng.choice(8, size=25)

    k1, lo1, hi1 = bootstrap_kappa_ci(y1, y2, k=8, n_boot=500, seed=42)
    k2, lo2, hi2 = bootstrap_kappa_ci(y1, y2, k=8, n_boot=500, seed=42)
    assert k1 == k2 and lo1 == lo2 and hi1 == hi2
    assert lo1 <= k1 <= hi1


def _fake_arm(
    arm: str,
    *,
    dec: float,
    ari: float,
    cov: int,
    kappa: float,
    ci_low: float,
    ci_high: float,
    boot_kappa: float,
    steps: int,
    excluded: bool = False,
) -> dict:
    if excluded:
        return {"arm": arm, "excluded": True, "n_users": 15_000, "processing_steps": steps}
    return {
        "arm": arm,
        "excluded": False,
        "processing_steps": steps,
        "n_users": 80_000,
        "max_abs_decade_delta_pp": dec,
        "stability_ari_mean": ari,
        "people": {
            "kappa": kappa,
            "kappa_ci_low": ci_low,
            "kappa_ci_high": ci_high,
            "clusters_with_ge1_person": cov,
            "coldstart_5films_200reps": {"kappa_vs_full": boot_kappa},
        },
    }


def test_gate_and_tiebreak_overlapping_ci_then_steps() -> None:
    arms = [
        _fake_arm("B0", dec=23.5, ari=0.927, cov=7, kappa=0.35, ci_low=0.20, ci_high=0.50, boot_kappa=0.20, steps=0),
        _fake_arm("B1", dec=6.4, ari=0.940, cov=7, kappa=0.55, ci_low=0.40, ci_high=0.70, boot_kappa=0.35, steps=1),  # fails dec
        _fake_arm("B1+B2", dec=4.2, ari=0.930, cov=8, kappa=0.50, ci_low=0.38, ci_high=0.62, boot_kappa=0.42, steps=2),
        _fake_arm("B4", dec=3.1, ari=0.954, cov=8, kappa=0.49, ci_low=0.37, ci_high=0.61, boot_kappa=0.45, steps=3),
        _fake_arm("B1r15", dec=0.0, ari=0.0, cov=0, kappa=0.0, ci_low=0.0, ci_high=0.0, boot_kappa=0.0, steps=1, excluded=True),
    ]
    passing, winner, info = evaluate_gate_and_select_winner(arms)
    assert passing == ["B1+B2", "B4"]
    # CIs [0.38, 0.62] and [0.37, 0.61] overlap -> tie-breaker selects higher boot_kappa (B4)
    assert winner == "B4"
    assert set(info["overlapping_ci_tie_group"]) == {"B1+B2", "B4"}


def test_gate_no_passing_arms() -> None:
    arms = [
        _fake_arm("B0", dec=23.5, ari=0.927, cov=7, kappa=0.40, ci_low=0.25, ci_high=0.55, boot_kappa=0.20, steps=0),
        _fake_arm("B4", dec=3.1, ari=0.954, cov=8, kappa=0.48, ci_low=0.36, ci_high=0.60, boot_kappa=0.40, steps=3),
    ]
    passing, winner, _ = evaluate_gate_and_select_winner(arms)
    assert passing == []
    assert winner is None
