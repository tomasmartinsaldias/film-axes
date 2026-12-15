import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from contracts.schemas import AXES, UserVector
from ml.engine.archetypes import profile_view
from ml.engine.catalog import load_catalog
from ml.offline import cluster_archetypes as ca

N = 30


@pytest.fixture
def cat(tmp_path):
    rng = np.random.default_rng(0)
    pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(N)],
        "title": [f"Film {i}" for i in range(N)],
        "year": [1980 + i for i in range(N)],
        "director_names": [[f"Director {i // 2}"] for i in range(N)],
        "average_rating": [6.0 + (i % 5) * 0.5 for i in range(N)],
        "num_votes": [200_000 if i < 20 else 1_000 for i in range(N)],
        **{f"ax_{a}": rng.uniform(-1, 1, N).astype(np.float32) for a in AXES},
    }).write_parquet(tmp_path / "catalog_7axes.parquet")
    pl.DataFrame({
        "title_norm": [f"film {i}" for i in range(N)], "year": [1980 + i for i in range(N)],
        "tconst": [f"tt{i:07d}" for i in range(N)], "source": ["primary"] * N,
    }).write_parquet(tmp_path / "title_lookup.parquet")
    return load_catalog(tmp_path)


def ratings_of(cat, per_user: dict[int, int]) -> pl.DataFrame:
    rows = [(user, cat.df["tconst"][i], 0.5 + (user + i) % 9 * 0.5, 1_500_000_000 + i * 90_000)
            for user, n in per_user.items() for i in range(n)]
    return pl.DataFrame(rows, schema=["user_id", "tconst", "rating", "timestamp"], orient="row")


def user(u: list[float]) -> UserVector:
    return UserVector(u=u, source="import", anchors_pool=[], seen=[])


def archetype(key: str, mean: float, variance: float, weight: float) -> dict:
    """Varies along the first axis only: `variance` is that of the first axis."""
    return {"id": key, "name": key, "description": "", "weight": weight,
            "mean": [mean] + [0.0] * 6, "cov": np.diag([variance] + [0.1] * 6).tolist()}


def test_membership_uses_weight_and_covariance(cat):
    cat.archetypes = {"critics": [], "archetypes": [archetype("tight", 0.0, 0.01, 0.5),
                                                    archetype("wide", 0.8, 0.25, 0.5)]}
    near_tight = profile_view(user([0.35] + [0.0] * 6), cat).archetype
    assert near_tight.id == "wide"  # closer to "tight", but far more likely under "wide"
    assert sum(near_tight.membership.values()) == pytest.approx(1)

    cat.archetypes["archetypes"] = [archetype("rare", 0.5, 0.1, 0.05), archetype("common", -0.5, 0.1, 0.95)]
    assert profile_view(user([0.0] * 7), cat).archetype.id == "common"


def test_duel_results_are_compared_with_the_cold_start_view(cat):
    """A duel result is shrunk: 0.3 reads as the middle cluster in history space but as the far one after duels."""
    middle, far = archetype("middle", 0.1, 0.02, 0.5), archetype("far", 0.8, 0.02, 0.5)
    middle["coldstart"] = {k: v for k, v in archetype("", 0.0, 0.02, 0.5).items() if k in ("weight", "mean", "cov")}
    far["coldstart"] = {k: v for k, v in archetype("", 0.35, 0.02, 0.5).items() if k in ("weight", "mean", "cov")}
    cat.archetypes = {"critics": [], "archetypes": [middle, far]}
    duelled = user([0.3] + [0.0] * 6).model_copy(update={"source": "coldstart"})
    assert profile_view(duelled, cat).archetype.id == "far"
    assert profile_view(user(duelled.u), cat).archetype.id == "middle"
    del far["coldstart"]  # an artifact without the view for everyone falls back to the history mixture
    assert profile_view(duelled, cat).archetype.id == "middle"


def test_cold_start_view_weighs_users_by_membership():
    estimates = np.array([[0.0] * 7, [0.2] * 7, [1.0] * 7])
    view = ca.cold_start_view(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), estimates)
    assert view[0]["mean"] == pytest.approx([0.1] * 7) and view[1]["mean"] == pytest.approx([1.0] * 7)
    assert [v["weight"] for v in view] == pytest.approx([2 / 3, 1 / 3])
    assert np.all(np.linalg.eigvalsh(view[1]["cov"]) > 0)  # a single user still gives a usable covariance


def test_simulated_duels_point_to_the_true_vector(cat):
    cat.bank = pl.DataFrame({"pair_id": [f"p{i}" for i in range(12)], "target_axis": ["artifice"] * 12,
                             "tconst_a": [f"tt{i:07d}" for i in range(12)],
                             "tconst_b": [f"tt{i:07d}" for i in range(12, 24)]})
    truth = np.array([[0.8] + [0.0] * 6, [-0.8] + [0.0] * 6] * 20)
    estimates = ca.simulate_duels(truth, cat)
    assert estimates.shape == truth.shape and np.abs(estimates).max() <= 1
    assert estimates[::2, 0].mean() > 0 > estimates[1::2, 0].mean()
    assert np.array_equal(estimates, ca.simulate_duels(truth, cat))  # seeded


def test_membership_far_from_every_cluster_does_not_underflow(cat):
    cat.archetypes = {"critics": [], "archetypes": [archetype("a", 0.0, 1e-4, 0.5), archetype("b", 0.1, 1e-4, 0.5)]}
    membership = profile_view(user([-1.0] * 7), cat).archetype.membership
    assert np.isfinite(list(membership.values())).all() and sum(membership.values()) == pytest.approx(1)


def test_profile_view_without_artifact(cat):
    view = profile_view(user([0.0] * 7), cat)
    assert view.archetype.membership == {"stub": 1.0} and view.critics == []


def test_population_statistics(cat):
    ratings = ratings_of(cat, {1: 25, 2: 12, 3: ca.MIN_HISTORY - 1})
    cat.pop_mean = ca.population_mean(ratings, cat)
    expected = np.mean([cat.M[cat.idx[t]] for t in ratings["tconst"]], axis=0)  # per rating, not per film
    assert cat.pop_mean.dtype == np.float32 and cat.pop_mean == pytest.approx(expected, abs=1e-6)

    users, U = ca.population_vectors(ratings, cat)
    assert users.tolist() == [1, 2] and U.shape == (2, 7) and np.abs(U).max() <= 1  # the short history is left out


def test_exemplars_are_what_a_cluster_likes_more_than_the_rest(cat):
    liked = {1: [0, 2, 3, 25], 2: [0, 2, 3, 25], 3: [0, 8]}  # users 1-2 form cluster 0; film 25 is barely known
    ratings = pl.DataFrame([(u, cat.df["tconst"][i], 5.0) for u, films in liked.items() for i in films]
                           + [(3, cat.df["tconst"][4], 2.0)], schema=["user_id", "tconst", "rating"], orient="row")
    chosen = ca.exemplars(ratings, np.array([1, 2, 3]), np.array([0, 0, 1]), cat)
    # film 0 is liked by everyone (low lift); films 2 and 3 share a director; 4 was not liked
    assert [cat.idx[t] for t in chosen[0]] == [2, 0]
    assert [cat.idx[t] for t in chosen[1]] == [8, 0]


def test_names_follow_their_centroid_and_fail_if_it_moved():
    means = np.array([[0.5] * 7, [-0.5] * 7])
    named = [{"name": "low", "mean": [-0.5] * 7}, {"name": "high", "mean": [0.52] * 7}]
    assert [entry["name"] for entry in ca.assign_names(means, named)] == ["high", "low"]
    with pytest.raises(ValueError, match="moved"):
        ca.assign_names(means + 0.3, named)
    with pytest.raises(ValueError, match="names for"):
        ca.assign_names(means, named[:1])


def test_artifact_is_sorted_by_weight_and_served(cat):
    model = SimpleNamespace(weights_=np.array([0.3, 0.7]), means_=np.array([[0.4] * 7, [-0.4] * 7]),
                            covariances_=np.array([np.eye(7) * 0.1] * 2))
    named = [{"name": n, "description": "d", "mean": m} for n, m in (("up", [0.4] * 7), ("down", [-0.4] * 7))]
    artifact = ca.build_artifact(model, {0: ["tt0000000"], 1: ["tt0000001"]}, named, [])
    assert artifact["archetypes"][0]["exemplar_tconsts"] == ["tt0000001"]
    assert [(a["id"], a["name"]) for a in artifact["archetypes"]] == [("a1", "down"), ("a2", "up")]
    cat.archetypes = json.loads(json.dumps(artifact))
    assert profile_view(user([0.4] * 7), cat).archetype.name == "up"


def test_critic_goes_through_the_import_code(cat, tmp_path):
    cat.pop_mean = np.zeros(7, dtype=np.float32)
    folder = tmp_path / "critic"
    folder.mkdir()
    rows = "".join(f"2000-01-01,Film {i},{1980 + i},,{1 + i % 5}\n" for i in range(15))
    (folder / "ratings.csv").write_text("Date,Name,Year,Letterboxd URI,Rating\n" + rows, encoding="utf-8")
    (folder / "reviews.csv").write_text("Date,Name,Year,Letterboxd URI,Rating,Review\n", encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"slug": "c", "name": "Critic"}), encoding="utf-8")
    critic = ca.critic_vector(folder, cat)
    assert critic["slug"] == "c" and len(critic["u"]) == 7 and np.abs(critic["u"]).max() <= 1
    assert critic["u"] == pytest.approx(ca.critic_vector(folder, cat)["u"])
