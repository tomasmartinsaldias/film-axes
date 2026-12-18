"""Tests for the thematic channel search (ml/engine/thematic.py) on a small synthetic catalog."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse

from ml.engine import thematic
from ml.engine.catalog import Catalog
from ml.engine.thematic import (
    CHANNELS,
    build_thematic_index,
    explain_pair,
    film_signature,
    tag_info,
    tag_vocabulary,
    thematic_search,
    votes_damping,
)

N, K = 50, 6
TAGS = ("surreal", "heist", "grief", "robots", "noir", "war")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@pytest.fixture
def world():
    rng = np.random.default_rng(0)
    tconsts = [f"tt{i:07d}" for i in range(N)]
    df = pl.DataFrame({
        "tconst": tconsts,
        "title": [f"Film {i}" for i in range(N)],
        "year": [2000 + i % 20 for i in range(N)],
        "num_votes": [50_000] * N,
        "director_names": [["Dir A"] if i < 5 else [f"Dir {i}"] for i in range(N)],
        "has_genome": [True] * 40 + [False] * 10,
    })
    cat = Catalog(
        df=df, M=np.zeros((N, 7), np.float32), idx={t: i for i, t in enumerate(tconsts)},
        knn=scipy.sparse.csr_matrix((N, N)), lookup=pl.DataFrame(), D=_unit(rng.normal(size=(N, 384))).astype(np.float16),
    )
    G = rng.normal(size=(N, K)).astype(np.float16)
    G[:, 0] = -1.0
    G[3, 0], G[7, 0], G[9, 0] = 5.0, 4.0, 3.0  # "surreal": 3, 7, 9 in that order
    G[45, 0] = 6.0  # imputed film with the strongest raw value
    cat.genome_tags, cat.genome_z = TAGS, G
    svd = rng.normal(size=(N, 64)).astype(np.float32)
    svd[1] = svd[0] + 0.01
    svd[2] = svd[0] - 0.05
    svd[49] = 0.0
    cat.svd = svd
    return cat


@pytest.fixture
def ix(world, tmp_path):
    out = build_thematic_index(world, tmp_path)
    out.tag_reliability[0] = 0.1  # imputed film 45 (raw z 6.0) must not beat the real films
    return out


@pytest.fixture
def fake_encoder(monkeypatch, world):
    """Queries starting with 'film<i>' embed to the (centered) doc vector of film i."""
    def enc(texts):
        return np.stack([_unit(world.D[int(t.split()[0][4:])].astype(np.float32)) for t in texts])

    monkeypatch.setattr(thematic, "encode_texts", enc)


def test_index_shapes_and_fallbacks(world, ix):
    assert ix.tags == TAGS and ix.G.shape == (N, K)
    assert ix.plot_source == "doc_minilm"
    assert ix.R is None and not ix.has_review.any()
    assert np.allclose(ix.tag_reliability[1:], 1.0)
    assert ix.genome_real.sum() == 40
    assert abs(np.linalg.norm(ix.P[0]) - 1.0) < 1e-4
    assert not ix.has_svd[49] and ix.has_svd[0]
    assert tag_vocabulary(ix) == list(TAGS)


def test_reliability_and_real_flags_from_genome_full(world, tmp_path):
    n = N
    np.savez(
        tmp_path / "genome_full.npz",
        tconst=np.array(list(world.idx)[::-1]),  # reversed order: the index must not assume row order
        tags=np.array([*TAGS, "extra"]), values=np.zeros((n, K + 1), np.float16),
        has_real=np.array([i < 10 for i in range(n)]),  # reversed => last 10 catalog rows are real
        oof_pearson=np.array([0.9, 0.2, 0.5, 0.7, 0.1, 0.6, 0.99], np.float32),
    )
    ix2 = build_thematic_index(world, tmp_path)
    assert ix2.tags == (*TAGS, "extra")  # the vocabulary is the whole genome_full, not cat.genome_tags
    assert np.allclose(ix2.tag_reliability, [0.9, 0.2, 0.5, 0.7, 0.1, 0.6, 0.99])
    assert ix2.genome_real[-1] and not ix2.genome_real[0]
    assert tag_vocabulary(ix2, 0.5) == ["surreal", "grief", "robots", "war", "extra"]
    assert ix2.reliable_on_imputed.tolist() == [True, False, True, True, False, True, True]


def test_reviews_aligned_by_tconst_and_min_count(world, tmp_path):
    rng = np.random.default_rng(1)
    sums = rng.normal(size=(N, 384)).astype(np.float32)
    cnt = np.array([5] * 20 + [2] * 30, dtype=np.int32)
    np.savez(tmp_path / "rt_minilm_agg.npz", tconst=np.array(list(world.idx)), sum_emb=sums, cnt=cnt)
    ix2 = build_thematic_index(world, tmp_path)
    assert ix2.has_review.sum() == 20 and ix2.R is not None


def test_plot_minilm_overrides_doc(world, tmp_path):
    emb = np.random.default_rng(2).normal(size=(N, 384)).astype(np.float16)
    np.savez(tmp_path / "plot_minilm.npz", tconst=np.array(list(world.idx)), emb=emb)
    assert build_thematic_index(world, tmp_path).plot_source == "plot_minilm"


def test_themes_ranking_and_unknown_tags(world, ix):
    res = thematic_search(world, ix, tags=["surreal", "doppelganger"])
    assert res["unknown_tags"] == ["doppelganger"]
    assert res["channels_used"] == ["themes"]
    top = [r["tconst"] for r in res["results"][:3]]
    assert top[:2] == ["tt0000003", "tt0000007"] or top[0] == "tt0000003"
    first = res["results"][0]
    assert first["evidence"]["matched_tags"][0]["tag"] == "surreal"
    assert first["evidence"]["matched_tags"][0]["real"] is True
    assert set(first["channel_ranks"]) == set(CHANNELS)


def test_imputed_tags_weighted_by_reliability(world, ix):
    res = thematic_search(world, ix, tags=["surreal"], limit=3)
    ids = [r["tconst"] for r in res["results"]]
    assert ids[0] == "tt0000003"  # film 45 (raw 6.0 but imputed, weight 0.1) falls below real films
    imp = [r for r in thematic_search(world, ix, tags=["surreal"], limit=50)["results"] if r["tconst"] == "tt0000045"]
    assert imp and imp[0]["evidence"]["genome_imputed"] is True


def test_exclude_tags_demote(world, ix):
    base = thematic_search(world, ix, tags=["surreal"], limit=50)
    assert base["results"][0]["tconst"] == "tt0000003"
    ix.G[3, 1] = 8.0  # film 3 is very "heist"
    ex = thematic_search(world, ix, tags=["surreal"], exclude_tags=["heist"], limit=50)
    assert "tt0000003" not in [r["tconst"] for r in ex["results"]]  # 5.0 - 8.0 < 0: no longer a match
    assert ex["results"][0]["tconst"] == "tt0000007"


def test_plot_channel_and_rrf_fusion(world, ix, fake_encoder):
    res = thematic_search(world, ix, plot_text="film20 a story")
    assert res["channels_used"] == ["plot"]
    assert res["results"][0]["tconst"] == "tt0000020"
    assert res["results"][0]["evidence"]["plot_similarity"] > 0.99
    both = thematic_search(world, ix, plot_text="film7 a story", tags=["surreal"], limit=5)
    assert both["channels_used"] == ["plot", "themes"]
    # film 7 is first in plot and second in themes: it must lead the fusion
    assert both["results"][0]["tconst"] == "tt0000007"
    r = both["results"][0]
    assert r["channel_ranks"]["plot"] == 1 and r["channel_ranks"]["themes"] == 2
    for x in both["results"]:
        assert 0.0 <= x["score"] <= 1.0


def test_candidates_restrict_results(world, ix, fake_encoder):
    cand = np.arange(10, 30)
    res = thematic_search(world, ix, plot_text="film7 x", candidates=cand, limit=50)
    assert {cat_i for cat_i in (world.idx[r["tconst"]] for r in res["results"])} <= set(cand.tolist())
    assert len(res["results"]) == 20


def test_channel_off_without_input(world, ix):
    assert thematic_search(world, ix) == {"channels_used": [], "unknown_tags": [], "results": []}
    res = thematic_search(world, ix, tone_text="bleak", tags=["surreal"])  # no review data: tone silently off
    assert res["channels_used"] == ["themes"]
    assert thematic_search(world, ix, tags=["nonsense"])["results"] == []


def test_tone_only_adds(world, tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    sums = rng.normal(size=(N, 384)).astype(np.float32)
    cnt = np.array([5] * 10 + [0] * 40, dtype=np.int32)
    np.savez(tmp_path / "rt_minilm_agg.npz", tconst=np.array(list(world.idx)), sum_emb=sums, cnt=cnt)
    ixr = build_thematic_index(world, tmp_path)
    monkeypatch.setattr(thematic, "encode_texts", lambda t: np.stack([_unit(sums[2] / 5)] * len(t)))
    plain = thematic_search(world, ixr, tags=["surreal"], limit=50)
    toned = thematic_search(world, ixr, tags=["surreal"], tone_text="x", limit=50)
    assert toned["channels_used"] == ["themes", "tone"]
    # films without reviews keep the same themes rank and appear in the result
    no_rev = [r for r in toned["results"] if world.idx[r["tconst"]] >= 10]
    assert no_rev and all(r["evidence"]["tone_similarity"] is None for r in no_rev)
    assert {r["tconst"] for r in plain["results"]} <= {r["tconst"] for r in toned["results"]}


def test_seeds_audience_and_exclusion(world, ix):
    res = thematic_search(world, ix, seed_tconsts=["tt0000000"], limit=5)
    assert "audience" in res["channels_used"]
    ids = [r["tconst"] for r in res["results"]]
    assert "tt0000000" not in ids
    by_aud = {r["tconst"]: r["channel_ranks"]["audience"] for r in res["results"]}
    assert by_aud.get("tt0000001") == 1 and by_aud.get("tt0000002") == 2
    # directors shared by films 0..4 show up as shared_people in seed_links
    r1 = next(r for r in res["results"] if r["tconst"] == "tt0000001")
    assert r1["evidence"]["seed_links"][0]["shared_people"] == ["Dir A"]
    assert thematic_search(world, ix, seed_tconsts=["tt9999999"])["results"] == []
    # a seed without svd data switches the channel off
    assert thematic_search(world, ix, seed_tconsts=["tt0000049"])["channels_used"] == []


def test_votes_damping_and_obscure(world, ix):
    assert votes_damping(np.array([0, 3000, 10**6]))[[0, 1, 2]].tolist() == pytest.approx([0.35, 1.0, 1.0])
    votes = world.df["num_votes"].to_numpy().copy()
    votes[3] = 20
    world.df = world.df.with_columns(pl.Series("num_votes", votes))
    damped = thematic_search(world, ix, tags=["surreal"], limit=3)
    assert damped["results"][0]["tconst"] != "tt0000003"
    free = thematic_search(world, ix, tags=["surreal"], limit=3, allow_obscure=True)
    assert free["results"][0]["tconst"] == "tt0000003"


def test_signature_and_explain_pair(world, ix):
    sig = film_signature(world, ix, "tt0000003", k=3)
    assert sig[0] == {"tag": "surreal", "z": 5.0, "real": True, "pct": 0.975}
    assert film_signature(world, ix, "tt0000045", k=1) == []  # imputed film: no evidence
    assert film_signature(world, ix, "tt0000045", k=1, include_imputed=True)[0]["real"] is False
    ex = explain_pair(world, ix, "tt0000003", "tt0000007")
    assert ex["shared_tags"][0]["tag"] == "surreal"
    assert ex["tone_similarity"] is None
    assert explain_pair(world, ix, "tt0000001", "tt0000002")["shared_people"] == ["Dir A"]


def test_corrupt_artifacts_do_not_break_index(world, tmp_path):
    for name in ("rt_minilm_agg.npz", "genome_full.npz", "plot_minilm.npz"):
        (tmp_path / name).write_bytes(b"not an npz")
    ix2 = build_thematic_index(world, tmp_path)
    assert ix2.R is None and not ix2.has_review.any()
    assert ix2.plot_source == "doc_minilm"
    assert np.allclose(ix2.tag_reliability, 1.0) and ix2.genome_real.sum() == 40


def test_rt_full_cache_fallback(world, tmp_path):
    data = tmp_path / "artifacts"
    data.mkdir()
    cache = tmp_path / "cache" / "rt_full"
    cache.mkdir(parents=True)
    rng = np.random.default_rng(4)
    np.savez(cache / "minilm_agg.npz", sum_emb=rng.normal(size=(N, 384)).astype(np.float32),
             cnt=np.full(N, 4, dtype=np.int32))  # no tconst key: same row order as the catalog
    assert build_thematic_index(world, data).has_review.all()
    (data / "rt_minilm_agg.npz").write_bytes(b"broken")  # broken primary: falls through to the cache
    assert build_thematic_index(world, data).has_review.all()


def test_exclude_only_filters_and_orders_by_votes(world, ix):
    votes = world.df["num_votes"].to_numpy().copy()
    votes[30] = 900_000
    world.df = world.df.with_columns(pl.Series("num_votes", votes))
    res = thematic_search(world, ix, exclude_tags=["surreal"], limit=50)
    ids = [r["tconst"] for r in res["results"]]
    assert res["channels_used"] == []
    assert ids[0] == "tt0000030"
    assert not {"tt0000003", "tt0000007", "tt0000009"} & set(ids)
    assert all(0.0 <= r["score"] <= 1.0 for r in res["results"])
    # with another channel, exclusion filters its order
    other = thematic_search(world, ix, tags=["heist"], exclude_tags=["surreal"], limit=50)
    assert not {"tt0000003", "tt0000007", "tt0000009"} & {r["tconst"] for r in other["results"]}


def test_encoder_failure_turns_channel_off(world, ix, monkeypatch):
    def boom(texts):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(thematic, "encode_texts", boom)
    res = thematic_search(world, ix, plot_text="a train heist", tags=["surreal"], tone_text="bleak")
    assert res["channels_used"] == ["themes"]
    assert thematic_search(world, ix, plot_text="a train heist")["results"] == []


def _full_genome_world(world, tmp_path, oof):
    """genome_full with aliases and raw values: film 45 is imputed, films 3 and 7 are real."""
    rng = np.random.default_rng(5)
    tags = ["super hero", "super-hero", "alter ego", "oscar"]
    vals = rng.uniform(0, 0.2, size=(N, 4)).astype(np.float32)
    vals[:20, 1] = 0.9  # "super-hero" has more real films than "super hero"
    vals[3, 2], vals[7, 2], vals[45, 2] = 0.9, 0.8, 0.95
    vals[45, 0] = 0.0
    np.savez(tmp_path / "genome_full.npz", tconst=np.array(list(world.idx)), tags=np.array(tags), values=vals,
             has_real=np.array([i < 40 for i in range(N)]), oof_pearson=np.array(oof, np.float32))
    return build_thematic_index(world, tmp_path)


def test_aliases_dedupe_and_resolve(world, tmp_path):
    ixf = _full_genome_world(world, tmp_path, [0.8, 0.8, 0.8, 0.8])
    assert ixf.tags == ("super-hero", "alter ego", "oscar")  # canonical = more real films
    assert tag_vocabulary(ixf) == ["super-hero", "alter ego", "oscar"]
    res = thematic_search(world, ixf, tags=["super hero", "Super_Hero", "Alter Ego"])
    assert res["unknown_tags"] == []
    assert tag_info(ixf, "super hero")["tag"] == "super-hero"
    assert tag_info(ixf, "nope") is None


def test_tag_info_kind_and_reliability(world, tmp_path):
    ixf = _full_genome_world(world, tmp_path, [0.8, 0.8, 0.3, 0.9])
    assert tag_info(ixf, "oscar") == {"tag": "oscar", "kind": "reception", "reliable_on_imputed": True, "n_real": 0}
    info = tag_info(ixf, "alter ego")
    assert info["kind"] == "theme" and info["reliable_on_imputed"] is False and info["n_real"] == 2
    assert tag_info(ixf, "super hero")["n_real"] == 20


def test_unreliable_tag_zero_on_imputed_but_not_real(world, tmp_path):
    bad = _full_genome_world(world, tmp_path, [0.8, 0.8, 0.3, 0.9])  # "alter ego" not reliable on imputed
    ids = [r["tconst"] for r in thematic_search(world, bad, tags=["alter ego"], limit=50)["results"]]
    assert ids[:2] == ["tt0000003", "tt0000007"] and "tt0000045" not in ids
    good = _full_genome_world(world, tmp_path, [0.8, 0.8, 0.9, 0.9])
    res = thematic_search(world, good, tags=["alter ego"], limit=50)["results"]
    imp = [r for r in res if r["tconst"] == "tt0000045"]
    assert imp, "reliable tag still ranks imputed films"
    assert imp[0]["evidence"]["genome_imputed"] is True and imp[0]["evidence"]["matched_tags"] == []
    real = [r for r in res if r["tconst"] == "tt0000003"][0]
    assert real["evidence"]["matched_tags"][0]["tag"] == "alter ego"


def test_imputed_film_has_no_shared_tags(world, tmp_path):
    ixf = _full_genome_world(world, tmp_path, [0.8, 0.8, 0.9, 0.9])
    assert explain_pair(world, ixf, "tt0000003", "tt0000007")["shared_tags"][0]["tag"] == "alter ego"
    assert explain_pair(world, ixf, "tt0000003", "tt0000045")["shared_tags"] == []


def test_lexical_channel_and_weights(world, ix, fake_encoder, monkeypatch):
    lex = np.zeros(N, np.float32)
    lex[[10, 11, 12]] = [3.0, 2.0, 1.0]
    monkeypatch.setattr(world, "theme_lexical_similarity", lambda q: lex, raising=False)
    res = thematic_search(world, ix, plot_text="film20 anything", limit=10)
    assert "lexical" in res["channels_used"]
    assert res["results"][0]["channel_ranks"]["lexical"] is not None
    # film 10 is the lexical winner; film 20 the plot winner. Weights decide who is first.
    only_lex = thematic_search(world, ix, plot_text="film20 x", weights={"plot": 0.0, "lexical": 1.0}, limit=3)
    only_plot = thematic_search(world, ix, plot_text="film20 x", weights={"plot": 1.0, "lexical": 0.0}, limit=3)
    assert only_lex["results"][0]["tconst"] == "tt0000010"
    assert only_plot["results"][0]["tconst"] == "tt0000020"


def test_seed_genome_feeds_themes_and_is_excluded(world, ix):
    res = thematic_search(world, ix, seed_tconsts=["tt0000003"], limit=5)  # film 3 is the top "surreal" film
    assert "themes" in res["channels_used"] and "audience" in res["channels_used"]
    ids = [r["tconst"] for r in res["results"]]
    assert "tt0000003" not in ids
    assert any(m["tag"] == "surreal" for r in res["results"] for m in r["evidence"]["matched_tags"])


def test_theme_clip_keeps_order_up_to_16(world, ix):
    ix.G[3, 0], ix.G[7, 0] = 15.0, 12.0  # above the old clip of 8
    res = thematic_search(world, ix, tags=["surreal"], limit=3)
    assert [r["tconst"] for r in res["results"]][:2] == ["tt0000003", "tt0000007"]


def test_theme_ties_break_by_popularity(world, ix):
    ix.G[:, 0] = 0.0
    ix.G[[20, 21], 0] = 5.0  # tied z
    world.df = world.df.with_columns(
        pl.when(pl.col("tconst") == "tt0000021").then(900_000).otherwise(pl.col("num_votes")).alias("num_votes")
    )
    res = thematic_search(world, ix, tags=["surreal"], allow_obscure=True, limit=2)
    assert [r["tconst"] for r in res["results"]] == ["tt0000021", "tt0000020"]


def test_two_stage_keeps_seed_themes_and_reranks_by_modifiers(world, ix, tmp_path):
    from ml.engine.thematic import is_person_tag, seed_theme_tags, two_stage_search

    ix.G[:, :] = -1.0
    ix.G[0, 0] = 3.0  # seed: "surreal"
    ix.G[[10, 11, 12], 0] = [2.0, 9.0, 8.0]  # share the seed's theme (11, 12 in the top 5%)
    ix.G[[11, 12], 2] = [5.0, 4.0]  # "grief" modifier on two of them
    ix.G[20, 2] = 3.0  # a "grief" film that is not the seed's theme
    ix.genome_real[:] = True
    assert seed_theme_tags(world, ix, ["tt0000000"]) == ["surreal"]
    assert is_person_tag(world, "c.s. lewis") and not is_person_tag(world, "surreal")
    res = two_stage_search(world, ix, seed_tconsts=["tt0000000"], refine_tags=["grief"], limit=3)
    ids = [r["tconst"] for r in res["results"]]
    assert "tt0000020" not in ids and "tt0000000" not in ids  # X's themes are a hard base; seed excluded
    assert ids[0] in ("tt0000011", "tt0000012")  # modifiers re-rank inside the base
    tags = [m["tag"] for m in res["results"][0]["evidence"]["matched_tags"]]
    assert "surreal" in tags and "grief" in tags
    assert res["base_tags"] == ["surreal"]


def test_person_tag_rule(world):
    from ml.engine.thematic import is_person_tag

    world.df = world.df.with_columns(pl.Series("director_names", [["Philip K. Dick"]] + [["D"]] * (N - 1)))
    assert is_person_tag(world, "c.s. lewis") and is_person_tag(world, "philip k. dick")
    assert not is_person_tag(world, "world war ii") and not is_person_tag(world, "a.i.")


def test_evidence_percentile_threshold(world, ix):
    from ml.engine.thematic import tag_percentile

    ix.G[:, 0] = 0.0
    ix.G[1, 0], ix.G[2, 0], ix.G[3, 0] = 1.0, 2.0, 5.0  # real films 0..39: only the top 2 reach p95
    assert tag_percentile(ix, 3, 0) >= 0.95 and tag_percentile(ix, 1, 0) < 0.95
    res = thematic_search(world, ix, tags=["surreal"], allow_obscure=True, limit=5)
    shown = {r["tconst"]: r["evidence"]["matched_tags"] for r in res["results"]}
    assert shown["tt0000003"] and shown["tt0000003"][0]["pct"] >= 0.95
    assert not shown.get("tt0000001", [])
    ix.G[3, 0] = 5.0
    assert all(s["pct_a"] >= 0.95 and s["pct_b"] >= 0.95 for s in explain_pair(world, ix, "tt0000003", "tt0000002")["shared_tags"])


def test_text_match_short_stem_guard():
    from ml.engine.thematic import _text_match

    aliases = {"longing": "longing", "toolong": "too long", "familybonds": "family bonds"}
    assert _text_match("longing", "too long", aliases) == 0.0
    assert _text_match("longing", "enormously long battle scene", aliases) == 0.0
    assert _text_match("dreams", "dream", aliases) == 0.6
    assert _text_match("bond", "family bonds", aliases) == 0.6


def test_soft_tags_weight_and_evidence(world, ix):
    ix.G[:] = 0.0
    ix.G[0, 0] = 4.0  # surreal (hard tag)
    ix.G[1, 2] = 4.0  # grief (soft tag, index 2 in TAGS)
    res = thematic_search(world, ix, tags=["surreal"], soft_tags=["grief"], allow_obscure=True, limit=5)
    ids = [r["tconst"] for r in res["results"]]
    assert ids[:2] == ["tt0000000", "tt0000001"]
    assert res["results"][0]["score"] > res["results"][1]["score"]


def test_find_tags_without_encoder_skips_bridge_min_csls(monkeypatch):
    import polars as pl
    from ml.engine.catalog import Catalog
    from ml.engine.thematic import ThematicIndex, find_tags

    n = 30
    kws = [["doppelganger"] if i < 12 else ["other"] for i in range(n)]
    df = pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "title": [f"Film {i}" for i in range(n)],
        "year": [2000 + i for i in range(n)],
        "num_votes": [5000] * n,
        "tmdb_keywords": kws,
        "overview": ["plot"] * n,
        "genres": [["Drama"]] * n,
    })
    cat = Catalog(
        df=df, M=np.zeros((n, 7), np.float32), idx={f"tt{i:07d}": i for i in range(n)},
        knn=scipy.sparse.csr_matrix((n, n)), lookup=pl.DataFrame(), D=np.zeros((n, 384), np.float32),
    )
    g = np.zeros((n, 2), np.float16)
    g[:12, 0] = 3.0  # "mistaken identity" enriched in doppelganger
    ix = ThematicIndex(
        tags=("mistaken identity", "heist"),
        G=g,
        genome_real=np.ones(n, dtype=bool),
        tag_reliability=np.ones(2, dtype=np.float32),
        P=np.zeros((n, 384), np.float32),
        P_mean=np.zeros(384, np.float32),
        plot_source="doc_minilm",
        R=None,
        R_mean=None,
        has_review=np.zeros(n, dtype=bool),
        S=np.zeros((n, 64), np.float32),
        has_svd=np.zeros(n, dtype=bool),
        n_real=np.array([12, 10], dtype=np.int32),
        tag_kinds=("theme", "theme"),
        aliases={"mistakenidentity": "mistaken identity", "heist": "heist"},
        tag_hub=np.ones(2, dtype=np.float32),  # positive hubness would make csls=-1.0 without encoder
    )
    monkeypatch.setattr("ml.engine.thematic.encode_texts", lambda _t: (_ for _ in ()).throw(OSError("no model")))
    res = {r["concept"]: r for r in find_tags(cat, ix, ["heist", "doppelganger"])}
    assert res["heist"]["candidates"][0]["tag"] == "heist"
    assert [c["tag"] for c in res["doppelganger"]["candidates"]] == ["mistaken identity"]
    assert res["doppelganger"]["candidates"][0].get("clues") == ["doppelganger"]


def test_find_tags_keyword_is_concept_bypasses_bridge_min_csls(monkeypatch):
    import polars as pl
    from ml.engine.catalog import Catalog
    from ml.engine.thematic import KW_EXACT_MIN_FILMS, ThematicIndex, find_tags

    n = 35
    kws = [["doppelganger"] if i < KW_EXACT_MIN_FILMS + 2 else ["other"] for i in range(n)]
    df = pl.DataFrame({
        "tconst": [f"tt{i:07d}" for i in range(n)],
        "title": [f"Film {i}" for i in range(n)],
        "year": [2000 + i for i in range(n)],
        "num_votes": [5000] * n,
        "tmdb_keywords": kws,
        "overview": ["plot"] * n,
        "genres": [["Drama"]] * n,
    })
    cat = Catalog(
        df=df, M=np.zeros((n, 7), np.float32), idx={f"tt{i:07d}": i for i in range(n)},
        knn=scipy.sparse.csr_matrix((n, n)), lookup=pl.DataFrame(), D=np.zeros((n, 384), np.float32),
    )
    g = np.zeros((n, 2), np.float16)
    g[: KW_EXACT_MIN_FILMS + 2, 0] = 3.0  # "mistaken identity" enriched in doppelganger
    ix = ThematicIndex(
        tags=("mistaken identity", "unrelated"),
        G=g,
        genome_real=np.ones(n, dtype=bool),
        tag_reliability=np.ones(2, dtype=np.float32),
        P=np.zeros((n, 384), np.float32),
        P_mean=np.zeros(384, np.float32),
        plot_source="doc_minilm",
        R=None,
        R_mean=None,
        has_review=np.zeros(n, dtype=bool),
        S=np.zeros((n, 64), np.float32),
        has_svd=np.zeros(n, dtype=bool),
        n_real=np.array([22, 20], dtype=np.int32),
        tag_kinds=("theme", "theme"),
        aliases={"mistakenidentity": "mistaken identity", "unrelated": "unrelated"},
    )
    # Encoder gives weak semantic similarity (< SEMANTIC_STRONG_CSLS) but >= BRIDGE_MIN_CSLS for the bridged tag
    def fake_enc(texts):
        out = np.zeros((len(texts), 384), np.float32)
        for idx_t, t in enumerate(texts):
            if t == "doppelganger" or t.startswith("mistaken identity"):
                out[idx_t, 0] = 1.0
            else:
                out[idx_t, (idx_t + 1) % 384] = 1.0
        return out

    monkeypatch.setattr("ml.engine.thematic.encode_texts", fake_enc)
    ix.tag_hub = np.array([1.5, 0.0], dtype=np.float32)  # csls(mistaken identity) = 2*1.0 - 1.5 = 0.5 < SEMANTIC_STRONG_CSLS
    res = find_tags(cat, ix, ["doppelganger"])[0]
    assert any(c["tag"] == "mistaken identity" and c["match"] == "tmdb" for c in res["candidates"])
