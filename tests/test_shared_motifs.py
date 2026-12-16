"""Tests for D-168: Explanation.shared_motifs and copilot narrative grounding."""

import json
import re

import numpy as np
import polars as pl
import scipy.sparse as sp

from backend.copilot import _build_narrative_prompt
from backend.models import AxisMeta
from contracts.schemas import AXES, Explanation, FilmCard, Lanes, RecommendationCard, UserVector
from ml.engine.catalog import Catalog, is_motif_keyword
from ml.engine.reranker_explainer import MAX_SHARED_CREDIT_MOTIFS, MAX_SHARED_MOTIFS, _shared_motifs, explain


def _make_catalog(
    rows: list[dict],
    crew_rows: list[dict] | None = None,
    *,
    include_director_ids: bool = True,
    include_keywords: bool = True,
) -> Catalog:
    n = len(rows)
    base = {
        "tconst": [r["tconst"] for r in rows],
        "movie_id": list(range(n)),
        "title": [r.get("title", f"Film {i}") for i, r in enumerate(rows)],
        "year": [r.get("year", 2000 + i) for i, r in enumerate(rows)],
        "runtime_minutes": [100] * n,
        "genres": [r.get("genres", ["Drama"]) for r in rows],
        "director_names": [r.get("director_names", [f"Dir {i}"]) for i, r in enumerate(rows)],
        "poster_path": [None] * n,
        "average_rating": [7.5] * n,
        "num_votes": [50_000] * n,
        "imdb_z": [0.5] * n,
        "overview": [r.get("overview", "A story.") for r in rows],
    }
    if include_director_ids:
        base["director_ids"] = [r.get("director_ids", [f"nm900{i}"]) for i, r in enumerate(rows)]
    if any("writer_ids" in r for r in rows):
        base["writer_ids"] = [r.get("writer_ids", []) for r in rows]
    if include_keywords:
        base["tmdb_keywords"] = [r.get("tmdb_keywords", []) for r in rows]

    df = pl.DataFrame(base)
    crew_df = (
        pl.DataFrame(crew_rows, schema={"tconst": pl.String, "person": pl.String, "role": pl.String})
        if crew_rows
        else pl.DataFrame(schema={"tconst": pl.String, "person": pl.String, "role": pl.String})
    )
    M = np.array([r.get("m", [0.4, 0.2, 0.1, 0.0, 0.3, -0.1, 0.2]) for r in rows], dtype=np.float32)
    return Catalog(
        df=df,
        M=M,
        idx={t: i for i, t in enumerate(df["tconst"])},
        knn=sp.csr_matrix((n, n), dtype=np.float32),
        lookup=pl.DataFrame(),
        D=np.zeros((n, 384), dtype=np.float16),
        crew_roles=crew_df,
    )


def test_shared_director_via_ids_and_names():
    cat = _make_catalog(
        [
            {"tconst": "tt01", "director_ids": ["nm001", "nm002"], "director_names": ["Joel Coen", "Ethan Coen"]},
            {"tconst": "tt02", "director_ids": ["nm002", "nm001"], "director_names": ["Ethan Coen", "Joel Coen"]},
            {"tconst": "tt03", "director_ids": ["nm003"], "director_names": ["Other Dir"]},
        ]
    )
    motifs = _shared_motifs(cat, "tt01", ["tt02", "tt03"])
    assert motifs == ["Dirección de Joel Coen", "Dirección de Ethan Coen"]


def test_shared_director_fallback_without_director_ids():
    cat = _make_catalog(
        [
            {"tconst": "tt01", "director_names": ["Claire Denis"]},
            {"tconst": "tt02", "director_names": ["Claire Denis"]},
        ],
        include_director_ids=False,
    )
    assert _shared_motifs(cat, "tt01", ["tt02"]) == ["Dirección de Claire Denis"]


def test_shared_non_director_crew_roles_never_emit_imdb_ids():
    cat = _make_catalog(
        [
            {"tconst": "tt01", "director_ids": ["nm001"], "director_names": ["Dir A"], "writer_ids": ["nm100"]},
            {"tconst": "tt02", "director_ids": ["nm002"], "director_names": ["Dir B"], "writer_ids": ["nm100"]},
        ],
        crew_rows=[
            {"tconst": "tt01", "person": "nm200", "role": "cinematographer"},
            {"tconst": "tt02", "person": "nm200", "role": "cinematographer"},
            {"tconst": "tt01", "person": "nm300", "role": "composer"},
            {"tconst": "tt02", "person": "nm300", "role": "composer"},
            {"tconst": "tt01", "person": "nm400", "role": "editor"},
            {"tconst": "tt02", "person": "nm400", "role": "editor"},
        ],
    )
    motifs = _shared_motifs(cat, "tt01", ["tt02"], max_motifs=5)
    assert motifs == ["Mismo guionista", "Misma fotografía", "Misma música", "Mismo montaje"]
    assert all(not re.search(r"\bnm\d+\b", m) for m in motifs)


def test_keyword_idf_ordering_and_tiebreak():
    rows = [
        {"tconst": "tt00", "tmdb_keywords": ["rare motif", "medium motif", "tie a", "tie b"]},
        {"tconst": "tt01", "tmdb_keywords": ["rare motif", "medium motif", "tie a", "tie b"]},
        {"tconst": "tt02", "tmdb_keywords": ["medium motif", "tie a", "tie b"]},
        {"tconst": "tt03", "tmdb_keywords": ["medium motif"]},
    ] + [{"tconst": f"tt{i:02d}", "tmdb_keywords": []} for i in range(4, 20)]
    cat = _make_catalog(rows)
    # "rare motif" has df=2 (highest IDF); "tie a" & "tie b" have df=3 (equal IDF, hits=2 in anchors tt01,tt02)
    motifs = _shared_motifs(cat, "tt00", ["tt01", "tt02"], max_motifs=4)
    assert motifs == ["rare motif", "tie a", "tie b", "medium motif"]


def test_combination_reserves_keyword_slot_and_backfills_extra_credit():
    rows = [
        {"tconst": "tt01", "director_ids": ["nm001"], "director_names": ["Dir Shared"], "writer_ids": ["nm100"], "tmdb_keywords": ["time loop"]},
        {"tconst": "tt02", "director_ids": ["nm001"], "director_names": ["Dir Shared"], "writer_ids": ["nm100"], "tmdb_keywords": ["time loop"]},
        {"tconst": "tt03", "director_ids": ["nm002"], "director_names": ["Dir Other"], "writer_ids": [], "tmdb_keywords": []},
    ]
    crew = [
        {"tconst": "tt01", "person": "nm200", "role": "cinematographer"},
        {"tconst": "tt02", "person": "nm200", "role": "cinematographer"},
    ]
    cat = _make_catalog(rows, crew_rows=crew)
    assert MAX_SHARED_CREDIT_MOTIFS == 2
    assert MAX_SHARED_MOTIFS == 3
    # 3 credits + 1 keyword -> 2 credits + 1 keyword
    assert _shared_motifs(cat, "tt01", ["tt02"]) == [
        "Dirección de Dir Shared",
        "Mismo guionista",
        "time loop",
    ]
    # No shared keywords -> 3rd credit backfills the 3rd slot
    cat_no_kw = _make_catalog(rows, crew_rows=crew, include_keywords=False)
    assert _shared_motifs(cat_no_kw, "tt01", ["tt02"]) == [
        "Dirección de Dir Shared",
        "Mismo guionista",
        "Misma fotografía",
    ]


def test_excluded_meta_keywords_and_own_genres():
    for bad in ("based on novel or book", "Based on Comic", "sequel", "woman director", "duringcreditsstinger", "admiring"):
        assert not is_motif_keyword(bad)
    assert is_motif_keyword("time loop")

    rows = [
        {
            "tconst": "tt01",
            "genres": ["Sci-Fi", "Film-Noir"],
            "tmdb_keywords": ["based on novel or book", "sequel", "woman director", "duringcreditsstinger", "admiring", "sci fi", "film noir", "memory loss"],
        },
        {
            "tconst": "tt02",
            "genres": ["Drama"],
            "tmdb_keywords": ["based on novel or book", "sequel", "woman director", "duringcreditsstinger", "admiring", "sci fi", "film noir", "memory loss"],
        },
    ] + [{"tconst": f"tt{i:02d}", "tmdb_keywords": []} for i in range(3, 15)]
    cat = _make_catalog(rows)
    assert _shared_motifs(cat, "tt01", ["tt02"]) == ["memory loss"]


def test_keyword_df_fraction_cap_when_catalog_ge_100():
    rows = []
    for i in range(100):
        kws = ["too common"] if i < 4 else []  # df=4 -> 4/100 = 0.04 > 0.025
        if i < 2:
            kws.append("rare enough")  # df=2 -> 2/100 = 0.02 <= 0.025
        rows.append({"tconst": f"tt{i:03d}", "tmdb_keywords": kws})
    cat = _make_catalog(rows)
    assert "too common" not in cat.keyword_idf
    assert "rare enough" in cat.keyword_idf
    assert _shared_motifs(cat, "tt000", ["tt001"]) == ["rare enough"]


def test_edge_cases_and_explain_populates_shared_motifs():
    cat_no_kw = _make_catalog(
        [
            {"tconst": "tt01", "director_ids": ["nm001"], "director_names": ["Dir A"]},
            {"tconst": "tt02", "director_ids": ["nm002"], "director_names": ["Dir B"]},
        ],
        include_keywords=False,
    )
    assert cat_no_kw.keyword_idf == {}
    assert _shared_motifs(cat_no_kw, "tt01", []) == []

    cat_nulls = _make_catalog(
        [
            {"tconst": "tt01", "tmdb_keywords": None, "director_names": None, "director_ids": None},
            {"tconst": "tt02", "tmdb_keywords": None, "director_names": None, "director_ids": None},
        ]
    )
    assert cat_nulls.keyword_idf == {}
    assert _shared_motifs(cat_nulls, "tt01", ["tt02"]) == []

    cat = _make_catalog(
        [
            {"tconst": "tt01", "director_ids": ["nm001"], "director_names": ["Bong Joon Ho"], "tmdb_keywords": ["class divide"]},
            {"tconst": "tt02", "director_ids": ["nm001"], "director_names": ["Bong Joon Ho"], "tmdb_keywords": ["class divide"]},
            {"tconst": "tt03", "director_ids": ["nm002"], "director_names": ["Other"], "tmdb_keywords": []},
        ]
    )
    user = UserVector(u=[0.4, 0.2, 0.1, 0.0, 0.3, -0.1, 0.2], source="coldstart", anchors_pool=["tt02"], seen=["tt02"])
    exp = explain(user, "tt01", cat)
    assert exp.shared_motifs == ["Dirección de Bong Joon Ho", "class divide"]


def test_copilot_narrative_prompt_includes_shared_motifs_and_grounding_rule():
    cat = _make_catalog([{"tconst": "tt01", "title": "Memories of Murder", "overview": "Two detectives investigate."}])
    card = RecommendationCard(
        film=cat.card("tt01"),
        score=0.9,
        explanation=Explanation(
            contributions={a: 100.0 / 7 for a in AXES},
            anchors=[],
            consensus_deviation=False,
            contrasts=[],
            shared_motifs=["Dirección de Bong Joon Ho", "small town"],
        ),
    )
    lanes = Lanes(optimal=[card], off_radar=[], stretch=[])
    axes_meta = [AxisMeta(key=a, pos_label=f"{a}+", neg_label=f"{a}-") for a in AXES]
    prompt = _build_narrative_prompt("algo policial", lanes, [], cat, axes_meta)

    assert "- Apoyate solo en la sinopsis (`overview`), ejes (`top_axes`), anclas (`anchors`) y motivos compartidos (`shared_motifs`) provistos." in prompt
    films_json = json.loads(prompt.split("FILMS: ", 1)[1])
    assert films_json[0]["shared_motifs"] == ["Dirección de Bong Joon Ho", "small town"]
