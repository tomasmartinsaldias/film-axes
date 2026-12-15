"""Generate realistic mock artifacts in data/mocks/ matching contracts.md §4."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from contracts.schemas import AXES
from ml.engine.copilot_session import normalize_title

ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = ROOT / "data" / "curated"
MOCKS_DIR = Path(__file__).resolve().parent

PROVIDERS_POOL = ["Netflix", "MUBI", "Max", "Prime Video", "Qubit", "Filmin"]
SYNTHETIC_GENRES = [
    "Drama",
    "Comedy",
    "Thriller",
    "Sci-Fi",
    "Documentary",
    "Crime",
    "Romance",
    "Horror",
    "Animation",
    "Mystery",
]
MOCK_DIRECTORS = [
    "Lucía Méndez",
    "Mateo Quiroga",
    "Claire Moreau",
    "Kenji Sato",
    "Elena Novak",
    "Tomasz Kowalski",
    "Sofía Alarcón",
    "Marco Bellini",
    "Nadia Benali",
    "Henrik Lindqvist",
]


def _pick_cold_start_pairs(real_df: pl.DataFrame) -> pl.DataFrame:
    """Select 35 cold start pairs (5 per axis, round-robin) from >=100k-vote real films."""
    eligible = real_df.filter(pl.col("num_votes") >= 100_000)
    tconsts = eligible["tconst"].to_list()
    axis_cols = [f"ax_{a}" for a in AXES]
    M = eligible.select(axis_cols).to_numpy().astype(np.float64)

    used_tconsts: set[str] = set()
    per_axis_rows: list[list[dict]] = []

    for k, axis in enumerate(AXES):
        candidates: list[tuple[int, float, float, str, str]] = []
        n = len(tconsts)
        for i in range(n):
            for j in range(i + 1, n):
                sep = float(abs(M[i, k] - M[j, k]))
                if sep <= 1.2:
                    continue
                # Ensure tconst_a leans positive and tconst_b leans negative on target axis
                a_idx, b_idx = (i, j) if M[i, k] >= M[j, k] else (j, i)
                off_dist = float(np.linalg.norm(np.delete(M[a_idx] - M[b_idx], k)))
                t_a, t_b = tconsts[a_idx], tconsts[b_idx]
                reuse_penalty = int(t_a in used_tconsts) + int(t_b in used_tconsts)
                candidates.append((reuse_penalty, off_dist, -sep, t_a, t_b))
        candidates.sort()

        picked: list[dict] = []
        axis_used: set[str] = set()
        for _, off_dist, neg_sep, t_a, t_b in candidates:
            if t_a in axis_used or t_b in axis_used:
                continue
            picked.append({
                "target_axis": axis,
                "tconst_a": t_a,
                "tconst_b": t_b,
                "separation": float(-neg_sep),
                "off_axis_dist": float(off_dist),
            })
            axis_used.update((t_a, t_b))
            used_tconsts.update((t_a, t_b))
            if len(picked) == 5:
                break
        if len(picked) < 5:
            raise RuntimeError(f"Not enough cold start pairs found for axis {axis}: {len(picked)}")
        per_axis_rows.append(picked)

    ordered: list[dict] = []
    for round_idx in range(5):
        for axis_idx in range(len(AXES)):
            row = per_axis_rows[axis_idx][round_idx]
            ordered.append({"pair_id": f"cs_{len(ordered) + 1:03d}", **row})

    return pl.DataFrame(
        ordered,
        schema={
            "pair_id": pl.String,
            "target_axis": pl.String,
            "tconst_a": pl.String,
            "tconst_b": pl.String,
            "separation": pl.Float32,
            "off_axis_dist": pl.Float32,
        },
    )


def _build_archetypes_and_critics(catalog_df: pl.DataFrame, M: np.ndarray) -> dict:
    """Build 8 cinephile archetypes and 4 reference critics matching contracts.md §4.2."""
    tconsts = catalog_df["tconst"].to_list()
    specs = [
        ("a1", "Formalista de Laberintos", "Buscás puesta en escena estilizada, enigma abierto y tracción estética por encima de la linealidad.", 0.14, [0.80, 0.35, -0.15, 0.75, -0.35, -0.25, 0.15]),
        ("a2", "Observador del Cotidiano", "Preferís la cámara transparente, el tiempo muerto y los vínculos íntimos sin solemnidad forzada.", 0.14, [-0.80, -0.45, -0.65, 0.25, 0.35, -0.10, -0.75]),
        ("a3", "Arquitecto de Tramas", "Te atrapan los engranajes narrativos precisos, la claridad dialéctica y la resolución de alto pulso.", 0.16, [0.15, -0.30, 0.85, -0.70, 0.20, 0.10, 0.25]),
        ("a4", "Humanista de Sala Grande", "Elegís el espectáculo épico con corazón cálido, catarsis compartida y peso mítico clásico.", 0.13, [0.35, 0.65, 0.45, -0.40, 0.85, -0.45, 0.85]),
        ("a5", "Cronista Escéptico", "Te interesan el poder, las instituciones y la conducta humana mirada con lucidez analítica y rigor.", 0.12, [-0.30, -0.75, 0.35, -0.55, -0.65, -0.45, 0.05]),
        ("a6", "Irónico de Culto", "Disfrutás el juego con las convenciones, el humor negro y el artificio lúdico sin bajar la intensidad.", 0.11, [0.60, -0.20, 0.30, -0.15, -0.20, 0.85, -0.10]),
        ("a7", "Contemplativo Trascendente", "Buscás obras graves, poéticas y metafísicas donde la forma invoca lo sagrado o lo misterioso.", 0.10, [0.55, 0.85, -0.70, 0.80, 0.10, -0.80, 0.40]),
        ("a8", "Cámara Íntima Emocional", "Conectás con relatos cercanos, honestos y conmovedores sostenidos en dos personajes y su verdad.", 0.10, [-0.55, -0.10, 0.10, -0.45, 0.80, -0.25, -0.80]),
    ]

    # Only pick exemplars from real films (exclude synthetic tt99* mock films)
    real_mask = np.array([not t.startswith("tt99") for t in tconsts])
    real_indices = np.where(real_mask)[0]
    real_M = M[real_indices]

    cov = np.diag([0.18] * 7).tolist()
    archetypes = []
    for aid, name, desc, weight, mean_vec in specs:
        mean_arr = np.array(mean_vec, dtype=np.float32)
        dists = np.linalg.norm(real_M - mean_arr, axis=1)
        exemplars = [tconsts[int(real_indices[i])] for i in np.argsort(dists, kind="stable")[:3]]
        archetypes.append({
            "id": aid,
            "name": name,
            "description": desc,
            "weight": weight,
            "mean": [round(float(x), 4) for x in mean_vec],
            "cov": cov,
            "exemplar_tconsts": exemplars,
        })

    critics = [
        {"slug": "elena-formal", "name": "Elena Vance (Formalista)", "u": [0.75, 0.25, -0.30, 0.70, -0.40, -0.15, 0.20]},
        {"slug": "marcos-cronista", "name": "Marcos Roldán (Materialista)", "u": [-0.55, -0.70, 0.25, -0.50, -0.45, -0.35, -0.20]},
        {"slug": "clara-epica", "name": "Clara Sosa (Catarsis & Épica)", "u": [0.30, 0.55, 0.55, -0.45, 0.80, -0.40, 0.75]},
        {"slug": "julian-ludico", "name": "Julián Vega (Irónico)", "u": [0.50, -0.25, 0.40, -0.20, -0.15, 0.85, -0.25]},
    ]

    return {"version": "1.0.0", "k": len(archetypes), "archetypes": archetypes, "critics": critics}


def generate() -> None:
    rng = np.random.default_rng(42)

    gs = pl.read_csv(CURATED_DIR / "gold_standard_250.csv")
    sa = pl.read_csv(CURATED_DIR / "gold_sample_250.csv")
    real_joined = gs.join(
        sa.select(["tconst", "num_votes", "average_rating", "language", "genres"]),
        on="tconst",
        how="inner",
    )
    assert real_joined.height == 250, f"Expected 250 joined gold films, got {real_joined.height}"

    axis_cols = [f"ax_{a}" for a in AXES]
    rows: list[dict] = []

    for idx, r in enumerate(real_joined.iter_rows(named=True)):
        year = int(r["year"])
        num_votes = int(r["num_votes"])
        genres = [g.strip() for g in r["genres"].split("|") if g.strip()][:3]
        director = MOCK_DIRECTORS[idx % len(MOCK_DIRECTORS)]
        n_prov = int(rng.integers(1, 4))
        providers = sorted(rng.choice(PROVIDERS_POOL, size=n_prov, replace=False).tolist())
        has_genome = year <= 2019
        row = {
            "tconst": r["tconst"],
            "movie_id": 100_000 + idx,
            "tmdb_id": 500_000 + idx,
            "title": r["title"],
            "original_title": r["title"],
            "year": year,
            "runtime_minutes": int(rng.integers(85, 165)),
            "genres": genres,
            "director_ids": [f"nm{1_000_000 + (idx % len(MOCK_DIRECTORS)):07d}"],
            "director_names": [director],
            "writer_ids": [f"nm{2_000_000 + idx:07d}"],
            "average_rating": float(r["average_rating"]),
            "num_votes": num_votes,
            "original_language": r["language"],
            "budget_usd_adj": float(round(float(rng.uniform(1.5e6, 95e6)), 2)),
            "cast_size": int(rng.integers(6, 45)),
            "overview": (r["notes"] or "").strip() or f"{r['title']} ({year}) — {', '.join(genres)}.",
            "tmdb_keywords": [g.lower() for g in genres],
            "poster_path": None,
            "providers": providers,
            "has_genome": has_genome,
            "has_wiki": num_votes >= 20_000,
            "axes_source": "genome" if has_genome else "imputed",
        }
        for col in axis_cols:
            row[col] = float(np.clip(float(r[col]), -1.0, 1.0))
        rows.append(row)

    # Add 50 deterministic synthetic mock films (including 10 2023+ releases and 2 pre-2023 films without movie_id)
    for j in range(50):
        idx = 250 + j
        is_post_2023 = j >= 40
        if j in (40, 41):
            year = 2023
        elif is_post_2023:
            year = int(rng.integers(2024, 2026))
        else:
            year = int(rng.integers(1970, 2023))
        movie_id = None if ((is_post_2023 and j != 41) or j < 2) else 200_000 + j
        has_genome = (year <= 2019) and (movie_id is not None)
        n_genres = int(rng.integers(1, 4))
        genres = rng.choice(SYNTHETIC_GENRES, size=n_genres, replace=False).tolist()
        n_prov = int(rng.integers(1, 4))
        providers = sorted(rng.choice(PROVIDERS_POOL, size=n_prov, replace=False).tolist())
        director = MOCK_DIRECTORS[idx % len(MOCK_DIRECTORS)]
        tconst = f"tt99{j + 1:05d}"
        num_votes = int(rng.integers(1_500, 4_500)) if j in (40, 42) else int(rng.integers(3_000, 180_000))
        row = {
            "tconst": tconst,
            "movie_id": movie_id,
            "tmdb_id": 600_000 + j,
            "title": f"Mock Film {j + 1:02d}",
            "original_title": f"Mock Film {j + 1:02d}",
            "year": year,
            "runtime_minutes": int(rng.integers(82, 155)),
            "genres": genres,
            "director_ids": [f"nm{1_000_000 + (idx % len(MOCK_DIRECTORS)):07d}"],
            "director_names": [director],
            "writer_ids": [f"nm{2_000_000 + idx:07d}"],
            "average_rating": float(round(float(rng.uniform(5.8, 8.5)), 1)),
            "num_votes": num_votes,
            "original_language": str(rng.choice(["en", "es", "fr", "ja", "ko"])),
            "budget_usd_adj": float(round(float(rng.uniform(1e6, 60e6)), 2)),
            "cast_size": int(rng.integers(5, 35)),
            "overview": f"Mock {genres[0].lower()} film from {year} used for development and testing.",
            "tmdb_keywords": [g.lower() for g in genres],
            "poster_path": None,
            "providers": providers,
            "has_genome": has_genome,
            "has_wiki": False,
            "axes_source": "genome" if has_genome else "imputed",
        }
        vec = np.round(rng.uniform(-1.0, 1.0, size=7) * 4) / 4
        for col, val in zip(axis_cols, vec):
            row[col] = float(np.clip(val, -1.0, 1.0))
        rows.append(row)

    df = pl.DataFrame(rows)

    ratings = df["average_rating"].to_numpy().astype(np.float64)
    imdb_z = ((ratings - ratings.mean()) / ratings.std()).astype(np.float32)

    votes = df["num_votes"].to_numpy()
    ranks = np.argsort(np.argsort(votes, kind="stable"), kind="stable")
    quartiles = (1 + (ranks * 4) // len(votes)).astype(np.int8)

    M = df.select(axis_cols).to_numpy().astype(np.float32)
    polarization = (np.linalg.norm(M, axis=1) / np.sqrt(7.0)).astype(np.float32)

    df = df.with_columns([
        pl.Series("imdb_z", imdb_z, dtype=pl.Float32),
        pl.Series("num_votes_quartile", quartiles, dtype=pl.Int8),
        pl.Series("polarization", polarization, dtype=pl.Float32),
    ]).cast({
        "tconst": pl.String,
        "movie_id": pl.Int32,
        "tmdb_id": pl.Int32,
        "title": pl.String,
        "original_title": pl.String,
        "year": pl.Int16,
        "runtime_minutes": pl.Int16,
        "genres": pl.List(pl.String),
        "director_ids": pl.List(pl.String),
        "director_names": pl.List(pl.String),
        "writer_ids": pl.List(pl.String),
        "average_rating": pl.Float32,
        "num_votes": pl.Int32,
        "imdb_z": pl.Float32,
        "num_votes_quartile": pl.Int8,
        "original_language": pl.String,
        "budget_usd_adj": pl.Float32,
        "cast_size": pl.Int16,
        "overview": pl.String,
        "tmdb_keywords": pl.List(pl.String),
        "poster_path": pl.String,
        "providers": pl.List(pl.String),
        "has_genome": pl.Boolean,
        "has_wiki": pl.Boolean,
        **{col: pl.Float32 for col in axis_cols},
        "polarization": pl.Float32,
        "axes_source": pl.String,
    })

    # Reorder columns to match contracts.md §4.1 + §4.2 cleanly
    ordered_cols = [
        "tconst", "movie_id", "tmdb_id", "title", "original_title", "year",
        "runtime_minutes", "genres", "director_ids", "director_names", "writer_ids",
        "average_rating", "num_votes", "imdb_z", "num_votes_quartile",
        "original_language", "budget_usd_adj", "cast_size", "overview",
        "tmdb_keywords", "poster_path", "providers", "has_genome", "has_wiki",
        *axis_cols, "polarization", "axes_source",
    ]
    df = df.select(ordered_cols)

    MOCKS_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(MOCKS_DIR / "catalog_7axes.parquet")

    lookup_df = df.select([
        pl.col("title").map_elements(normalize_title, return_dtype=pl.String).alias("title_norm"),
        pl.col("year").cast(pl.Int16),
        pl.col("tconst"),
        pl.lit("primary").cast(pl.String).alias("source"),
    ])
    lookup_df.write_parquet(MOCKS_DIR / "title_lookup.parquet")

    bank_df = _pick_cold_start_pairs(real_joined)
    bank_df.write_parquet(MOCKS_DIR / "cold_start_bank.parquet")

    sigma0 = np.cov(M.astype(np.float64), rowvar=False) + 0.05 * np.eye(7, dtype=np.float64)
    np.save(MOCKS_DIR / "sigma0.npy", sigma0)

    pop_mean = np.zeros(7, dtype=np.float32)
    np.save(MOCKS_DIR / "pop_mean.npy", pop_mean)

    archetypes_payload = _build_archetypes_and_critics(df, M)
    (MOCKS_DIR / "archetypes_gmm.json").write_text(
        json.dumps(archetypes_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    calibrator_payload = {
        "version": "2.0.0",
        "method": "ridge",
        "axes": {axis: {"coef": [0.0] * 384, "intercept": 0.0} for axis in AXES},
        "clip": [-1, 1],
        "fit": {axis: {"r2": 0.0, "spearman": 0.0} for axis in AXES},
    }
    (MOCKS_DIR / "minilm_calibrator.json").write_text(
        json.dumps(calibrator_payload) + "\n",
        encoding="utf-8",
    )

    print(f"Generated mocks in {MOCKS_DIR}: {df.height} films, {bank_df.height} cold start pairs.")


if __name__ == "__main__":
    generate()
