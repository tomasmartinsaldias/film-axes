"""Catalog loading: the only I/O in the engine."""

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse

from contracts.schemas import AXES, FilmCard

AXIS_COLUMNS = [f"ax_{axis}" for axis in AXES]
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
CREDIT_COLUMNS = ("director_ids", "writer_ids")

_LOOKUP_SCHEMA = {"title_norm": pl.String, "year": pl.Int16, "tconst": pl.String, "source": pl.String}
_BANK_SCHEMA = {
    "pair_id": pl.String,
    "target_axis": pl.String,
    "tconst_a": pl.String,
    "tconst_b": pl.String,
    "separation": pl.Float32,
    "off_axis_dist": pl.Float32,
}


@dataclass
class Catalog:
    df: pl.DataFrame  # catalog_7axes
    M: np.ndarray  # (N, 7) float32, df row order
    idx: dict[str, int]  # tconst -> row
    knn: scipy.sparse.csr_matrix  # reindexed to df order
    lookup: pl.DataFrame  # title_lookup
    D: np.ndarray  # (N, 384) float16, theme filter
    bank: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_BANK_SCHEMA))
    sigma0: np.ndarray = field(default_factory=lambda: np.eye(7))
    archetypes: dict | None = None
    pop_mean: np.ndarray | None = None

    @cached_property
    def credits(self) -> list[tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]]:
        """Per role (directors, writers), two (N, people) matrices: who is credited (0/1) and the same rows
        normalized to add up to 1. Built on first use."""
        return [_credits(self.df, column) for column in CREDIT_COLUMNS]

    def card(self, tconst: str) -> FilmCard:
        i = self.idx[tconst]
        row = self.df.row(i, named=True)
        poster = row.get("poster_path")
        return FilmCard(
            tconst=tconst,
            title=row["title"],
            year=row["year"],
            runtime_minutes=row.get("runtime_minutes"),
            genres=row["genres"],
            director_names=row["director_names"],
            poster_url=POSTER_BASE_URL + poster if poster else None,
            average_rating=row["average_rating"],
            num_votes=row["num_votes"],
            m=self.M[i].tolist(),
        )


def _credits(df: pl.DataFrame, column: str) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]:
    people: dict[str, int] = {}
    rows, cols = [], []
    for i, ids in enumerate(df[column].to_list() if column in df.columns else []):
        for person in dict.fromkeys(ids or []):
            rows.append(i)
            cols.append(people.setdefault(person, len(people)))
    shape = (df.height, len(people))
    films = scipy.sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)
    count = np.maximum(np.bincount(rows, minlength=df.height), 1) if rows else np.ones(df.height)
    return films, (scipy.sparse.diags(1 / count) @ films).tocsr()


def _load_knn(data_dir: Path, idx: dict[str, int]) -> scipy.sparse.csr_matrix:
    n = len(idx)
    matrix_path = data_dir / "item_knn_top50.npz"
    index_path = data_dir / "item_knn_index.json"
    if not (matrix_path.exists() and index_path.exists()):
        return scipy.sparse.csr_matrix((n, n), dtype=np.float32)
    source = scipy.sparse.load_npz(matrix_path).tocoo()
    positions = np.array([idx.get(t, -1) for t in json.loads(index_path.read_text("utf-8"))])
    rows, cols = positions[source.row], positions[source.col]
    keep = (rows >= 0) & (cols >= 0)
    return scipy.sparse.csr_matrix((source.data[keep], (rows[keep], cols[keep])), shape=(n, n))


def load_catalog(data_dir: Path) -> Catalog:
    """Only catalog_7axes.parquet is required; other artifacts fall back to empty values."""
    data_dir = Path(data_dir)
    df = pl.read_parquet(data_dir / "catalog_7axes.parquet")
    idx = {tconst: i for i, tconst in enumerate(df["tconst"])}
    cat = Catalog(
        df=df,
        M=df.select(AXIS_COLUMNS).to_numpy().astype(np.float32),
        idx=idx,
        knn=_load_knn(data_dir, idx),
        lookup=pl.DataFrame(schema=_LOOKUP_SCHEMA),
        D=np.zeros((df.height, 384), dtype=np.float16),
    )
    if (path := data_dir / "title_lookup.parquet").exists():
        cat.lookup = pl.read_parquet(path)
    if (path := data_dir / "doc_minilm.npy").exists():
        cat.D = np.load(path)
    if (path := data_dir / "cold_start_bank.parquet").exists():
        cat.bank = pl.read_parquet(path)
    if (path := data_dir / "sigma0.npy").exists():
        cat.sigma0 = np.load(path)
    if (path := data_dir / "pop_mean.npy").exists():
        cat.pop_mean = np.load(path)
    if (path := data_dir / "archetypes_gmm.json").exists():
        cat.archetypes = json.loads(path.read_text("utf-8"))
    return cat
