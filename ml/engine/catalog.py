"""Catalog loading: the only I/O in the engine."""

import json
import logging
import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse

from contracts.schemas import AXES, FilmCard

AXIS_COLUMNS = [f"ax_{axis}" for axis in AXES]
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
SVD_FACTORS = 64
CREW_ROLES = ("director", "writer", "cinematographer", "editor", "composer")
_EXTRA_CREW_ROLES = ("cinematographer", "editor", "composer")
_CATALOG_CREDIT_COLUMNS = (("director", "director_ids"), ("writer", "writer_ids"))

_EXCLUDED_KEYWORDS = frozenset({
    "woman director", "sequel", "remake", "prequel", "reboot", "spin off",
    "duringcreditsstinger", "aftercreditsstinger", "3d", "3d animation", "imax",
    "short film", "independent film", "feature film", "direct to video", "tv movie",
    "biography", "love", "death", "family", "friendship", "murder",
    "admiring", "amused", "audacious", "bold", "proud", "eager", "excited", "grateful", "cheerful", "wonder",
})
_EXCLUDED_KEYWORD_RE = re.compile(r"^based on\b", re.IGNORECASE)
_KEYWORD_MAX_DF_FRAC = 0.025


def is_motif_keyword(keyword: str) -> bool:
    """Return True if a TMDB keyword is a concrete motif rather than meta/noise/reaction."""
    kw = keyword.strip().lower()
    return bool(kw) and kw not in _EXCLUDED_KEYWORDS and not _EXCLUDED_KEYWORD_RE.match(kw)

_LOOKUP_SCHEMA = {"title_norm": pl.String, "year": pl.Int16, "tconst": pl.String, "source": pl.String}
_CREW_SCHEMA = {"tconst": pl.String, "person": pl.String, "role": pl.String}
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
    crew_roles: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_CREW_SCHEMA))
    svd: np.ndarray | None = None  # (N, 64) float32, df row order
    subs: np.ndarray | None = None  # (N, 64) float32 L2-normalized, df row order

    def __post_init__(self) -> None:
        if self.svd is None:
            self.svd = np.zeros((self.df.height, SVD_FACTORS), dtype=np.float32)
        if self.subs is None:
            self.subs = np.zeros((self.df.height, SVD_FACTORS), dtype=np.float32)

    @cached_property
    def has_sub(self) -> np.ndarray:
        """(N,) bool: catalog rows with a non-zero subtitle SVD vector."""
        return np.linalg.norm(self.subs, axis=1) > 0

    @cached_property
    def subs_mean(self) -> np.ndarray:
        """(64,) float32 mean subtitle vector over recommendable (>= 5000 votes) films with subtitles."""
        mask = self.has_sub & (self.df["num_votes"].to_numpy() >= 5000)
        if not mask.any():
            return np.zeros(self.subs.shape[1], dtype=np.float32)
        return self.subs[mask].mean(axis=0, dtype=np.float32)

    @cached_property
    def _credit_index(self) -> tuple[dict[str, scipy.sparse.csr_matrix], dict[str, list[str]]]:
        """Per role (5 crew roles), (N, people) 0/1 film-person matrix and column -> person index."""
        n = self.df.height
        mats: dict[str, scipy.sparse.csr_matrix] = {}
        people: dict[str, list[str]] = {}
        for role, column in _CATALOG_CREDIT_COLUMNS:
            col_vals = self.df[column].to_list() if column in self.df.columns else []
            mats[role], people[role] = _role_matrix(n, ((i, p) for i, ids in enumerate(col_vals) for p in (ids or [])))
        by_role: dict[str, list[tuple[int, str]]] = {role: [] for role in _EXTRA_CREW_ROLES}
        if self.crew_roles.height:
            for row in self.crew_roles.iter_rows(named=True):
                role = row["role"]
                if role in by_role and (r := self.idx.get(row["tconst"])) is not None:
                    by_role[role].append((r, row["person"]))
        for role in _EXTRA_CREW_ROLES:
            mats[role], people[role] = _role_matrix(n, by_role[role])
        return mats, people

    @cached_property
    def credits(self) -> dict[str, scipy.sparse.csr_matrix]:
        """Per role (5 crew roles), a (N, people) 0/1 film-person matrix. Built on first use."""
        return self._credit_index[0]

    @cached_property
    def credit_people(self) -> dict[str, list[str]]:
        """Per role (5 crew roles), column index -> person id/name matching `credits`."""
        return self._credit_index[1]

    @cached_property
    def keyword_idf(self) -> dict[str, float]:
        """IDF weights over rare motif TMDB keywords (df >= 2 and df/N <= _KEYWORD_MAX_DF_FRAC)."""
        if "tmdb_keywords" not in self.df.columns or self.df.height == 0:
            return {}
        n = self.df.height
        df_counts: dict[str, int] = {}
        for kws in self.df["tmdb_keywords"].to_list():
            if not kws:
                continue
            unique = {kw.strip().lower() for kw in kws if isinstance(kw, str) and kw.strip()}
            for kw in unique:
                df_counts[kw] = df_counts.get(kw, 0) + 1
        return {
            kw: math.log((n + 1) / (df + 1))
            for kw, df in df_counts.items()
            if is_motif_keyword(kw) and df >= 2 and (df / n <= _KEYWORD_MAX_DF_FRAC if n >= 100 else df < n)
        }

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


def _role_matrix(n_films: int, pairs) -> tuple[scipy.sparse.csr_matrix, list[str]]:
    people: dict[str, int] = {}
    rows, cols = [], []
    for i, person in dict.fromkeys(pairs):
        rows.append(i)
        cols.append(people.setdefault(person, len(people)))
    mat = scipy.sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_films, len(people)))
    return mat, list(people)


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


def _load_svd(data_dir: Path, idx: dict[str, int]) -> np.ndarray:
    n = len(idx)
    factors_path = data_dir / "svd_item_factors.npz"
    index_path = data_dir / "svd_item_index.json"
    if not (factors_path.exists() and index_path.exists()):
        # without factors the collaborative signal is None everywhere and w2 moves to the axes (never evaluated)
        logging.getLogger(__name__).warning("missing %s: no collaborative signal (run ml.offline.build_svd_factors)",
                                            factors_path)
        return np.zeros((n, SVD_FACTORS), dtype=np.float32)
    with np.load(factors_path) as data:
        source = (data["V"] if "V" in data else data[data.files[0]]).astype(np.float32)
    out = np.zeros((n, source.shape[1]), dtype=np.float32)
    tconsts = json.loads(index_path.read_text("utf-8"))
    pairs = [(i, idx[t]) for i, t in enumerate(tconsts) if t in idx]
    if pairs:
        src_rows, dst_rows = zip(*pairs)
        out[list(dst_rows)] = source[list(src_rows)]
    return out


def _load_subs(data_dir: Path, idx: dict[str, int]) -> np.ndarray:
    n = len(idx)
    subs_path = data_dir / "subs_tfidf_svd64.npz"
    if not subs_path.exists():
        return np.zeros((n, SVD_FACTORS), dtype=np.float32)
    with np.load(subs_path) as data:
        tconsts = [str(t) for t in data["tconsts"].tolist()]
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        has_sub = np.asarray(data["has_sub"], dtype=bool) if "has_sub" in data else np.linalg.norm(vectors, axis=1) > 0
    out = np.zeros((n, vectors.shape[1]), dtype=np.float32)
    pairs = [(i, idx[t]) for i, t in enumerate(tconsts) if has_sub[i] and t in idx]
    if pairs:
        src_rows, dst_rows = zip(*pairs)
        selected = vectors[list(src_rows)]
        norms = np.linalg.norm(selected, axis=1, keepdims=True)
        nonzero = norms[:, 0] > 0
        selected[nonzero] /= norms[nonzero]
        selected[~nonzero] = 0.0
        out[list(dst_rows)] = selected
    return out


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
        svd=_load_svd(data_dir, idx),
        subs=_load_subs(data_dir, idx),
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
    if (path := data_dir / "crew_roles.parquet").exists():
        cat.crew_roles = pl.read_parquet(path)
    return cat
