"""Catalog loading: the only I/O in the engine."""

import json
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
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

_LATAM_COUNTRIES = (
    "AR", "BO", "BR", "CL", "CO", "CR", "CU", "DO", "EC", "GT", "HN", "HT",
    "MX", "NI", "PA", "PE", "PR", "PY", "SV", "UY", "VE",
)
_EUROPE_COUNTRIES = (
    "AT", "BE", "BG", "CH", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GB",
    "GR", "HR", "HU", "IE", "IS", "IT", "LT", "LU", "LV", "NL", "NO", "PL",
    "PT", "RO", "RS", "RU", "SE", "SI", "SK", "TR", "UA",
)
_NORDIC_COUNTRIES = ("DK", "FI", "IS", "NO", "SE")
_EAST_ASIA_COUNTRIES = ("CN", "HK", "JP", "KR", "TW")

REGION_COUNTRIES: dict[str, tuple[str, ...]] = {
    "LATAM": _LATAM_COUNTRIES,
    "LATINOAMERICA": _LATAM_COUNTRIES,
    "SOUTH_AMERICA": ("AR", "BO", "BR", "CL", "CO", "EC", "GY", "PE", "PY", "SR", "UY", "VE"),
    "NORTH_AMERICA": ("CA", "MX", "US"),
    "EUROPE": _EUROPE_COUNTRIES,
    "EUROPA": _EUROPE_COUNTRIES,
    "NORDIC": _NORDIC_COUNTRIES,
    "NORDICO": _NORDIC_COUNTRIES,
    "EAST_ASIA": _EAST_ASIA_COUNTRIES,
    "ASIA_ORIENTAL": _EAST_ASIA_COUNTRIES,
    "ASIA": (
        "AE", "AF", "BD", "CN", "HK", "ID", "IL", "IN", "IR", "JP", "KH", "KR",
        "KZ", "LB", "LK", "MM", "MY", "NP", "PH", "PK", "PS", "QA", "SA", "SG",
        "SY", "TH", "TR", "TW", "UZ", "VN",
    ),
    "AFRICA": ("BF", "CI", "CM", "DZ", "EG", "ET", "GH", "KE", "MA", "ML", "NG", "SN", "TN", "ZA"),
    "OCEANIA": ("AU", "FJ", "NZ", "PG"),
    "UK": ("GB",),
}

_THEME_TOKEN_RE = re.compile(r"[a-z0-9]+")
_THEME_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "over",
    "under", "after", "before", "between", "through", "during", "while", "where",
    "when", "who", "whom", "whose", "which", "what", "why", "how", "are", "was",
    "were", "been", "being", "have", "has", "had", "having", "does", "did", "doing",
    "will", "would", "should", "could", "can", "may", "might", "must", "shall",
    "not", "but", "yet", "nor", "than", "then", "there", "their", "they", "them",
    "she", "her", "hers", "him", "his", "its", "our", "ours", "you", "your", "yours",
    "one", "two", "out", "off", "all", "any", "each", "more", "most", "other",
    "some", "such", "only", "own", "same", "too", "very", "just", "also", "even",
    "film", "movie", "story",
    # Spanish stopwords & common false friends ("solo" != Han/Goodbye Solo) when theme skips Step 1
    "solo", "como", "para", "una", "con", "sin", "mas", "que", "del", "las", "los",
    "por", "sobre", "entre", "sino", "pelicula", "cine",
})


def expand_countries(values: Sequence[str]) -> list[str]:
    """Normalize country codes to uppercase and expand macro-regions, preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        code = raw.strip().upper()
        if not code:
            continue
        region_key = code.replace(" ", "_").replace("-", "_")
        expanded = REGION_COUNTRIES.get(region_key) or (code,)
        for c in expanded:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def _tokenize_theme(text: str) -> list[str]:
    return [
        tok
        for tok in _THEME_TOKEN_RE.findall(text.lower())
        if (len(tok) > 2 or tok == "ai") and tok not in _THEME_STOPWORDS
    ]


def is_motif_keyword(keyword: str) -> bool:
    """Return True if a TMDB keyword is a concrete motif rather than meta/noise/reaction."""
    kw = keyword.strip().lower()
    return bool(kw) and kw not in _EXCLUDED_KEYWORDS and not _EXCLUDED_KEYWORD_RE.match(kw)

_LOOKUP_SCHEMA = {"title_norm": pl.String, "year": pl.Int16, "tconst": pl.String, "source": pl.String}
_CREW_SCHEMA = {"tconst": pl.String, "person": pl.String, "role": pl.String}
_CAST_SCHEMA = {"tconst": pl.String, "top_cast": pl.List(pl.String), "tagline": pl.String}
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
    cast_top: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_CAST_SCHEMA))
    svd: np.ndarray | None = None  # (N, 64) float32, df row order
    subs: np.ndarray | None = None  # (N, 64) float32 L2-normalized, df row order
    data_dir: Path | None = None
    genome_tags: tuple[str, ...] = ()
    genome_z: np.ndarray | None = None  # (N, K) float16, separately z-scored real vs imputed
    genome_real: np.ndarray | None = None  # (N,) bool, df row order; True where the genome is measured, not imputed

    def __post_init__(self) -> None:
        if self.svd is None:
            self.svd = np.zeros((self.df.height, SVD_FACTORS), dtype=np.float32)
        if self.subs is None:
            self.subs = np.zeros((self.df.height, SVD_FACTORS), dtype=np.float32)

    @cached_property
    def cast_by_tconst(self) -> dict[str, tuple[list[str], str | None]]:
        """Map tconst -> (top_cast, tagline) from cast_top in RAM."""
        if self.cast_top.is_empty():
            return {}
        out: dict[str, tuple[list[str], str | None]] = {}
        has_tagline = "tagline" in self.cast_top.columns
        for row in self.cast_top.iter_rows(named=True):
            tc = str(row["tconst"])
            cast_list = [str(n) for n in (row.get("top_cast") or []) if n]
            tagline = str(row["tagline"]).strip() if has_tagline and row.get("tagline") else None
            out[tc] = (cast_list, tagline or None)
        return out

    @cached_property
    def person_names(self) -> dict[str, str]:
        """IMDb nconst -> name for the catalog's crew (person_names.parquet, D-254). Empty if the artifact is missing."""
        path = self.data_dir / "person_names.parquet" if self.data_dir else None
        try:
            if path is None or not path.exists():
                return {}
            return dict(pl.read_parquet(path, columns=["person", "name"]).iter_rows())
        except Exception:
            logging.getLogger(__name__).warning("person_names.parquet unreadable; crew stays unnamed", exc_info=True)
            return {}

    @cached_property
    def genome_tag_embeddings(self) -> np.ndarray:
        """(K, 384) float32 L2-normalized MiniLM embeddings for `genome_tags`."""
        if not self.genome_tags:
            return np.zeros((0, 384), dtype=np.float32)
        from ml.engine.text_encoder_onnx import encode_texts

        return encode_texts(list(self.genome_tags))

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

    @cached_property
    def _theme_tfidf(self) -> tuple[scipy.sparse.csr_matrix, dict[str, int], np.ndarray]:
        """Lazy sublinear TF-IDF index over title + overview + tmdb_keywords (weights 1 / 1 / 2 + 3 for phrases)."""
        n = self.df.height
        if n == 0:
            return scipy.sparse.csr_matrix((0, 0), dtype=np.float32), {}, np.empty(0, dtype=np.float32)

        titles = self.df["title"].to_list() if "title" in self.df.columns else [None] * n
        overviews = self.df["overview"].to_list() if "overview" in self.df.columns else [None] * n
        keywords_col = self.df["tmdb_keywords"].to_list() if "tmdb_keywords" in self.df.columns else [None] * n

        doc_tfs: list[Counter[str]] = []
        df_counts: Counter[str] = Counter()
        for title, overview, kws in zip(titles, overviews, keywords_col):
            tf: Counter[str] = Counter()
            if isinstance(title, str) and title:
                tf.update(_tokenize_theme(title))
            if isinstance(overview, str) and overview:
                tf.update(_tokenize_theme(overview))
            if kws:
                for kw in kws:
                    if not isinstance(kw, str) or not kw.strip():
                        continue
                    toks = _tokenize_theme(kw)
                    for tok in toks:
                        tf[tok] += 2
                    if len(toks) >= 2:
                        tf[" ".join(toks)] += 3
            doc_tfs.append(tf)
            df_counts.update(tf.keys())

        min_df = 2 if n >= 20 else 1
        max_df = max(2, int(0.15 * n)) if n >= 20 else n
        terms = [
            term
            for term, df in sorted(df_counts.items())
            if min_df <= df <= max_df
        ]
        vocab = {term: i for i, term in enumerate(terms)}
        if not vocab:
            return scipy.sparse.csr_matrix((n, 0), dtype=np.float32), {}, np.empty(0, dtype=np.float32)

        idf = np.empty(len(vocab), dtype=np.float32)
        for term, col in vocab.items():
            idf[col] = math.log((n + 1) / (df_counts[term] + 1)) + 1.0

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for r, tf in enumerate(doc_tfs):
            row_cols: list[int] = []
            row_vals: list[float] = []
            for term, count in tf.items():
                col = vocab.get(term)
                if col is not None and count > 0:
                    row_cols.append(col)
                    row_vals.append((1.0 + math.log(count)) * float(idf[col]))
            if row_vals:
                norm = math.sqrt(sum(v * v for v in row_vals))
                if norm > 0:
                    inv = 1.0 / norm
                    rows.extend([r] * len(row_cols))
                    cols.extend(row_cols)
                    data.extend(v * inv for v in row_vals)

        mat = scipy.sparse.csr_matrix(
            (np.asarray(data, dtype=np.float32), (rows, cols)),
            shape=(n, len(vocab)),
            dtype=np.float32,
        )
        return mat, vocab, idf

    def theme_lexical_similarity(self, query: str) -> np.ndarray:
        """Return (N,) float32 cosine TF-IDF similarity for `query` (unigrams + adjacent bigrams)."""
        n = self.df.height
        mat, vocab, idf = self._theme_tfidf
        if n == 0 or not vocab:
            return np.zeros(n, dtype=np.float32)
        toks = _tokenize_theme(query)
        if not toks:
            return np.zeros(n, dtype=np.float32)

        q_tf: Counter[str] = Counter(toks)
        for a, b in zip(toks, toks[1:]):
            q_tf[f"{a} {b}"] += 2

        q_cols: list[int] = []
        q_vals: list[float] = []
        for term, count in q_tf.items():
            col = vocab.get(term)
            if col is not None and count > 0:
                q_cols.append(col)
                q_vals.append((1.0 + math.log(count)) * float(idf[col]))
        if not q_vals:
            return np.zeros(n, dtype=np.float32)

        q_vec = scipy.sparse.csr_matrix(
            (np.asarray(q_vals, dtype=np.float32), ([0] * len(q_cols), q_cols)),
            shape=(1, len(vocab)),
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(q_vec.data))
        if norm <= 0:
            return np.zeros(n, dtype=np.float32)
        q_vec.data /= norm
        return (mat @ q_vec.T).toarray().ravel().astype(np.float32)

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


def _load_genome_theme(
    data_dir: Path,
    idx: dict[str, int],
) -> tuple[tuple[str, ...], np.ndarray | None, np.ndarray | None]:
    """Load curated Genome tags and separately standardized (real vs imputed) float16 matrix."""
    genome_path = data_dir / "genome_full.npz"
    if not genome_path.exists():
        return (), None, None

    curated_path = Path(__file__).resolve().parents[2] / "data" / "curated" / "genome_theme_tags.json"
    curated_set: set[str] | None = None
    if curated_path.exists():
        curated_set = set(json.loads(curated_path.read_text("utf-8"))["tags"])

    with np.load(genome_path, allow_pickle=False) as g:
        raw_tags = [str(t) for t in g["tags"].tolist()]
        keep_idx = [i for i, t in enumerate(raw_tags) if curated_set is None or t in curated_set]
        if not keep_idx:
            return (), None, None
        vals_raw = g["values"][:, keep_idx].astype(np.float32)
        g_tconsts = [str(t) for t in g["tconst"].tolist()]
        has_real_raw = np.asarray(g["has_real"], dtype=bool)

    n = len(idx)
    vals = np.zeros((n, len(keep_idx)), dtype=np.float32)
    has_real = np.zeros(n, dtype=bool)
    loaded = np.zeros(n, dtype=bool)
    if len(g_tconsts) == n and all(idx.get(t) == i for i, t in enumerate(g_tconsts)):
        vals[:] = vals_raw
        has_real[:] = has_real_raw
        loaded[:] = True
    else:
        pairs = [(i, idx[t]) for i, t in enumerate(g_tconsts) if t in idx]
        if not pairs:
            return (), None, None
        src_rows, dst_rows = zip(*pairs)
        dst_list = list(dst_rows)
        vals[dst_list] = vals_raw[list(src_rows)]
        has_real[dst_list] = has_real_raw[list(src_rows)]
        loaded[dst_list] = True

    z = np.zeros_like(vals, dtype=np.float32)
    real_grp = loaded & has_real
    imp_grp = loaded & ~has_real
    groups = (real_grp, imp_grp) if real_grp.sum() >= 2 and imp_grp.sum() >= 2 else (loaded,)
    for grp in groups:
        if not grp.any():
            continue
        sub = vals[grp]
        mean = sub.mean(axis=0, keepdims=True)
        std = np.maximum(sub.std(axis=0, keepdims=True), 1e-6)
        z[grp] = np.clip((sub - mean) / std, -8.0, 8.0)

    return tuple(raw_tags[i] for i in keep_idx), z.astype(np.float16), has_real & loaded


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
        data_dir=data_dir,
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
    if (path := data_dir / "cast_top.parquet").exists():
        cat.cast_top = pl.read_parquet(path)
    cat.genome_tags, cat.genome_z, cat.genome_real = _load_genome_theme(data_dir, idx)
    return cat
