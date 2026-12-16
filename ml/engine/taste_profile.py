"""Multi-layer user taste profile (axes, genome motifs, SVD64 collaborative, context)."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contracts.schemas import HistoryItem, UserVector
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import svd_user_vector
from ml.engine.letterboxd_parser import _recency_weights, _residuals, user_from_history

MIN_OOF_PEARSON_SHORT = 0.45
MAX_IMDB_CORR = 0.30
TOP_LANGUAGES = 15


@dataclass(frozen=True)
class GenomeBank:
    """Curated Genome tag matrix aligned to Catalog rows, standardized per real/imputed regime."""

    tags: tuple[str, ...]
    Z: np.ndarray  # (N_cat, T) float32
    discarded_by_corr: tuple[tuple[str, float, float], ...] = ()  # (tag, corr_imdb_z, oof_pearson_short)


@dataclass(frozen=True)
class ContextIndex:
    """Precomputed binary indicator matrix for decades, top original languages, and genres."""

    labels: tuple[str, ...]
    C: np.ndarray  # (N_cat, D_ctx) float32


@dataclass(frozen=True)
class TasteProfile:
    """Rich user taste representation across 4 layers."""

    user: UserVector
    axes: np.ndarray  # (7,) float32
    motifs: np.ndarray  # (T,) float32, empty if genome_full.npz is absent
    collab: np.ndarray  # (64,) float32
    context: np.ndarray  # (D_ctx,) float32
    motif_tags: tuple[str, ...] = ()
    context_labels: tuple[str, ...] = ()


def load_genome_bank(
    data_dir: Path | None,
    cat: Catalog,
    *,
    min_oof_short: float = MIN_OOF_PEARSON_SHORT,
    max_imdb_corr: float = MAX_IMDB_CORR,
) -> GenomeBank | None:
    """Load only curated columns from genome_full.npz and standardize each tag in real vs imputed rows."""
    if data_dir is None:
        return None
    path = Path(data_dir) / "genome_full.npz"
    if not path.exists():
        return None

    with np.load(path, allow_pickle=False) as data:
        oof_short = np.asarray(data["oof_pearson_short"], dtype=np.float32)
        keep_oof = oof_short >= min_oof_short
        if not keep_oof.any():
            return GenomeBank(tags=(), Z=np.empty((cat.df.height, 0), dtype=np.float32))

        tags_oof = data["tags"][keep_oof]
        oof_kept = oof_short[keep_oof]
        g_tconsts = data["tconst"].tolist()
        raw_has_real = np.asarray(data["has_real"], dtype=bool)
        raw_vals = np.asarray(data["values"][:, keep_oof], dtype=np.float32)

    n_cat = cat.df.height
    cat_tconsts = cat.df["tconst"].to_list()
    if g_tconsts == cat_tconsts:
        vals = raw_vals
        has_real = raw_has_real
    else:
        vals = np.zeros((n_cat, raw_vals.shape[1]), dtype=np.float32)
        has_real = np.zeros(n_cat, dtype=bool)
        pairs = [(i, cat.idx[t]) for i, t in enumerate(g_tconsts) if t in cat.idx]
        if pairs:
            src, dst = zip(*pairs)
            src_arr = np.asarray(src, dtype=int)
            dst_arr = np.asarray(dst, dtype=int)
            vals[dst_arr] = raw_vals[src_arr]
            has_real[dst_arr] = raw_has_real[src_arr]

    imdb_z = cat.df["imdb_z"].to_numpy().astype(np.float64)
    iz_c = imdb_z - imdb_z.mean()
    iz_norm = float(np.linalg.norm(iz_c))
    v64 = vals.astype(np.float64)
    v_c = v64 - v64.mean(axis=0, keepdims=True)
    v_norm = np.linalg.norm(v_c, axis=0)
    corrs = np.where((v_norm > 0) & (iz_norm > 0), (iz_c @ v_c) / np.where(v_norm > 0, iz_norm * v_norm, 1.0), 0.0)

    keep_corr = np.abs(corrs) < max_imdb_corr
    disc_idx = np.where(~keep_corr)[0]
    disc_order = disc_idx[np.argsort(-np.abs(corrs[disc_idx]))]
    discarded = tuple(
        (str(tags_oof[i]), float(corrs[i]), float(oof_kept[i]))
        for i in disc_order
    )

    vals = vals[:, keep_corr].copy()
    kept_tags = tuple(str(t) for t in tags_oof[keep_corr])

    for mask in (has_real, ~has_real):
        if not mask.any():
            continue
        sub = vals[mask]
        mean = sub.mean(axis=0, keepdims=True)
        std = sub.std(axis=0, keepdims=True)
        vals[mask] = np.where(std > 0, (sub - mean) / np.where(std > 0, std, 1.0), 0.0)

    return GenomeBank(tags=kept_tags, Z=vals.astype(np.float32, copy=False), discarded_by_corr=discarded)


def get_genome_bank(cat: Catalog) -> GenomeBank | None:
    """Return cached GenomeBank for `cat`, loading curated columns at most once per Catalog."""
    sentinel = object()
    cached = getattr(cat, "_taste_genome_bank", sentinel)
    if cached is sentinel:
        cached = load_genome_bank(cat.data_dir, cat)
        setattr(cat, "_taste_genome_bank", cached)
    return cached


def build_context_index(cat: Catalog, *, top_languages: int = TOP_LANGUAGES) -> ContextIndex:
    """Precompute decade, top original language, and genre indicator matrix for `cat`."""
    n = cat.df.height
    years = cat.df["year"].to_numpy()
    decades_arr = (years // 10) * 10
    unique_decades = sorted({int(d) for d in decades_arr})

    langs_list = cat.df["original_language"].to_list() if "original_language" in cat.df.columns else [None] * n
    lang_counts = Counter(lang for lang in langs_list if isinstance(lang, str) and lang)
    top_langs = [lang for lang, _ in sorted(lang_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_languages]]
    top_lang_set = set(top_langs)

    genres_col = cat.df["genres"].to_list() if "genres" in cat.df.columns else [[]] * n
    unique_genres = sorted({g for gs in genres_col if gs for g in gs if isinstance(g, str) and g})

    labels: list[str] = (
        [f"decade:{d}" for d in unique_decades]
        + [f"lang:{lang}" for lang in top_langs]
        + ["lang:other"]
        + [f"genre:{g}" for g in unique_genres]
    )
    col_of = {label: idx for idx, label in enumerate(labels)}
    C = np.zeros((n, len(labels)), dtype=np.float32)

    for i in range(n):
        C[i, col_of[f"decade:{int(decades_arr[i])}"]] = 1.0
        lang = langs_list[i]
        lang_key = f"lang:{lang}" if isinstance(lang, str) and lang in top_lang_set else "lang:other"
        C[i, col_of[lang_key]] = 1.0
        gs = genres_col[i]
        if gs:
            for g in gs:
                if isinstance(g, str) and g:
                    C[i, col_of[f"genre:{g}"]] = 1.0

    return ContextIndex(labels=tuple(labels), C=C)


def get_context_index(cat: Catalog) -> ContextIndex:
    """Return cached ContextIndex for `cat`."""
    cached = getattr(cat, "_taste_context_index", None)
    if cached is None:
        cached = build_context_index(cat)
        setattr(cat, "_taste_context_index", cached)
    return cached


def taste_profile(
    items: list[HistoryItem],
    cat: Catalog,
    *,
    genome: GenomeBank | None = None,
) -> TasteProfile:
    """Compute the 4-layer taste profile for a user's history on `cat`."""
    user = user_from_history(items, [], cat)
    axes = np.asarray(user.u, dtype=np.float32)

    known = [h for h in items if h.tconst in cat.idx]
    rows = [cat.idx[h.tconst] for h in known]
    imdb = cat.df["average_rating"].to_numpy()[rows].astype(np.float64)
    weights = _recency_weights(known)
    delta = _residuals(known, imdb)
    signed = delta * weights
    denom = float(np.abs(signed).sum())

    bank = genome if genome is not None else get_genome_bank(cat)
    if bank is None or len(bank.tags) == 0:
        motifs = np.empty(0, dtype=np.float32)
        motif_tags: tuple[str, ...] = ()
    else:
        if denom > 0:
            motifs = ((signed @ bank.Z[rows].astype(np.float64)) / (denom + 1e-9)).astype(np.float32)
        else:
            motifs = np.zeros(len(bank.tags), dtype=np.float32)
        motif_tags = bank.tags

    u_svd = svd_user_vector(user, cat)
    collab = u_svd if u_svd is not None else np.zeros(cat.svd.shape[1], dtype=np.float32)

    ctx = get_context_index(cat)
    if denom > 0:
        context = ((signed @ ctx.C[rows].astype(np.float64)) / (denom + 1e-9)).astype(np.float32)
    else:
        context = np.zeros(len(ctx.labels), dtype=np.float32)

    return TasteProfile(
        user=user,
        axes=axes,
        motifs=motifs,
        collab=collab,
        context=context,
        motif_tags=motif_tags,
        context_labels=ctx.labels,
    )
