"""Multi-layer user taste profile (axes, genome motifs, SVD64 collaborative, context)."""

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contracts.schemas import HistoryItem, UserVector
from ml.engine.catalog import Catalog
from ml.engine.hybrid_scorer import svd_user_vector
from ml.engine.letterboxd_parser import _recency_weights, _residuals, contrast_share, user_from_history
from ml.engine.text_encoder_onnx import encode_texts

MIN_OOF_PEARSON_SHORT = 0.45
MAX_IMDB_R2 = 0.25
TOP_LANGUAGES = 15
SYNONYM_CORR_THRESHOLD = 0.80
SYNONYM_NAME_SIM_THRESHOLD = 0.80
VISIBLE_JUDGMENT_R2 = 0.10
_JUDGMENT_TAG_RE = re.compile(r"\b(bad|not as good|sequels?)\b", re.IGNORECASE)

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenomeBank:
    """Curated Genome tag matrix aligned to Catalog rows, residualized against imdb_z and standardized per regime."""

    tags: tuple[str, ...]
    Z: np.ndarray  # (N_cat, T) float32
    pop_mean: np.ndarray  # (T,) float32
    r2_imdb: np.ndarray  # (T,) float32
    synonym_adj: np.ndarray | None = None  # (T, T) bool
    discarded_by_corr: tuple[tuple[str, float, float], ...] = ()  # (tag, corr_imdb_z, oof_pearson_short)


@dataclass(frozen=True)
class ContextIndex:
    """Precomputed binary indicator matrix for decades, top original languages, and genres."""

    labels: tuple[str, ...]
    C: np.ndarray  # (N_cat, D_ctx) float32
    pop_mean: np.ndarray  # (D_ctx,) float32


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


def _population_weights(cat: Catalog) -> np.ndarray:
    votes = np.maximum(cat.df["num_votes"].to_numpy().astype(np.float64), 0.0)
    total = float(votes.sum())
    if total > 0:
        return votes / total
    return np.full(cat.df.height, 1.0 / max(cat.df.height, 1), dtype=np.float64)


def _build_synonym_adj(tags: tuple[str, ...], Z: np.ndarray) -> np.ndarray:
    n_tags = len(tags)
    if n_tags == 0:
        return np.zeros((0, 0), dtype=bool)

    z64 = Z.astype(np.float64)
    z_c = z64 - z64.mean(axis=0, keepdims=True)
    z_n = np.linalg.norm(z_c, axis=0, keepdims=True)
    denom = z_n.T @ z_n
    prof_corr = np.where(denom > 0, (z_c.T @ z_c) / np.where(denom > 0, denom, 1.0), 0.0)
    adj = prof_corr >= SYNONYM_CORR_THRESHOLD

    try:
        emb = encode_texts(list(tags))
        if emb.shape[0] == n_tags:
            adj = adj | ((emb @ emb.T) >= SYNONYM_NAME_SIM_THRESHOLD)
    except Exception:
        _log.debug("text encoder unavailable for tag synonym grouping; using profile correlation only", exc_info=True)

    np.fill_diagonal(adj, True)
    return adj


def load_genome_bank(
    data_dir: Path | None,
    cat: Catalog,
    *,
    min_oof_short: float = MIN_OOF_PEARSON_SHORT,
    max_imdb_r2: float = MAX_IMDB_R2,
) -> GenomeBank | None:
    """Load curated columns from genome_full.npz, residualize vs imdb_z, and standardize per real/imputed regime."""
    if data_dir is None:
        return None
    path = Path(data_dir) / "genome_full.npz"
    if not path.exists():
        return None

    with np.load(path, allow_pickle=False) as data:
        oof_short = np.asarray(data["oof_pearson_short"], dtype=np.float32)
        keep_oof = oof_short >= min_oof_short
        if not keep_oof.any():
            return GenomeBank(
                tags=(),
                Z=np.empty((cat.df.height, 0), dtype=np.float32),
                pop_mean=np.empty(0, dtype=np.float32),
                r2_imdb=np.empty(0, dtype=np.float32),
                synonym_adj=np.zeros((0, 0), dtype=bool),
            )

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
    iz_var = float(iz_c @ iz_c)
    iz_norm = float(np.sqrt(iz_var))
    v64 = vals.astype(np.float64)
    v_c = v64 - v64.mean(axis=0, keepdims=True)
    v_norm = np.linalg.norm(v_c, axis=0)
    corrs = np.where((v_norm > 0) & (iz_norm > 0), (iz_c @ v_c) / np.where(v_norm > 0, iz_norm * v_norm, 1.0), 0.0)
    r2 = corrs ** 2

    keep_r2 = r2 < max_imdb_r2
    disc_idx = np.where(~keep_r2)[0]
    disc_order = disc_idx[np.argsort(-r2[disc_idx])]
    discarded = tuple(
        (str(tags_oof[i]), float(corrs[i]), float(oof_kept[i]))
        for i in disc_order
    )

    vals_kept = v64[:, keep_r2].copy()
    kept_tags = tuple(str(t) for t in tags_oof[keep_r2])
    kept_r2 = r2[keep_r2].astype(np.float32)

    if iz_var > 0 and vals_kept.shape[1] > 0:
        vk_c = vals_kept - vals_kept.mean(axis=0, keepdims=True)
        slopes = (iz_c @ vk_c) / iz_var
        vals_kept = vals_kept - np.outer(iz_c, slopes)

    for mask in (has_real, ~has_real):
        if not mask.any():
            continue
        sub = vals_kept[mask]
        mean = sub.mean(axis=0, keepdims=True)
        std = sub.std(axis=0, keepdims=True)
        vals_kept[mask] = np.where(std > 0, (sub - mean) / np.where(std > 0, std, 1.0), 0.0)

    Z = vals_kept.astype(np.float32, copy=False)
    pop_mean = (_population_weights(cat) @ Z.astype(np.float64)).astype(np.float32)
    synonym_adj = _build_synonym_adj(kept_tags, Z)
    return GenomeBank(
        tags=kept_tags,
        Z=Z,
        pop_mean=pop_mean,
        r2_imdb=kept_r2,
        synonym_adj=synonym_adj,
        discarded_by_corr=discarded,
    )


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

    pop_mean = (_population_weights(cat) @ C.astype(np.float64)).astype(np.float32)
    return ContextIndex(labels=tuple(labels), C=C, pop_mean=pop_mean)


def get_context_index(cat: Catalog) -> ContextIndex:
    """Return cached ContextIndex for `cat`."""
    cached = getattr(cat, "_taste_context_index", None)
    if cached is None:
        cached = build_context_index(cat)
        setattr(cat, "_taste_context_index", cached)
    return cached


def _blended_layer(
    rows_mat: np.ndarray,
    pop_mean: np.ndarray,
    weights: np.ndarray,
    signed: np.ndarray,
    denom: float,
    share: float,
) -> np.ndarray:
    mat = rows_mat.astype(np.float64)
    w_sum = float(weights.sum())
    if w_sum > 0:
        choice = (weights @ mat) / (w_sum + 1e-9) - pop_mean.astype(np.float64)
    else:
        choice = np.zeros(mat.shape[1], dtype=np.float64)
    if denom > 0 and share > 0:
        contrast = (signed @ mat) / (denom + 1e-9)
        out = share * contrast + (1.0 - share) * choice
    else:
        out = choice
    return out.astype(np.float32)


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
    share = contrast_share(signed)

    bank = genome if genome is not None else get_genome_bank(cat)
    if bank is None or len(bank.tags) == 0:
        motifs = np.empty(0, dtype=np.float32)
        motif_tags: tuple[str, ...] = ()
    else:
        motifs = _blended_layer(bank.Z[rows], bank.pop_mean, weights, signed, denom, share)
        motif_tags = bank.tags

    u_svd = svd_user_vector(user, cat)
    collab = u_svd if u_svd is not None else np.zeros(cat.svd.shape[1], dtype=np.float32)

    ctx = get_context_index(cat)
    context = _blended_layer(ctx.C[rows], ctx.pop_mean, weights, signed, denom, share)

    return TasteProfile(
        user=user,
        axes=axes,
        motifs=motifs,
        collab=collab,
        context=context,
        motif_tags=motif_tags,
        context_labels=ctx.labels,
    )


def top_motifs(
    prof: TasteProfile,
    cat: Catalog,
    *,
    genome: GenomeBank | None = None,
    k: int = 8,
) -> list[tuple[str, float]]:
    """Return up to `k` top motif (tag, score) pairs, one per synonym group and excluding high-R² judgment tags."""
    bank = genome if genome is not None else get_genome_bank(cat)
    if bank is None or len(prof.motifs) == 0 or len(bank.tags) == 0:
        return []

    picked: list[int] = []
    for j in np.argsort(-prof.motifs, kind="stable"):
        idx = int(j)
        tag = bank.tags[idx]
        if _JUDGMENT_TAG_RE.search(tag) and float(bank.r2_imdb[idx]) >= VISIBLE_JUDGMENT_R2:
            continue
        if bank.synonym_adj is not None and any(bool(bank.synonym_adj[idx, p]) for p in picked):
            continue
        picked.append(idx)
        if len(picked) >= k:
            break

    return [(bank.tags[idx], float(prof.motifs[idx])) for idx in picked]
