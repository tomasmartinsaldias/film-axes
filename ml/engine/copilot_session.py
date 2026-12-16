"""Title resolution and session vector (doc 5 §5.2)."""

import difflib
import math
import re
import unicodedata

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from contracts.schemas import UserVector, Vec7
from ml.engine.catalog import Catalog

_YEAR_SUFFIX = re.compile(r"\s*\((\d{4})\)\s*$")
_SEMANTIC_ALIAS = "Por similitud"
_SEARCH_STOPWORDS = frozenset({
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en", "y", "a", "al",
    "the", "an", "of", "and", "in", "to",
})
_NUMERAL_EQUIV: dict[str, tuple[str, ...]] = {
    "1": ("1", "i"),
    "i": ("i", "1"),
    "2": ("2", "ii"),
    "ii": ("ii", "2"),
    "3": ("3", "iii"),
    "iii": ("iii", "3"),
    "4": ("4", "iv"),
    "iv": ("iv", "4"),
    "5": ("5", "v"),
    "v": ("v", "5"),
}


def normalize_title(title: str) -> str:
    """Lowercase, no accents, no punctuation. title_lookup must be built with this same rule."""
    text = unicodedata.normalize("NFKD", title.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"['\u2019]", "", text)
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def resolve_titles(titles: list[str], cat: Catalog) -> list[str]:
    votes = dict(zip(cat.df["tconst"], cat.df["num_votes"]))
    resolved = []
    for title in titles:
        year = _YEAR_SUFFIX.search(title)
        matches = cat.lookup.filter(pl.col("title_norm") == normalize_title(_YEAR_SUFFIX.sub("", title)))
        if year:
            wanted = int(year.group(1))
            exact = matches.filter(pl.col("year") == wanted)
            matches = exact if exact.height else matches.filter((pl.col("year") - wanted).abs() <= 1)
        candidates = [t for t in matches["tconst"] if t in votes]
        if candidates:
            resolved.append(max(candidates, key=votes.__getitem__))
    return list(dict.fromkeys(resolved))


_SOURCE_RANK = {"primary": 2, "original": 1, "aka": 0}


def _get_search_index(cat: Catalog) -> dict:
    cached = getattr(cat, "_search_index", None)
    n = cat.df.height
    if cached is not None and cached["n"] == n:
        return cached
    tconsts_col = cat.df["tconst"].to_list()
    titles_col = cat.df["title"].to_list()
    votes_col = cat.df["num_votes"].to_list()
    orig_col = (
        cat.df["original_title"].to_list()
        if "original_title" in cat.df.columns
        else [None] * len(tconsts_col)
    )
    votes = dict(zip(tconsts_col, votes_col))
    primary_norm = {tc: normalize_title(str(t)) for tc, t in zip(tconsts_col, titles_col)}
    orig_norm = [normalize_title(str(orig)) if orig else "" for orig in orig_col]
    cached = {
        "n": n,
        "tconsts_col": tconsts_col,
        "votes": votes,
        "primary_norm": primary_norm,
        "orig_norm": orig_norm,
    }
    setattr(cat, "_search_index", cached)
    return cached


def _significant_tokens(norm_query: str) -> list[tuple[str, ...]]:
    """Split normalized query into non-stopword tokens, expanding numerals (2 <-> ii)."""
    raw = norm_query.split()
    kept = [tok for tok in raw if tok not in _SEARCH_STOPWORDS and (len(tok) >= 2 or tok.isdigit() or tok in _NUMERAL_EQUIV)]
    if not kept:
        kept = [tok for tok in raw if len(tok) >= 2 or tok in _NUMERAL_EQUIV]
    return [_NUMERAL_EQUIV.get(tok, (tok,)) for tok in kept]


def _encode_search_query(text: str) -> np.ndarray:
    """Lazy wrapper around ONNX MiniLM encoder for semantic title/theme search fallback."""
    from ml.engine.text_encoder_onnx import encode_texts

    return encode_texts([text])[0]


def _get_fuzzy_index(cat: Catalog) -> dict:
    cached = getattr(cat, "_fuzzy_search_index", None)
    n = cat.df.height
    lookup_n = cat.lookup.height
    if cached is not None and cached["n"] == n and cached["lookup_n"] == lookup_n:
        return cached

    sidx = _get_search_index(cat)
    tconsts_col = sidx["tconsts_col"]
    votes = sidx["votes"]
    primary_norm = sidx["primary_norm"]
    orig_norm = sidx["orig_norm"]

    min_aka_votes = 0 if n <= 500 else 5_000
    norms: list[str] = []
    tcs: list[str] = []
    sources: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for tc, norm_orig in zip(tconsts_col, orig_norm):
        pn = primary_norm[tc]
        if len(pn) >= 2 and (tc, pn) not in seen_pairs:
            seen_pairs.add((tc, pn))
            norms.append(pn)
            tcs.append(tc)
            sources.append("primary")
        if norm_orig and len(norm_orig) >= 2 and (tc, norm_orig) not in seen_pairs:
            seen_pairs.add((tc, norm_orig))
            norms.append(norm_orig)
            tcs.append(tc)
            sources.append("original")

    if lookup_n:
        filtered = cat.lookup if min_aka_votes == 0 else cat.lookup.filter(
            pl.col("tconst").is_in([tc for tc, v in votes.items() if v >= min_aka_votes])
        )
        for row in filtered.iter_rows(named=True):
            tc = str(row["tconst"])
            if tc not in cat.idx:
                continue
            norm = str(row["title_norm"])
            if len(norm) < 2 or (tc, norm) in seen_pairs:
                continue
            seen_pairs.add((tc, norm))
            norms.append(norm)
            tcs.append(tc)
            sources.append(str(row.get("source") or "aka"))

    vocab: dict[str, int] = {}
    indptr = [0]
    indices: list[int] = []
    for text in norms:
        padded = f" {text} "
        for gram in {padded[i : i + 3] for i in range(len(padded) - 2)}:
            idx = vocab.get(gram)
            if idx is None:
                idx = len(vocab)
                vocab[gram] = idx
            indices.append(idx)
        indptr.append(len(indices))

    if indices and vocab:
        data = np.ones(len(indices), dtype=np.float32)
        mat = csr_matrix(
            (data, np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)),
            shape=(len(norms), len(vocab)),
        )
        row_norms = np.sqrt(np.asarray(mat.sum(axis=1)).ravel()).astype(np.float32)
        row_norms[row_norms == 0] = 1.0
    else:
        mat = csr_matrix((len(norms), 0), dtype=np.float32)
        row_norms = np.ones(len(norms), dtype=np.float32)

    cached = {
        "n": n,
        "lookup_n": lookup_n,
        "mat": mat,
        "row_norms": row_norms,
        "vocab": vocab,
        "norms": norms,
        "tcs": tcs,
        "sources": sources,
    }
    setattr(cat, "_fuzzy_search_index", cached)
    return cached


def search_titles(
    query: str,
    cat: Catalog,
    limit: int = 8,
    *,
    allow_fuzzy: bool = True,
    allow_semantic: bool = True,
) -> list[tuple[str, str | None]]:
    """Search catalog titles across primary, original, Spanish/AKA variants, fuzzy typos, and semantic similarity."""
    q = normalize_title(query)
    if len(q) < 2 or limit <= 0:
        return []

    sidx = _get_search_index(cat)
    tconsts_col = sidx["tconsts_col"]
    votes = sidx["votes"]
    primary_norm = sidx["primary_norm"]
    orig_norm = sidx["orig_norm"]

    # (tier, tie_score, num_votes, source_rank, title_norm)
    # Tiers: 4..6 = lexical exact/prefix/substring/tokens, 2..3 = fuzzy char-3gram, 1 = semantic MiniLM
    best: dict[str, tuple[int, float, int, int, str]] = {}

    def _consider(tc: str, norm: str, source: str, tier: int, tie_score: float = 1.0) -> None:
        if tc not in cat.idx:
            return
        cand = (tier, tie_score, int(votes.get(tc, 0)), _SOURCE_RANK.get(source, 0), norm)
        prev = best.get(tc)
        if prev is None or cand[:4] > prev[:4]:
            best[tc] = cand

    def _score_norm(norm: str) -> int:
        if norm == q:
            return 6
        if norm.startswith(q) or f" {q}" in norm:
            return 5
        if q in norm:
            return 4
        return 0

    sig_tokens = _significant_tokens(q)

    def _matches_sig_tokens(norm: str) -> bool:
        if not sig_tokens:
            return False
        words = norm.split()
        word_set = set(words)
        for alts in sig_tokens:
            if not any(
                (alt in word_set) or (len(alt) >= 3 and alt in norm)
                for alt in alts
            ):
                return False
        return True

    if cat.lookup.height:
        substr_matches = cat.lookup.filter(pl.col("title_norm").str.contains(q, literal=True))
        for row in substr_matches.iter_rows(named=True):
            norm = str(row["title_norm"])
            _consider(str(row["tconst"]), norm, str(row.get("source") or "aka"), _score_norm(norm))

        if len(best) < limit and len(sig_tokens) >= 2:
            token_expr = pl.all_horizontal([
                pl.any_horizontal([
                    pl.col("title_norm").str.contains(alt, literal=True)
                    for alt in alts
                ])
                for alts in sig_tokens
            ])
            token_matches = cat.lookup.filter(token_expr).head(1000)
            for row in token_matches.iter_rows(named=True):
                norm = str(row["title_norm"])
                if _matches_sig_tokens(norm):
                    _consider(str(row["tconst"]), norm, str(row.get("source") or "aka"), 4)

    if cat.lookup.height == 0 or len(best) < limit:
        for tc, norm_orig in zip(tconsts_col, orig_norm):
            norm_title = primary_norm[tc]
            if q in norm_title or (len(sig_tokens) >= 2 and _matches_sig_tokens(norm_title)):
                _consider(tc, norm_title, "primary", max(4, _score_norm(norm_title)))
            if norm_orig and (q in norm_orig or (len(sig_tokens) >= 2 and _matches_sig_tokens(norm_orig))):
                _consider(tc, norm_orig, "original", max(4, _score_norm(norm_orig)))

    # Layer 2: Fuzzy character 3-gram + SequenceMatcher for typos and close translated titles
    if allow_fuzzy and len(best) < limit and len(q) >= 3:
        fidx = _get_fuzzy_index(cat)
        vocab = fidx["vocab"]
        mat = fidx["mat"]
        if mat.shape[0] > 0 and vocab:
            padded_q = f" {q} "
            q_grams = {padded_q[i : i + 3] for i in range(len(padded_q) - 2)}
            q_idx = [vocab[g] for g in q_grams if g in vocab]
            if q_idx:
                q_vec = np.zeros(len(vocab), dtype=np.float32)
                q_vec[q_idx] = 1.0
                cos_scores = mat.dot(q_vec) / (fidx["row_norms"] * np.sqrt(len(q_grams)))
                top_k = min(80, len(cos_scores))
                top_rows = np.argpartition(-cos_scores, top_k - 1)[:top_k]
                norms_arr = fidx["norms"]
                tcs_arr = fidx["tcs"]
                sources_arr = fidx["sources"]
                for r in top_rows:
                    cos = float(cos_scores[r])
                    if cos < 0.35:
                        continue
                    cand_norm = norms_arr[r]
                    ratio = difflib.SequenceMatcher(None, q, cand_norm).ratio()
                    if ratio < 0.65:
                        continue
                    if len(sig_tokens) >= 2 and ratio < 0.80:
                        cand_words = cand_norm.split()
                        covered = sum(
                            1
                            for alts in sig_tokens
                            if any(
                                (alt in cand_norm)
                                or any(difflib.SequenceMatcher(None, alt, w).ratio() >= 0.72 for w in cand_words)
                                for alt in alts
                            )
                        )
                        if covered < len(sig_tokens):
                            continue
                    tc = tcs_arr[r]
                    if tc in best and best[tc][0] >= 4:
                        continue
                    pop_bonus = 0.04 * math.log10(max(int(votes.get(tc, 1)), 10))
                    combined = round(0.55 * ratio + 0.45 * cos + pop_bonus, 4)
                    tier = 3 if ratio >= 0.85 else 2
                    _consider(tc, cand_norm, sources_arr[r], tier, combined)

    # Layer 3: Multilingual MiniLM semantic similarity fallback (e.g. Spanish theme/plot descriptions)
    if (
        allow_semantic
        and len(best) < min(limit, 3)
        and len(q) >= 4
        and cat.D.shape[0] == len(tconsts_col)
        and cat.D.any()
    ):
        try:
            q_emb = _encode_search_query(query.strip()).astype(np.float32)
            n_rows = cat.D.shape[0]
            sims = np.empty(n_rows, dtype=np.float32)
            for start in range(0, n_rows, 4096):
                end = min(start + 4096, n_rows)
                sims[start:end] = cat.D[start:end].astype(np.float32) @ q_emb
            votes_arr = cat.df["num_votes"].to_numpy()
            min_sem_votes = 0 if cat.df.height <= 500 else 5000
            valid = (votes_arr >= min_sem_votes) & (sims >= 0.40)
            if valid.any():
                pop = 0.03 * np.log10(np.maximum(votes_arr, 10))
                sem_score = np.where(valid, sims + pop, -1e9)
                n_sem = min(limit, int(valid.sum()))
                top_idx = np.argpartition(-sem_score, n_sem - 1)[:n_sem]
                top_idx = top_idx[np.argsort(-sem_score[top_idx])]
                for i in top_idx:
                    tc = tconsts_col[int(i)]
                    if tc in best:
                        continue
                    _consider(tc, _SEMANTIC_ALIAS, "aka", 1, float(sem_score[int(i)]))
        except Exception:
            pass

    ranked = sorted(best.items(), key=lambda kv: kv[1][:4], reverse=True)[:limit]
    out: list[tuple[str, str | None]] = []
    for tc, (_tier, _tie, _v, _sr, matched_norm) in ranked:
        alias = matched_norm if matched_norm != primary_norm.get(tc) else None
        out.append((tc, alias))
    return out


COPILOT_DELTA_OVERRIDE = 0.25


def session_vector(user: UserVector, delta: Vec7, ref_tconsts: list[str], cat: Catalog) -> Vec7:
    rows = [cat.idx[t] for t in ref_tconsts if t in cat.idx]
    base = cat.M[rows].mean(axis=0) if rows else np.array(user.u)
    return np.clip(base + np.array(delta), -1, 1).tolist()


def copilot_session_user(
    user: UserVector,
    delta: Vec7,
    ref_tconsts: list[str],
    cat: Catalog,
) -> UserVector:
    """Build the transient UserVector for a copilot turn without leaking old SVD/history when overridden."""
    u_session = session_vector(user, delta, ref_tconsts, cat)
    seen = list(dict.fromkeys(list(user.seen) + ref_tconsts))
    strong_delta = max((abs(float(x)) for x in delta), default=0.0) >= COPILOT_DELTA_OVERRIDE

    if ref_tconsts and strong_delta:
        return user.model_copy(
            update={
                "u": u_session,
                "source": "coldstart",
                "ratings": {},
                "anchors_pool": list(ref_tconsts),
                "seen": seen,
            }
        )
    if ref_tconsts:
        return user.model_copy(
            update={
                "u": u_session,
                "ratings": {t: 5.0 for t in ref_tconsts},
                "anchors_pool": list(ref_tconsts),
                "seen": seen,
            }
        )
    if strong_delta:
        return user.model_copy(
            update={
                "u": u_session,
                "source": "coldstart",
                "ratings": {},
                "seen": seen,
            }
        )
    return user.model_copy(update={"u": u_session, "seen": seen})
