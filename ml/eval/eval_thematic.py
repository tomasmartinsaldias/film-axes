"""Pre-registered evaluation of the thematic search (A4).

Per query (ml/eval/thematic_queries.yaml) it measures hits@10 and MRR with: each channel alone, the combination,
the current path (`_hybrid_theme_scores` on the fixed English query) and a placebo (same call, random tags of the
same count, 20 repetitions). The search is programmed against the contract of `ml.engine.thematic.thematic_search`.

Deterministic filters (actor, director, collection, company, year, genre) are applied here to build `candidates`;
a filter whose data is missing (cast_top.parquet, film_extras.parquet) marks the query as skipped.

The real run is refused while the YAML says `status: draft` (pre-registration): Tomas approves the queries first.

Usage:
    python -m ml.eval.eval_thematic --dry-run [--data-dir data/artifacts]
    python -m ml.eval.eval_thematic --data-dir data/artifacts          # only with status: approved
"""

import argparse
import os
from collections.abc import Callable
import json
from pathlib import Path
import unicodedata

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
QUERIES_PATH = Path(__file__).resolve().parent / "thematic_queries.yaml"
CURATED_TAGS = ROOT / "data" / "curated" / "genome_theme_tags.json"
TOP_K = 10
POOL = 50  # depth requested to the search so MRR can look past the top 10
PLACEBO_REPS = 20
FILTER_KEYS = {"actor", "director", "collection", "company", "year_min", "year_max", "genre"}
CHANNEL_ARGS = {
    "plot": ("plot_text",),
    "themes": ("tags", "exclude_tags"),
    "tone": ("tone_text",),
    "audience": ("seed_tconsts",),
}
QUERY_TYPES = {"thematic", "literal", "filter_theme"}
QUERY_KINDS = {"search", "filter_check"}


# ----------------------------------------------------------------------------- metrics

def hits_at_k(ranked: list[str], expected: set[str], k: int = TOP_K) -> int:
    return sum(1 for t in ranked[:k] if t in expected)


def reciprocal_rank(ranked: list[str], expected: set[str]) -> float:
    for i, t in enumerate(ranked, start=1):
        if t in expected:
            return 1.0 / i
    return 0.0


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


# ----------------------------------------------------------------------------- queries

def load_queries(path: Path = QUERIES_PATH) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))


def curated_tags() -> set[str]:
    return set(json.loads(CURATED_TAGS.read_text("utf-8"))["tags"])


def validate_queries(spec: dict, tconsts: set[str], vocabulary: set[str]) -> list[str]:
    """Problems found in the YAML (empty list = valid)."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    for q in spec.get("queries", []):
        qid = q.get("id", "<no id>")
        if qid in seen_ids:
            problems.append(f"{qid}: duplicated id")
        seen_ids.add(qid)
        if q.get("type") not in QUERY_TYPES:
            problems.append(f"{qid}: type must be one of {sorted(QUERY_TYPES)}")
        if not isinstance(q.get("blind"), bool):
            problems.append(f"{qid}: blind must be true or false")
        if q.get("kind") not in QUERY_KINDS:
            problems.append(f"{qid}: kind must be one of {sorted(QUERY_KINDS)}")
        for key in ("text_es", "query_en", "call", "expected"):
            if not q.get(key):
                problems.append(f"{qid}: missing {key}")
        expected = q.get("expected") or []
        if not 5 <= len(expected) <= 10:
            problems.append(f"{qid}: expected has {len(expected)} tconsts (need 5-10)")
        if len(set(expected)) != len(expected):
            problems.append(f"{qid}: duplicated tconsts in expected")
        for t in expected:
            if t not in tconsts:
                problems.append(f"{qid}: expected {t} is not in the catalog")
        call = q.get("call") or {}
        for t in (call.get("tags") or []) + (call.get("exclude_tags") or []):
            if t not in vocabulary:
                problems.append(f"{qid}: tag '{t}' is not in the curated vocabulary")
        for t in call.get("seed_tconsts") or []:
            if t not in tconsts:
                problems.append(f"{qid}: seed {t} is not in the catalog")
            if t in expected:
                problems.append(f"{qid}: seed {t} is also expected")
        if not any(call.get(a) for args in CHANNEL_ARGS.values() for a in args):
            problems.append(f"{qid}: call has no channel input")
        bad = set(q.get("filters") or {}) - FILTER_KEYS
        if bad:
            problems.append(f"{qid}: unknown filters {sorted(bad)}")
    return problems


# ----------------------------------------------------------------------------- filters

def resolve_candidates(cat, data_dir: Path, filters: dict | None) -> tuple[np.ndarray | None, str | None]:
    """Row indices passing every filter (None = no filter) and a skip reason when a filter cannot be computed."""
    if not filters:
        return None, None
    df = cat.df
    mask = np.ones(df.height, dtype=bool)
    for key, value in filters.items():
        if key == "year_min":
            mask &= df["year"].fill_null(-1).to_numpy() >= int(value)
        elif key == "year_max":
            mask &= df["year"].fill_null(99999).to_numpy() <= int(value)
        elif key == "genre":
            want = _fold(str(value))
            mask &= np.array([any(_fold(str(g)) == want for g in (gs or [])) for gs in df["genres"].to_list()],
                             dtype=bool)
        elif key == "director":
            want = _fold(str(value))
            mask &= np.array([any(want in _fold(str(n)) for n in (names or []))
                              for names in df["director_names"].to_list()], dtype=bool)
        elif key == "actor":
            cast = cat.cast_by_tconst
            if not cast:
                return None, "actor filter needs cast_top.parquet (not loaded)"
            want = _fold(str(value))
            hits = {t for t, (names, _) in cast.items() if any(want in _fold(n) for n in names)}
            mask &= np.array([t in hits for t in df["tconst"].to_list()], dtype=bool)
        elif key in ("collection", "company"):
            path = Path(data_dir) / "film_extras.parquet"
            if not path.exists():
                return None, f"{key} filter needs film_extras.parquet (A3 artifact, absent)"
            extras = pl.read_parquet(path)
            want = _fold(str(value))
            if key == "collection":
                keep = {r["tconst"] for r in extras.iter_rows(named=True)
                        if r["collection"] and want in _fold(r["collection"])}
            else:
                keep = {r["tconst"] for r in extras.iter_rows(named=True)
                        if any(want in _fold(c) for c in (r["companies"] or []))}
            mask &= np.array([t in keep for t in df["tconst"].to_list()], dtype=bool)
    rows = np.flatnonzero(mask)
    if rows.size == 0:
        return None, "filters match no film"
    return rows, None


# ----------------------------------------------------------------------------- rankers

def _channel_calls(call: dict) -> dict[str, dict]:
    """Per channel, the sub-call that activates only it (omitted if the query has no input for it)."""
    out = {}
    for channel, args in CHANNEL_ARGS.items():
        sub = {a: call[a] for a in args if call.get(a)}
        if sub and any(call.get(a) for a in args[:1]):
            out[channel] = sub
    return out


class ChannelOffError(RuntimeError):
    """A query asks for a channel that the search left off (missing artifact or data-dir not wired)."""


def _ranked(search: Callable, cat, ix, candidates, call: dict, exclude: set[str], used: list | None = None) -> list[str]:
    res = search(cat, ix, candidates=candidates, limit=POOL, **call)
    if used is not None:
        used[:] = res.get("channels_used") or []
    return [r["tconst"] for r in res["results"] if r["tconst"] not in exclude]


def check_channels(qid: str, call: dict, used: list[str]) -> None:
    """Abort when a requested plot/tone channel did not run (it would otherwise be silently off)."""
    for arg, channel in (("plot_text", "plot"), ("tone_text", "tone")):
        if call.get(arg) and channel not in used:
            raise ChannelOffError(f"{qid}: {arg} was given but channel '{channel}' is off (channels_used={used}); "
                                  "check --data-dir artifacts (plot_minilm / rt_minilm_agg) and the encoder")


def current_path_ranking(cat, candidates, query_en: str, scores_fn: Callable) -> list[str]:
    """Replicates the `relevance` sort of backend.copilot_tools.search_catalog with theme_query."""
    df = cat.df
    rows = np.arange(df.height) if candidates is None else np.asarray(candidates)
    theme = np.asarray(scores_fn(cat, query_en))[rows]
    votes = np.log1p(np.maximum(0, df["num_votes"].to_numpy()[rows].astype(np.float32)))
    rating = df["average_rating"].to_numpy()[rows]
    keep = theme > 0.05
    if int(keep.sum()) >= 3:
        rows, theme, votes, rating = rows[keep], theme[keep], votes[keep], rating[keep]
    order = np.argsort(-(theme * 3.0 + votes * 0.08 + rating * 0.05), kind="stable")
    tconsts = df["tconst"].to_numpy()
    return [str(t) for t in tconsts[rows[order]][:POOL]]


def _metrics(ranked: list[str], expected: set[str]) -> dict:
    return {"hits": hits_at_k(ranked, expected), "mrr": reciprocal_rank(ranked, expected), "top10": ranked[:TOP_K]}


def evaluate_query(q: dict, cat, ix, data_dir: Path, search: Callable, vocabulary: list[str],
                   scores_fn: Callable | None, seed: int = 0, reps: int = PLACEBO_REPS,
                   other_plots: list[str] | None = None, seed_pool: list[str] | None = None) -> dict:
    expected = set(q["expected"])
    call = dict(q["call"])
    exclude = set(call.get("seed_tconsts") or [])
    expected -= exclude
    out = {"id": q["id"], "type": q["type"], "blind": q.get("blind"), "kind": q.get("kind"), "text_es": q["text_es"], "n_expected": len(expected)}
    candidates, reason = resolve_candidates(cat, data_dir, q.get("filters"))
    if reason:
        return {**out, "status": "skipped", "reason": reason}
    out["status"] = "ok"
    out["n_candidates"] = None if candidates is None else int(len(candidates))
    if candidates is not None:
        cand_set = set(candidates.tolist())
        out["expected_in_candidates"] = int(sum(1 for t in expected if cat.idx.get(t) in cand_set))

    out["channels"] = {c: _metrics(_ranked(search, cat, ix, candidates, sub, exclude), expected)
                       for c, sub in _channel_calls(call).items()}
    used: list[str] = []
    out["combined"] = _metrics(_ranked(search, cat, ix, candidates, call, exclude, used), expected)
    check_channels(q["id"], call, used)
    out["channels_used"] = list(used)
    out["current_path"] = (_metrics(current_path_ranking(cat, candidates, q["query_en"], scores_fn), expected)
                           if scores_fn is not None else None)

    n_tags = len(call.get("tags") or [])
    rng = np.random.default_rng(seed)
    fakes: list[dict] = []
    if n_tags and vocabulary:
        fakes = [{**call, "tags": [vocabulary[i] for i in rng.choice(len(vocabulary), n_tags, replace=False)]}
                 for _ in range(reps)]
        out["placebo_kind"] = "random tags"
    elif call.get("plot_text") and not call.get("tags") and other_plots:
        pool = [t for t in other_plots if t != call["plot_text"]]
        fakes = [{**call, "plot_text": pool[int(rng.integers(len(pool)))]} for _ in range(reps)] if pool else []
        out["placebo_kind"] = "plot_text of another query"
    elif call.get("seed_tconsts") and seed_pool:
        pool = [t for t in seed_pool if t not in exclude]
        fakes = [{**call, "seed_tconsts": [pool[int(rng.integers(len(pool)))]]} for _ in range(reps)] if pool else []
        out["placebo_kind"] = "random seed (>=20k votes)"
    if fakes:
        hits, mrrs = [], []
        for fake in fakes:
            ranked = _ranked(search, cat, ix, candidates, fake, set(fake.get("seed_tconsts") or []))
            hits.append(hits_at_k(ranked, expected))
            mrrs.append(reciprocal_rank(ranked, expected))
        out["placebo"] = {"hits": float(np.mean(hits)), "mrr": float(np.mean(mrrs)), "reps": len(fakes)}
    else:
        out["placebo"] = None
    return out


# ----------------------------------------------------------------------------- report

def _cell(m: dict | None, key: str = "hits") -> str:
    if not m:
        return "-"
    return f"{m[key]:.1f}" if isinstance(m[key], float) and key == "hits" else (
        f"{m[key]:.2f}" if key == "mrr" else str(m[key]))


def _table(rows: list[dict]) -> list[str]:
    lines = ["| id | tipo | esp. | plot | themes | tone | audience | combinado | camino actual | placebo |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def both(m):
        return f"{_cell(m)} / {_cell(m, 'mrr')}" if m else "-"
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['id']} | {r['type']} | {r['n_expected']} | skipped: {r['reason']} |||||||")
            continue
        ch = r["channels"]
        lines.append(" | ".join([f"| {r['id']}", r["type"], str(r["n_expected"]),
                                 *[both(ch.get(c)) for c in CHANNEL_ARGS], both(r["combined"]),
                                 both(r["current_path"]), both(r["placebo"]) + " |"]))
    ok = [r for r in rows if r["status"] == "ok"]
    if ok:
        def mean(key, sub):
            vals = [r[key][sub] for r in ok if r[key]]
            return f"{np.mean(vals):.2f}" if vals else "-"
        lines.append(f"| **promedio** | | | | | | | {mean('combined', 'hits')} / {mean('combined', 'mrr')} | "
                     f"{mean('current_path', 'hits')} / {mean('current_path', 'mrr')} | "
                     f"{mean('placebo', 'hits')} / {mean('placebo', 'mrr')} |")
    return lines


def split_results(results: list[dict]) -> dict[str, list[dict]]:
    return {
        "blind": [r for r in results if r.get("kind") != "filter_check" and r.get("blind")],
        "non_blind": [r for r in results if r.get("kind") != "filter_check" and not r.get("blind")],
        "filter_check": [r for r in results if r.get("kind") == "filter_check"],
    }


def render_markdown(results: list[dict], status: str, meta: dict | None = None) -> str:
    lines = [f"# Evaluacion del buscador tematico (queries status: {status})", "",
             f"Celdas: hits en el top {TOP_K} / MRR (primeros {POOL}). Placebo = tags al azar (promedio).", ""]
    if meta:
        lines += [f"Fuente de trama: `{meta['plot_source']}`; canal de resenas: {'si' if meta['review_channel'] else 'no'}; "
                  f"canales usados: {', '.join(meta['channels_used'])}; DATA_DIR: `{meta['data_dir']}`.", ""]
    titles = {"blind": "Busqueda, consultas ciegas", "non_blind": "Busqueda, no ciegas (contaminadas por pruebas previas)",
              "filter_check": "Verificacion de filtros (filter_check)"}
    for key, rows in split_results(results).items():
        lines += [f"## {titles[key]}", "", *(_table(rows) if rows else ["(sin consultas)"]), ""]
    skipped = [r for r in results if r["status"] != "ok"]
    if skipped:
        lines.append(f"Omitidas: {', '.join(r['id'] for r in skipped)}.")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- main

def dry_run(data_dir: Path, queries_path: Path) -> int:
    spec = load_queries(queries_path)
    cat_path = data_dir / "catalog_7axes.parquet"
    tconsts = set(pl.read_parquet(cat_path, columns=["tconst"])["tconst"].to_list())
    problems = validate_queries(spec, tconsts, curated_tags())
    print(f"queries: {len(spec['queries'])}, status: {spec.get('status')}")
    for q in spec["queries"]:
        f = q.get("filters") or {}
        avail = []
        for key in f:
            if key == "actor":
                avail.append("actor: " + ("ok" if (data_dir / "cast_top.parquet").exists() else "cast_top.parquet missing -> would skip"))
            elif key in ("collection", "company"):
                avail.append(f"{key}: " + ("ok" if (data_dir / "film_extras.parquet").exists() else "film_extras.parquet missing -> would skip"))
        print(f"  {q['id']:<32} {q['type']:<13} expected={len(q['expected'])} {'; '.join(avail)}")
    for p in problems:
        print("PROBLEM:", p)
    print("dry-run OK" if not problems else f"dry-run FAILED ({len(problems)} problems)")
    return 0 if not problems else 1


def run(data_dir: Path, queries_path: Path, out_dir: Path, force_draft: bool) -> int:
    # the ONNX encoder reads DATA_DIR at first use: set it before importing anything that may call it
    os.environ["DATA_DIR"] = str(data_dir)
    spec = load_queries(queries_path)
    if spec.get("status") != "approved" and not force_draft:
        print(f"Refusing to run: queries status is '{spec.get('status')}' (pre-registration needs 'approved').")
        return 2
    from backend.copilot_tools import _hybrid_theme_scores
    from ml.engine.catalog import load_catalog
    from ml.engine.thematic import build_thematic_index, tag_vocabulary, thematic_search

    cat = load_catalog(data_dir)
    ix = build_thematic_index(cat, data_dir)
    vocabulary = tag_vocabulary(ix)
    other_plots = [q["call"]["plot_text"] for q in spec["queries"] if q["call"].get("plot_text")]
    seed_pool = cat.df.filter(pl.col("num_votes") >= 20_000)["tconst"].to_list()
    try:
        results = [evaluate_query(q, cat, ix, data_dir, thematic_search, vocabulary, _hybrid_theme_scores,
                                  other_plots=other_plots, seed_pool=seed_pool) for q in spec["queries"]]
    except ChannelOffError as exc:
        print(f"ABORT: {exc}")
        return 3
    meta = {"data_dir": str(data_dir), "plot_source": ix.plot_source, "review_channel": ix.R is not None,
            "channels_used": sorted({c for r in results for c in r.get("channels_used", [])})}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_thematic.json").write_text(
        json.dumps({"status": spec.get("status"), "meta": meta, "results": results}, indent=2, ensure_ascii=False), "utf-8")
    (out_dir / "eval_thematic.md").write_text(render_markdown(results, str(spec.get("status")), meta), "utf-8")
    print(f"wrote {out_dir / 'eval_thematic.md'}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--dry-run", action="store_true", help="validate the YAML against the catalog and exit")
    parser.add_argument("--force-draft", action="store_true", help="run even with status: draft (not for reporting)")
    args = parser.parse_args()
    if args.dry_run:
        raise SystemExit(dry_run(args.data_dir, args.queries))
    raise SystemExit(run(args.data_dir, args.queries, args.out_dir, args.force_draft))


if __name__ == "__main__":
    main()
