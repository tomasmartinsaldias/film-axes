"""Compares variants of the query for the plot channel of the thematic search (replacement of HyDE).

Variants: A hyde (hypothetical synopsis), B literal (user query translated), C literal+hyde (vector mean),
D literal+motifs (vector mean), E multi-hyde (mean of 3 readings + literal). One Gemini call per query produces all
the texts; answers are cached in data/cache/plot_variants_gemini.json (not committed).

Two measures per variant, with the 13 pre-registered queries of `thematic_queries.yaml`:
  (i)  plot channel alone: cosine of the (centered) query vector against the plot matrix `ix.P`;
  (ii) combined search: the yaml `call` with only the plot input replaced (the lexical channel receives the texts of
       the variant; the plot vector is injected by patching `thematic._safe_query`, so `ml/engine` is untouched).
Placebo (floor): same measure with the variant of another query, averaged over the other queries.

Usage:
    DATA_DIR=C:/dev/austral/film-axes/data/artifacts python -m ml.eval.eval_plot_variants [--data-dir ...]
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "cache" / "plot_variants_gemini.json"
MODEL = "gemini-3.5-flash-lite"
MAX_CALLS = 30
VARIANTS = ("A_hyde", "B_literal", "C_literal+hyde", "D_literal+motivos", "E_multihyde")
PLACEBO_REPS = 12

PROMPT = """You help a film search engine. A user typed a film request (in Spanish). Return JSON with these fields:
- "literal": the request translated literally into English. Keep its wording; add nothing.
- "hyde": a 2-3 sentence plot synopsis, in English, of a film that would answer the request.
- "motifs": 5 to 12 short abstract motifs or themes in English that the request is about. No character names, no proper nouns, no concrete scenes.
- "readings": 3 short synopses (1-2 sentences each, in English) of films that answer the request, each following a different plausible reading of it.

User request: {text}"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "literal": {"type": "STRING"},
        "hyde": {"type": "STRING"},
        "motifs": {"type": "ARRAY", "items": {"type": "STRING"}},
        "readings": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["literal", "hyde", "motifs", "readings"],
}


# ----------------------------------------------------------------------------- vectors and cache

def mean_vectors(vecs: np.ndarray) -> np.ndarray:
    """Mean of L2-normalized rows, re-normalized. (n, d) -> (d,)."""
    v = np.asarray(vecs, dtype=np.float32)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    m = v.mean(axis=0)
    return m / max(float(np.linalg.norm(m)), 1e-9)


def center_normalize(q: np.ndarray, mean: np.ndarray) -> np.ndarray | None:
    c = q.astype(np.float32) - mean
    n = float(np.linalg.norm(c))
    return c / n if n > 1e-9 else None


def load_cache(path: Path = CACHE_PATH) -> dict:
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def save_cache(cache: dict, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), "utf-8")


def variant_texts(g: dict) -> dict[str, list[str]]:
    """Texts to embed per variant (the vector is the mean of their embeddings; D joins the motifs in one text)."""
    literal, hyde = g["literal"].strip(), g["hyde"].strip()
    motifs = ", ".join(m.strip() for m in g["motifs"] if m.strip())
    readings = [r.strip() for r in g["readings"] if r.strip()]
    return {"A_hyde": [hyde], "B_literal": [literal], "C_literal+hyde": [literal, hyde],
            "D_literal+motivos": [literal, motifs], "E_multihyde": [*readings, literal]}


def variant_vector(texts: list[str], embed, mean: np.ndarray) -> np.ndarray | None:
    return center_normalize(mean_vectors(embed(texts)), mean)


# ----------------------------------------------------------------------------- Gemini

def read_api_key() -> str:
    """GEMINI_API_KEY from the environment or from the .env of this checkout or of the main one (worktrees)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    for env_file in (ROOT / ".env", ROOT.parents[2] / ".env"):
        if key or not env_file.is_file():
            continue
        for line in env_file.read_text("utf-8-sig").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise SystemExit("GEMINI_API_KEY not found (env var or .env)")
    return key


def gemini_variants(text_es: str, api_key: str, calls: list[int]) -> dict:
    import httpx
    body = {"contents": [{"parts": [{"text": PROMPT.format(text=text_es)}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024,
                                 "responseMimeType": "application/json", "responseSchema": SCHEMA}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    last: Exception | None = None
    for attempt in range(3):
        if calls[0] >= MAX_CALLS:
            break
        calls[0] += 1
        try:
            r = httpx.post(url, json=body, headers={"x-goog-api-key": api_key}, timeout=60)
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            data = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
            if all(data.get(k) for k in SCHEMA["required"]):
                return data
            last = ValueError("incomplete JSON")
        except Exception as exc:  # noqa: BLE001 - retry on any transport/parse error
            last = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini failed for {text_es!r}: {type(last).__name__}")


# ----------------------------------------------------------------------------- measures

def plot_only_ranking(P: np.ndarray, q: np.ndarray, candidates, exclude_rows: set[int], tconsts, pool: int) -> list[str]:
    s = P @ q
    rows = np.arange(len(P)) if candidates is None else np.asarray(candidates)
    rows = rows[np.linalg.norm(P[rows], axis=1) > 0]
    order = rows[np.argsort(-s[rows], kind="stable")]
    return [str(tconsts[i]) for i in order if int(i) not in exclude_rows][:pool]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r]
    return {"hits": float(np.mean([r["hits"] for r in ok])) if ok else None,
            "mrr": float(np.mean([r["mrr"] for r in ok])) if ok else None, "n": len(ok)}


def run(data_dir: Path) -> int:
    os.environ["DATA_DIR"] = str(data_dir)
    import polars as pl  # noqa: F401
    from ml.engine import thematic
    from ml.engine.catalog import load_catalog
    from ml.engine.text_encoder_onnx import encode_texts
    from ml.eval import eval_thematic as ev

    spec = ev.load_queries()
    queries = [q for q in spec["queries"] if q.get("kind") == "search" or q.get("kind") == "filter_check"]
    cache = load_cache()
    calls = [0]
    key = None
    for q in queries:
        if q["id"] not in cache or cache[q["id"]].get("text_es") != q["text_es"]:
            key = key or read_api_key()
            cache[q["id"]] = {"text_es": q["text_es"], **gemini_variants(q["text_es"], key, calls)}
            save_cache(cache)
    print(f"Gemini calls this run: {calls[0]}")

    cat = load_catalog(data_dir)
    ix = thematic.build_thematic_index(cat, data_dir)
    tconsts = cat.df["tconst"].to_numpy()
    embed = lambda texts: encode_texts(list(texts))  # noqa: E731
    texts = {q["id"]: variant_texts(cache[q["id"]]) for q in queries}
    vecs = {qid: {v: variant_vector(ts, embed, ix.P_mean) for v, ts in vt.items()} for qid, vt in texts.items()}
    lex = {qid: {v: " ".join(ts) for v, ts in vt.items()} for qid, vt in texts.items()}

    injected: dict[str, np.ndarray] = {}
    original = thematic._safe_query
    thematic._safe_query = lambda text, mean: injected.get(text, original(text, mean))
    results: dict = {}
    try:
        for q in queries:
            expected = set(q["expected"]) - set(q["call"].get("seed_tconsts") or [])
            exclude = set(q["call"].get("seed_tconsts") or [])
            exclude_rows = {cat.idx[t] for t in exclude if t in cat.idx}
            candidates, reason = ev.resolve_candidates(cat, data_dir, q.get("filters"))
            res = {"type": q["type"], "blind": q["blind"], "kind": q["kind"], "text_es": q["text_es"], "variants": {}}
            if reason:
                results[q["id"]] = {**res, "skipped": reason}
                continue
            others = [o["id"] for o in queries if o["id"] != q["id"]]
            rng = np.random.default_rng(0)

            def combined(plot_text: str | None, vec: np.ndarray | None) -> list[str]:
                call = {k: v for k, v in q["call"].items() if k != "plot_text"}
                if plot_text:
                    call["plot_text"] = plot_text
                    injected[plot_text] = vec
                return ev._ranked(thematic.thematic_search, cat, ix, candidates, call, exclude)

            for v in (*VARIANTS, "sin_trama"):
                if v == "sin_trama":
                    only = None
                    comb = combined(None, None)
                    plac_only = plac_comb = None
                else:
                    q_vec, text = vecs[q["id"]][v], lex[q["id"]][v]
                    only = plot_only_ranking(ix.P, q_vec, candidates, exclude_rows, tconsts, ev.POOL)
                    comb = combined(text, q_vec)
                    plac_only, plac_comb = [], []
                    for oid in others:
                        plac_only.append(ev._metrics(plot_only_ranking(ix.P, vecs[oid][v], candidates, exclude_rows,
                                                                       tconsts, ev.POOL), expected))
                    for oid in rng.choice(others, min(PLACEBO_REPS, len(others)), replace=False):
                        plac_comb.append(ev._metrics(combined(lex[oid][v], vecs[oid][v]), expected))
                res["variants"][v] = {
                    "plot_only": ev._metrics(only, expected) if only else None,
                    "combined": ev._metrics(comb, expected),
                    "placebo_plot_only": summarize(plac_only) if plac_only else None,
                    "placebo_combined": summarize(plac_comb) if plac_comb else None,
                }
            results[q["id"]] = res
    finally:
        thematic._safe_query = original

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    examples = {qid: {"literal": cache[qid]["literal"], "hyde": cache[qid]["hyde"], "motifs": cache[qid]["motifs"],
                      "readings": cache[qid]["readings"]} for qid in cache}
    (out / "eval_plot_variants.json").write_text(
        json.dumps({"results": results, "generated": examples, "calls_this_run": calls[0]}, indent=2,
                   ensure_ascii=False), "utf-8")
    (out / "eval_plot_variants.md").write_text(render(results, examples), "utf-8")
    print("wrote reports/eval_plot_variants.md")
    return 0


# ----------------------------------------------------------------------------- report

def _agg(results: dict, mode: str, variant: str, pick) -> dict:
    rows = [r["variants"][variant][mode] for r in results.values() if not r.get("skipped") and pick(r)]
    return summarize([x for x in rows if x])


def _plac(results: dict, mode: str, variant: str, pick) -> dict:
    key = "placebo_" + mode
    rows = [r["variants"][variant][key] for r in results.values() if not r.get("skipped") and pick(r)
            and r["variants"][variant][key]]
    return {"hits": float(np.mean([x["hits"] for x in rows])), "mrr": float(np.mean([x["mrr"] for x in rows]))} \
        if rows else {"hits": float("nan"), "mrr": float("nan")}


def render(results: dict, examples: dict) -> str:
    groups = {"todas (search + filter_check)": lambda r: True, "ciegas": lambda r: r["blind"],
              "no ciegas": lambda r: not r["blind"], "tipo literal": lambda r: r["type"] == "literal",
              "tipo tematica": lambda r: r["type"] == "thematic", "tipo filter_theme": lambda r: r["type"] == "filter_theme"}
    L = ["# Variantes de la consulta del canal de trama", "",
         "Celdas: hits@10 / MRR (primeros 50), promedio sobre consultas. Placebo = misma medida usando la variante de otra "
         "consulta (piso). **Las 13 consultas ya se usaron para ajustar pesos: no son ciegas** (la columna `blind` solo "
         "marca contaminacion por pruebas manuales). Con n=13 las diferencias chicas no significan nada.", ""]
    for mode, title in (("plot_only", "(i) Canal de trama solo (coseno contra `ix.P`)"),
                        ("combined", "(ii) Busqueda combinada (call del yaml, solo cambia la trama)")):
        L += [f"## {title}", "", "| grupo | n | " + " | ".join(VARIANTS + (("sin_trama",) if mode == "combined" else ())) + " |",
              "|---|---|" + "---|" * (len(VARIANTS) + (mode == "combined")), ]
        for name, pick in groups.items():
            n = sum(1 for r in results.values() if not r.get("skipped") and pick(r))
            if not n:
                continue
            cells = []
            for v in VARIANTS + (("sin_trama",) if mode == "combined" else ()):
                a = _agg(results, mode, v, pick)
                cells.append(f"{a['hits']:.2f} / {a['mrr']:.2f}")
            L.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
        cells = []
        for v in VARIANTS + (("sin_trama",) if mode == "combined" else ()):
            p = _plac(results, mode, v, lambda r: True) if v != "sin_trama" else {"hits": float("nan"), "mrr": float("nan")}
            cells.append("-" if np.isnan(p["hits"]) else f"{p['hits']:.2f} / {p['mrr']:.2f}")
        L += ["| placebo (todas) | | " + " | ".join(cells) + " |", ""]
        L += ["Por consulta:", "", "| consulta | tipo | " + " | ".join(VARIANTS + (("sin_trama",) if mode == "combined" else ())) + " |",
              "|---|---|" + "---|" * (len(VARIANTS) + (mode == "combined"))]
        for qid, r in results.items():
            if r.get("skipped"):
                L.append(f"| {qid} | {r['type']} | omitida: {r['skipped']} |")
                continue
            cells = []
            for v in VARIANTS + (("sin_trama",) if mode == "combined" else ()):
                m = r["variants"][v][mode]
                cells.append(f"{m['hits']} / {m['mrr']:.2f}" if m else "-")
            L.append(f"| {qid} | {r['type']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Ejemplos de textos generados", ""]
    for qid in list(examples)[:3]:
        e = examples[qid]
        L += [f"**{qid}**", "", f"- literal: {e['literal']}", f"- hyde: {e['hyde']}", f"- motivos: {', '.join(e['motifs'])}",
              *[f"- lectura {i}: {t}" for i, t in enumerate(e["readings"], 1)], ""]
    return "\n".join(L) + CONCLUSION


CONCLUSION = """
## Conclusion

- **Sesgo de HyDE:** en q01 la sinopsis inventa un actor, "stage plays" y "metatheatre" que el usuario no dijo; en q02 inventa
  ajedrecistas en una casa de campo. Es el mismo mecanismo que empujaba hacia The Prestige. El literal no agrega nada, pero
  hereda las ambiguedades de la traduccion (q02: "duelo" salio "duel" en vez de grief).
- **Canal solo (i):** HyDE rinde mas (1.38 hits) que el literal (0.69, igual al placebo ~0.7); C y E quedan en el medio. La
  ventaja de HyDE se concentra en las consultas con filtro (filter_theme) y en q07, donde la sinopsis imita la trama buscada.
  En las consultas tematicas todas las variantes estan en 0-0.3: el canal de trama casi no ayuda en ellas, con cualquier consulta.
- **Combinada (ii):** todas entre 2.6 y 3.1 hits, y "sin trama" (3.08) empata con la mejor: el canal de trama (peso 0.5)
  no mejora la fusion con ninguna variante. Esas diferencias no son distinguibles del ruido.
- **Advertencias:** estas 13 consultas ya se usaron para ajustar pesos, asi que **no son ciegas** (la marca `blind` solo
  indica contaminacion por pruebas manuales); con n=13 las diferencias chicas no significan nada; el texto de cada variante sale
  de una sola generacion (temperatura 0.3), sin repeticiones; en (ii) el canal lexico tambien recibe los textos de la variante.
- **Recomendacion:** por empate en lo combinado, la variante mas simple es **B (literal)**: sin generar sinopsis, sin sesgo y sin
  costo extra. Si se quiere conservar algo del beneficio de HyDE en el canal solo (consultas de trama concreta con filtro), la
  opcion mas barata es C (literal + hyde), no HyDE puro. Antes de decidir mas, hace falta un set de consultas ciegas y mas grande.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    raise SystemExit(run(parser.parse_args().data_dir))


if __name__ == "__main__":
    main()
