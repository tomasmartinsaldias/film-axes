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


class PlotVectorPatch:
    """Replacement for `thematic._safe_query` that injects the plot-channel vector.

    Only calls made with the plot mean (`p_mean`, same object) are intercepted; the tone channel goes to `original`.
    While `active`, the channel gets exactly `vec` (None switches it off): it never falls back to encoding the text.
    """

    def __init__(self, original, p_mean):
        self.original, self.p_mean = original, p_mean
        self.active, self.vec = False, None
        self.intercepted = 0

    def __call__(self, text, mean):
        if mean is self.p_mean and self.active:
            self.intercepted += 1
            return self.vec
        return self.original(text, mean)


def run(data_dir: Path) -> int:
    os.environ["DATA_DIR"] = str(data_dir)
    from ml.engine import thematic
    from ml.engine.catalog import load_catalog
    from ml.engine.text_encoder_onnx import encode_texts
    from ml.eval import eval_thematic as ev

    spec = ev.load_queries()
    queries = list(spec["queries"])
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
    for q in queries:  # baseline: the plot_text currently in the yaml (queries without one have no such variant)
        if q["call"].get("plot_text"):
            texts[q["id"]]["yaml"] = [q["call"]["plot_text"]]
    empty: list[str] = []
    vecs: dict[str, dict] = {}
    for qid, vt in texts.items():
        vecs[qid] = {}
        for v, ts in vt.items():
            ts = [t for t in ts if t and t.strip()]
            vecs[qid][v] = variant_vector(ts, embed, ix.P_mean) if ts else None
            if vecs[qid][v] is None:
                empty.append(f"{qid}/{v}")
    literal = {qid: texts[qid]["B_literal"][0] for qid in texts}  # fixed lexical text of the combined search

    patch = PlotVectorPatch(thematic._safe_query, ix.P_mean)
    thematic._safe_query = patch
    results: dict = {}
    try:
        for q in queries:
            qid = q["id"]
            expected = set(q["expected"]) - set(q["call"].get("seed_tconsts") or [])
            exclude = set(q["call"].get("seed_tconsts") or [])
            exclude_rows = {cat.idx[t] for t in exclude if t in cat.idx}
            candidates, reason = ev.resolve_candidates(cat, data_dir, q.get("filters"))
            res = {"type": q["type"], "kind": q["kind"], "text_es": q["text_es"], "variants": {}}
            if reason:
                results[qid] = {**res, "skipped": reason}
                continue
            others = [o["id"] for o in queries if o["id"] != qid]
            rng = np.random.default_rng(0)

            def combined(lex_text: str | None, vec: np.ndarray | None) -> list[str]:
                call = {k: v for k, v in q["call"].items() if k != "plot_text"}
                if lex_text:
                    call["plot_text"] = lex_text
                patch.active, patch.vec = True, vec
                try:
                    return ev._ranked(thematic.thematic_search, cat, ix, candidates, call, exclude)
                finally:
                    patch.active = False

            names = [v for v in (*VARIANTS, "yaml") if v in texts[qid]] + ["sin_trama_con_lexico", "sin_trama_ni_lexico"]
            for v in names:
                entry = {"plot_only": None, "combined": None, "placebo_plot_only": None, "placebo_combined": None}
                if v == "sin_trama_con_lexico":
                    entry["combined"] = ev._metrics(combined(literal[qid], None), expected)
                elif v == "sin_trama_ni_lexico":
                    entry["combined"] = ev._metrics(combined(None, None), expected)
                elif vecs[qid][v] is None:
                    entry["empty"] = True
                else:
                    q_vec = vecs[qid][v]
                    entry["plot_only"] = ev._metrics(
                        plot_only_ranking(ix.P, q_vec, candidates, exclude_rows, tconsts, ev.POOL), expected)
                    entry["combined"] = ev._metrics(combined(literal[qid], q_vec), expected)
                    donors = [o for o in others if vecs[o].get(v) is not None]
                    if donors:
                        entry["placebo_plot_only"] = summarize([ev._metrics(plot_only_ranking(
                            ix.P, vecs[o][v], candidates, exclude_rows, tconsts, ev.POOL), expected) for o in donors])
                        pick = rng.choice(donors, min(PLACEBO_REPS, len(donors)), replace=False)
                        entry["placebo_combined"] = summarize(
                            [ev._metrics(combined(literal[qid], vecs[o][v]), expected) for o in pick])
                res["variants"][v] = entry
            results[qid] = res
    finally:
        thematic._safe_query = patch.original

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    examples = {qid: {k: cache[qid][k] for k in ("literal", "hyde", "motifs", "readings")} for qid in cache}
    (out / "eval_plot_variants.json").write_text(
        json.dumps({"results": results, "generated": examples, "empty_variants": empty,
                    "calls_this_run": calls[0]}, indent=2, ensure_ascii=False), "utf-8")
    (out / "eval_plot_variants.md").write_text(render(results, examples, empty), "utf-8")
    print(f"wrote reports/eval_plot_variants.md; empty variants: {empty}")
    return 0


# ----------------------------------------------------------------------------- report

ALL_V = VARIANTS + ("yaml",)
BASE = ("sin_trama_con_lexico", "sin_trama_ni_lexico")


def _present(results: dict, v: str, pick) -> list[dict]:
    return [r["variants"][v] for r in results.values() if not r.get("skipped") and pick(r) and v in r["variants"]]


def _cell_of(results: dict, mode: str, v: str, pick) -> str:
    rows = [e[mode] for e in _present(results, v, pick) if e[mode]]
    if not rows:
        return "-"
    return f"{np.mean([x['hits'] for x in rows]):.2f} / {np.mean([x['mrr'] for x in rows]):.2f}"


def _plac_cell(results: dict, mode: str, v: str) -> str:
    rows = [e["placebo_" + mode] for e in _present(results, v, lambda r: True) if e["placebo_" + mode]]
    return f"{np.mean([x['hits'] for x in rows]):.2f} / {np.mean([x['mrr'] for x in rows]):.2f}" if rows else "-"


def render(results: dict, examples: dict, empty: list[str] | None = None) -> str:
    groups = {"todas": lambda r: True, "tipo literal": lambda r: r["type"] == "literal",
              "tipo tematica": lambda r: r["type"] == "thematic", "tipo filter_theme": lambda r: r["type"] == "filter_theme"}
    L = ["# Variantes de la consulta del canal de trama", "",
         "Celdas: hits@10 / MRR (primeros 50), promedio sobre consultas. **Las 13 consultas ya se usaron para ajustar pesos: "
         "no son ciegas** (por eso no se separan en ciegas / no ciegas). Con n=13 las diferencias chicas no significan nada.", "",
         "## Que recibe cada canal", "",
         "En la busqueda combinada el canal lexico (TF-IDF) recibe **el mismo texto para todas las variantes** (la traduccion "
         "literal), asi que solo cambia el vector del canal de trama (MiniLM). En (i) solo existe el vector.", "",
         "| variante | vector del canal de trama | texto del canal lexico (combinada) |", "|---|---|---|",
         "| A_hyde | sinopsis hipotetica | literal |", "| B_literal | literal | literal |",
         "| C_literal+hyde | media(literal, hyde) | literal |", "| D_literal+motivos | media(literal, motivos unidos por coma) | literal |",
         "| E_multihyde | media(3 lecturas, literal) | literal |",
         "| yaml | `plot_text` actual del yaml (solo 1 de las 13 consultas lo tiene) | literal |",
         "| sin_trama_con_lexico | canal apagado | literal |", "| sin_trama_ni_lexico | canal apagado | sin `plot_text` |", "",
         "**Placebo** (difiere del de `eval_thematic`, que usa tags al azar): la misma medida con el vector de la misma variante "
         "de otra consulta (en (i) las otras 12; en (ii) hasta 12 al azar con semilla fija), y el lexico y los demas canales de la "
         "consulta propia. Es el piso: cuanto rinde un vector de trama que no es de esa consulta.", ""]
    if empty:
        L += [f"Variantes vacias (excluidas, no se reemplazan por otra cosa): {', '.join(empty)}.", ""]
    for mode, title, cols in (("plot_only", "(i) Canal de trama solo (coseno contra `ix.P`)", ALL_V),
                              ("combined", "(ii) Busqueda combinada (call del yaml; lexico fijo; solo cambia el vector de trama)",
                               ALL_V + BASE)):
        L += [f"## {title}", "", "| grupo | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for name, pick in groups.items():
            n = sum(1 for r in results.values() if not r.get("skipped") and pick(r))
            if n:
                L.append(f"| {name} | {n} | " + " | ".join(_cell_of(results, mode, v, pick) for v in cols) + " |")
        L += ["| placebo (todas) | | " + " | ".join(_plac_cell(results, mode, v) if v not in BASE else "-" for v in cols) + " |", "",
              "Por consulta:", "", "| consulta | tipo | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for qid, r in results.items():
            if r.get("skipped"):
                L.append(f"| {qid} | {r['type']} | omitida: {r['skipped']} |")
                continue
            cells = []
            for v in cols:
                m = r["variants"].get(v, {}).get(mode)
                cells.append(f"{m['hits']} / {m['mrr']:.2f}" if m else "-")
            L.append(f"| {qid} | {r['type']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Ejemplos de textos generados", ""]
    for qid in list(examples)[:3]:
        e = examples[qid]
        L += [f"**{qid}**", "", f"- literal: {e['literal']}", f"- hyde: {e['hyde']}", f"- motivos: {', '.join(e['motifs'])}",
              *[f"- lectura {i}: {t}" for i, t in enumerate(e["readings"], 1)], ""]
    return "\n".join(L) + "\n" + CONCLUSION


CONCLUSION = """
## Conclusion

Notas de lectura: la fila `yaml` solo existe en las consultas cuyo yaml trae `plot_text` (promedios sobre menos de 13: no son
comparables con las otras columnas). Las tablas de arriba salen de una sola generacion de Gemini por consulta (temperatura 0.3).

- **Sesgo de HyDE:** en q01 la sinopsis inventa un actor, "stage plays" y "metatheatre" que el usuario no dijo; en q02 inventa
  dos ajedrecistas en una casa de campo. El literal no agrega nada, pero hereda las ambiguedades de la traduccion (q02: "duelo"
  salio "duel" y no grief).
- **Canal solo (i):** HyDE rinde mas (1.38 hits) que el literal (0.69, al nivel del placebo, 0.67-0.79); C, D y E quedan entre
  0.85 y 1.15. La ventaja de HyDE viene de las consultas con filtro (3.00 contra 1.75) y de q07. En las consultas tematicas todas
  las variantes quedan entre 0.00 y 0.33 hits: ahi el canal de trama casi no sirve, con cualquier consulta.
- **Combinada (ii), con el lexico fijo:** las variantes A-E quedan en 2.62-2.77 hits, indistinguibles entre si y apenas por
  encima de "sin trama, con lexico" (2.62). El vector de trama no aporta de forma medible a la fusion. Lo que si baja es el
  resultado cuando el canal lexico recibe el texto literal: "sin trama ni lexico" da 3.08 / 0.74 contra 2.62 / 0.60, es decir que
  la caida de la tabla anterior venia del lexico y no del vector. Con n=13 y consultas ya usadas para ajustar pesos, esto es una
  pista para revisar el lexico, no una conclusion.
- **Recomendacion:** la combinada empata entre A-E, asi que la variante mas simple es **B (literal)**: no genera sinopsis ni sesgo.
  Si se quiere conservar algo de lo que HyDE aporta en el canal solo, C (literal+hyde) es el costo minimo. Antes de decidir mas
  hace falta un set de consultas ciegas y mas grande, y revisar el canal lexico.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    raise SystemExit(run(parser.parse_args().data_dir))


if __name__ == "__main__":
    main()
