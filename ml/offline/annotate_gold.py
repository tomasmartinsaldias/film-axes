"""Annotate the Gold Standard films (or the pair films) with Gemini, by two methods.

Methods and prompt inputs are fixed by data/curated/gold_standard_rubric.md. Every valid response
is cached in data/cache/gemini/annotation/, so an interrupted run resumes without new requests.

    python -m ml.offline.annotate_gold sample direct --model gemini-3.5-flash --dry-run
    python -m ml.offline.annotate_gold sample direct --model gemini-3.5-flash --limit 2
"""

import argparse
import hashlib
import json
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date

import polars as pl

from contracts.schemas import AXES
from ml.offline import build_gold_sample as build
from ml.offline.check_gemini_knowledge import api_key

OUT = build.CURATED / "gold_llm"
CACHE = build.ROOT / "data" / "cache" / "gemini" / "annotation"
TEMPERATURE = 1.0  # Google advises the default for Gemini 3
PASSES = 3
DIRECT_BATCH = 25
BWS_APPEARANCES = 8
BWS_SIZE = 4
BWS_GROUPS_PER_CALL = 20
DOUBT_SPREAD = 0.5


def definitions() -> str:
    """Axis definitions from doc 2 §2.2, without the example films.

    Not anchors_14.yaml: the baseline the Ridge must beat is built from those same texts.
    """
    doc = next(build.ROOT.glob("2. *.md")).read_text(encoding="utf-8").replace("\r\n", "\n")
    text = doc[doc.index("#### Eje 1"):doc.index("### 2.3")]
    return re.sub(r" \(ej\. [^)]*\)", "", text).strip()


def rubric() -> str:
    """Scale, references, confusable axes and rules; nothing about sampling or evaluation."""
    text = (build.CURATED / "gold_standard_rubric.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    text = text[text.index("## Escala"):text.index("## Muestra")]
    reviewer_only = ("**Estos puntajes son un borrador", "Son la vara de medir", "7. Si no se conoce")
    return "\n".join(line for line in text.split("\n") if not line.startswith(reviewer_only)).strip()


def header() -> str:
    return ("Sos crítico y analista de cine. Vas a ubicar películas en 7 ejes estéticos y narrativos.\n\n"
            f"## Ejes (las claves en inglés son, en orden: {', '.join(AXES)})\n\n{definitions()}\n\n{rubric()}\n")


def direct_prompt(films: list[str]) -> str:
    keys = ", ".join(f'"{a}": number' for a in AXES)
    return (header() + "\n## Tarea\n\nPuntuá cada película en los 7 ejes. En `unsure` poné las claves de los ejes "
            "que no podés ubicar con seguridad porque no recordás lo suficiente de la película; si no hay, lista vacía. "
            "En `notes`, justificá en una oración cada valor de 0.75 o más en módulo; si no hay, cadena vacía.\n"
            f'Respondé solo una lista JSON de {{"i": int, {keys}, "unsure": [string], "notes": string}}.\n\n'
            + "\n".join(f"{i}. {film}" for i, film in enumerate(films, 1)))


def bws_prompt(groups: list[list[str]]) -> str:
    keys = ", ".join(f'"{a}": {{"most": int, "least": int}}' for a in AXES)
    listing = "\n\n".join(
        f"Grupo {g}\n" + "\n".join(f"  {k}. {film}" for k, film in enumerate(group, 1))
        for g, group in enumerate(groups, 1))
    return (header() + "\n## Tarea\n\nEn cada grupo de 4 películas, y para cada eje, elegí cuál tiene **más** y cuál "
            "**menos** del polo `+1` (posición 1 a 4 dentro del grupo, distintas entre sí). Tratá cada grupo "
            f'por separado.\nRespondé solo una lista JSON de {{"g": int, {keys}}}.\n\n' + listing)


def valid_direct(answer: list, size: int) -> bool:
    return (sorted(r.get("i") for r in answer) == list(range(1, size + 1))
            and all(isinstance(r.get(a), (int, float)) and -1 <= r[a] <= 1 for r in answer for a in AXES))


def valid_bws(answer: list, size: int) -> bool:
    picks = range(1, BWS_SIZE + 1)
    return (sorted(r.get("g") for r in answer) == list(range(1, size + 1))
            and all(r.get(a, {}).get("most") in picks and r[a].get("least") in picks
                    and r[a]["most"] != r[a]["least"] for r in answer for a in AXES))


def bws_groups(n: int, rng: random.Random) -> list[list[int]]:
    """2n groups of 4 distinct films, each film in exactly 8, in random order within the group."""
    left = [BWS_APPEARANCES] * n
    groups = []
    while any(left):
        order = sorted((i for i in range(n) if left[i]), key=lambda i: (-left[i], rng.random()))[:BWS_SIZE]
        for i in order:
            left[i] -= 1
        rng.shuffle(order)
        groups.append(order)
    return groups


def bws_scores(n: int, groups: list[list[int]], answers: list[dict]) -> dict[str, list[float]]:
    seen = Counter(i for group in groups for i in group)
    scores = {}
    for axis in AXES:
        net: Counter = Counter()
        for group, answer in zip(groups, answers):
            net[group[answer[axis]["most"] - 1]] += 1
            net[group[answer[axis]["least"] - 1]] -= 1
        scores[axis] = [net[i] / seen[i] for i in range(n)]
    return scores


def summarize_direct(passes: list[dict[str, dict]]) -> dict[str, dict]:
    """Mean of the passes per film, flagging films to audit."""
    summary = {}
    for tconst in passes[0]:
        rows = [p[tconst] for p in passes]
        unsure = sorted({a for r in rows for a in r.get("unsure") or []})
        spread = max(max(r[a] for r in rows) - min(r[a] for r in rows) for a in AXES)
        summary[tconst] = {
            **{f"ax_{a}": round(statistics.fmean(r[a] for r in rows), 3) for a in AXES},
            "max_spread": round(spread, 3), "unsure": "|".join(unsure),
            "doubtful": bool(unsure) or spread >= DOUBT_SPREAD,
            "notes": next((r["notes"] for r in rows if r.get("notes")), ""),
        }
    return summary


def request(model: str, prompt: str) -> list:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": TEMPERATURE, "responseMimeType": "application/json"}}
    call = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(call, timeout=600) as response:
                return json.loads(json.load(response)["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code == 429 and "PerDay" in detail:
                raise SystemExit(f"Daily quota of {model} exhausted; rerun tomorrow, the cache is kept") from None
            if error.code not in (429, 500, 503):
                raise SystemExit(f"Gemini HTTP {error.code}: {detail[:300]}") from None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(30 * (attempt + 1))
    raise SystemExit("Gemini did not answer; rerun to continue from the cache")


def describe(answer) -> str:
    """Short reason why an answer was rejected, for the error message."""
    if not isinstance(answer, list):
        return f"not a list: {str(answer)[:200]}"
    same = [(r.get("g"), a) for r in answer for a in AXES
            if isinstance(r.get(a), dict) and r[a].get("most") == r[a].get("least")]
    ids = [r.get("g", r.get("i")) for r in answer]
    return f"{len(answer)} rows, ids {ids[:3]}..{ids[-3:]}, same film as most and least in {same[:5]}"


def cached(model: str, prompt: str, replica: str, check) -> list:
    """One valid answer per (model, prompt, replica); invalid answers are retried once and never cached."""
    key = hashlib.sha256(f"{model}\n{TEMPERATURE}\n{replica}\n{prompt}".encode()).hexdigest()[:24]
    path = CACHE / model / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    reason = ""
    for _ in range(3):
        try:
            answer = request(model, prompt)
            if check(answer):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
                return answer
            reason = describe(answer)
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
            reason = f"{type(error).__name__}: {error}"
        print(f"invalid answer: {reason}", flush=True)
    raise SystemExit("Gemini returned an invalid answer three times; nothing was cached for this request")


def target_films(target: str) -> list[dict]:
    if target == "sample":
        rows = pl.read_csv(build.CURATED / "gold_sample_250.csv").to_dicts()
        tconsts = [r["tconst"] for r in rows]
        strata = {r["tconst"]: r["stratum"] for r in rows}
    else:
        pairs = pl.read_csv(build.CURATED / "gold_pairs_210.csv")
        tconsts = sorted(set(pairs["tconst_a"]) | set(pairs["tconst_b"]))
        strata = {}
    films = build.load_films()
    return [{"tconst": t, "title": films[t]["title"], "year": films[t]["year"], "stratum": strata.get(t, ""),
             "text": f"{films[t]['title']} ({films[t]['year']}), dir. {', '.join(films[t]['director_names'])}"}
            for t in tconsts]


def plan(target: str, method: str, films: list[dict]) -> list[tuple[str, str, list]]:
    """(replica, prompt, items) for every request of this run, in a fixed order."""
    rng = random.Random(f"{build.SEED}-{target}-{method}")
    calls = []
    if method == "direct":
        for n in range(PASSES):
            order = rng.sample(range(len(films)), len(films))  # batches differ between passes
            for start in range(0, len(order), DIRECT_BATCH):
                batch = order[start:start + DIRECT_BATCH]
                calls.append((f"pass{n}", direct_prompt([films[i]["text"] for i in batch]), batch))
    else:
        groups = bws_groups(len(films), rng)
        for start in range(0, len(groups), BWS_GROUPS_PER_CALL):
            chunk = groups[start:start + BWS_GROUPS_PER_CALL]
            calls.append((f"bws{start}", bws_prompt([[films[i]["text"] for i in g] for g in chunk]), chunk))
    return calls


def write_outputs(target: str, method: str, model: str, films: list[dict], calls: list, answers: list) -> None:
    OUT.mkdir(exist_ok=True)
    base = [{k: f[k] for k in ("tconst", "title", "year", "stratum")} for f in films]
    (OUT / f"{target}_{method}_prompt.md").write_text(
        f"Modelo: `{model}` · temperatura {TEMPERATURE} · {date.today().isoformat()} · {len(calls)} pedidos\n\n"
        f"Primer pedido, tal cual se envió:\n\n````\n{calls[0][1]}\n````\n", encoding="utf-8")
    if method == "bws":
        groups = [g for _, _, chunk in calls for g in chunk]
        picks = [r for answer in answers for r in sorted(answer, key=lambda r: r["g"])]
        scores = bws_scores(len(films), groups, picks)
        pl.DataFrame([{**row, **{f"ax_{a}": round(scores[a][i], 3) for a in AXES}} for i, row in enumerate(base)]
                     ).write_csv(OUT / f"{target}_bws.csv")
        pl.DataFrame([
            {"group": g, **{f"film_{k}": films[i]["tconst"] for k, i in enumerate(group, 1)},
             **{f"{a}_{side}": pick[a][side] for a in AXES for side in ("most", "least")}}
            for g, (group, pick) in enumerate(zip(groups, picks), 1)
        ]).write_csv(OUT / f"{target}_bws_groups.csv")
        return
    passes: list[dict] = [{} for _ in range(PASSES)]
    for (replica, _, batch), answer in zip(calls, answers):
        for r in answer:
            passes[int(replica[4:])][films[batch[r["i"] - 1]]["tconst"]] = r
    pl.DataFrame([
        {"pass": n + 1, "tconst": t, **{f"ax_{a}": float(r[a]) for a in AXES},
         "unsure": "|".join(r.get("unsure") or []), "notes": r.get("notes") or ""}
        for n, one in enumerate(passes) for t, r in one.items()
    ]).write_csv(OUT / f"{target}_direct_passes.csv")
    summary = summarize_direct(passes)
    rows = [{**row, **summary[row["tconst"]]} for row in base]
    pl.DataFrame(rows).write_csv(OUT / f"{target}_direct.csv")
    print(f"films to audit: {sum(r['doubtful'] for r in rows)}/{len(rows)}")
    gold = build.CURATED / "gold_standard_250.csv"
    if target == "sample" and not gold.exists():  # never overwrite audited labels
        columns = ["tconst", "title", "year", "stratum", *[f"ax_{a}" for a in AXES], "notes"]
        pl.DataFrame(rows).select(columns).write_csv(gold)


def histograms(calls: list, answers: list) -> None:
    """Distribution per axis: the rubric asks to adjust the prompt if scores pile up."""
    for axis in AXES:
        counts = Counter(r[axis] for answer in answers for r in answer)
        print(f"  {axis:10}", " ".join(f"{v:+.2f}:{counts[v]}" for v in sorted(counts)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["sample", "pairs"])
    parser.add_argument("method", choices=["direct", "bws"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, help="only the first N requests")
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt, call nothing")
    args = parser.parse_args()

    films = target_films(args.target)
    calls = plan(args.target, args.method, films)
    print(f"{len(films)} films, {len(calls)} requests")
    if args.dry_run:
        print(calls[0][1])
        return

    check = valid_direct if args.method == "direct" else valid_bws
    answers = []
    for n, (replica, prompt, items) in enumerate(calls[: args.limit], 1):
        answers.append(cached(args.model, prompt, replica, lambda a, size=len(items): check(a, size)))
        print(f"request {n}/{len(calls)} done", flush=True)
    if args.method == "direct":
        histograms(calls, answers)
    if len(answers) == len(calls):
        write_outputs(args.target, args.method, args.model, films, calls, answers)


if __name__ == "__main__":
    main()
