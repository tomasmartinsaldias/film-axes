"""Label review sentences with Gemini for the sentence classifier of D-154 (issue #60, option 1).

Sentences come from loved reviews of 100 characters or more of the 4 critics and the Letterboxd exports. Each one is
sent with the previous sentence as context, without user, date or rating. Two passes (temperature 1, the default
recommended for Gemini 3); a third pass breaks ties when they disagree. Answers are cached in data/cache/review/labels/
(never committed: they hold personal review text), so a rerun makes no new requests.

    python -m ml.offline.label_review_sentences --dry-run
    python -m ml.offline.label_review_sentences
"""

import argparse
import hashlib
import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import polars as pl

from ml.engine import review_words as rw

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "review" / "labels"
OUT = ROOT / "data" / "cache" / "review" / "sentence_labels.parquet"
MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 1.0
LABELS = ("themes", "form", "plot", "other")  # the first two feed the word list (D-154)
PER_AUTHOR = 750  # D-158: expand from 75/author (~557) to ~2,050 total
BATCH = 50
MIN_AGREEMENT = 0.80  # D-154: below this the labels are ambiguous
MIN_SENTENCE_CHARS = 15
SEED = 42

_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"“«¿¡(\[]?[A-ZÁÉÍÓÚÑ0-9])")

PROMPT = """You label sentences from film reviews (Spanish or English). For each item, read CONTEXT (the previous
sentence, may be empty) only to understand SENTENCE, and give SENTENCE exactly one label:

- "themes": what the film is about beyond its events: ideas, meanings, symbols, questions it raises
  (e.g. "revalorizar la tradición en tiempos de progreso", "a meditation on faith and doubt").
- "form": how it is made: direction, cinematography, editing, acting, music, script, pacing, genre craft
  (e.g. "captivating cinematography", "los planos narran desde los movimientos de cámara").
- "plot": what happens or who the characters are, without a reading of it (e.g. "Luke mira hacia el horizonte").
- "other": the reviewer's reaction or verdict, personal anecdotes, jokes, lists, context of viewing, recommendations
  (e.g. "me encantó", "one of the best films of the year", "la vi a las 3 am", "2023 Ranked").

Answer only with a JSON array of objects {"id": <id>, "label": <label>}, one per item, same ids.

ITEMS:
"""


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", rw._clean_text(text or "")).strip()
    return [s.strip() for s in _SPLIT.split(text) if len(s.strip()) >= MIN_SENTENCE_CHARS]


def profiles(cat, exports_dir: Path, critics_dir: Path) -> list[tuple[str, list]]:
    """(anonymous author id, history) for every export and critic."""
    from ml.engine.letterboxd_parser import parse_letterboxd_zip
    from ml.eval.critics import _zip_critic

    out = [(f"export_{i}", parse_letterboxd_zip(p.read_bytes(), cat)[0])
           for i, p in enumerate(sorted(exports_dir.glob("*.zip")))]
    out += [(d.name, parse_letterboxd_zip(_zip_critic(d), cat)[0]) for d in sorted(critics_dir.iterdir()) if d.is_dir()]
    return out


def load_api_key(env_file: Path | None = None) -> str:
    """Read GEMINI_API_KEY from env, then env_file, then ROOT/.env."""
    if env_key := os.environ.get("GEMINI_API_KEY", "").strip():
        return env_key
    candidates = [env_file] if env_file is not None else []
    candidates.append(ROOT / ".env")
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, _, value = line.partition("=")
                if name.strip() == "GEMINI_API_KEY" and value.strip():
                    return value.strip().strip("\"'")
    raise SystemExit("GEMINI_API_KEY missing in environment and .env")


def sample_sentences(
    hist_by_author: list[tuple[str, list]],
    per_author: int = PER_AUTHOR,
    existing_rows: list[dict] | None = None,
) -> list[dict]:
    """Up to `per_author` unseen (sentence, previous sentence) pairs of loved reviews >= MIN_REVIEW_CHARS per author."""
    existing = existing_rows or []
    seen = {(r["author"], r["tconst"], r["context"], r["sentence"]) for r in existing}
    existing_counts = Counter(r["author"] for r in existing)
    rng = random.Random(SEED)
    rows = []
    for author, hist in hist_by_author:
        need = max(0, per_author - existing_counts[author])
        if need == 0:
            continue
        pool = []
        for h, loved in zip(hist, rw._loved_mask(hist)):
            if not loved or not h.review or len(rw._clean_text(h.review).strip()) < rw.MIN_REVIEW_CHARS:
                continue
            sents = split_sentences(h.review)
            for k, s in enumerate(sents):
                ctx = sents[k - 1] if k else ""
                if (author, h.tconst, ctx, s) not in seen:
                    pool.append({"author": author, "tconst": h.tconst, "lang": rw.detect_language(h.review),
                                 "context": ctx, "sentence": s})
        rows += rng.sample(pool, min(need, len(pool)))
    start_id = max((int(r["id"]) for r in existing), default=-1) + 1
    for i, r in enumerate(rows):
        r["id"] = start_id + i
    return rows


def request(prompt: str, key: str | None = None) -> list:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": TEMPERATURE, "responseMimeType": "application/json",
                                 "responseSchema": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                                     "id": {"type": "INTEGER"}, "label": {"type": "STRING", "enum": list(LABELS)}},
                                     "required": ["id", "label"]}}}}
    call = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key or load_api_key(), "Content-Type": "application/json"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(call, timeout=300) as response:
                return json.loads(json.load(response)["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code not in (429, 500, 503):
                raise SystemExit(f"Gemini HTTP {error.code}: {detail[:300]}") from None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(20 * (attempt + 1))
    raise SystemExit("Gemini did not answer; rerun to continue from the cache")


def label_pass(
    rows: list[dict],
    run: int,
    labels_cache: Path = CACHE,
    key_fn: Callable[[], str] = load_api_key,
) -> dict[int, str]:
    """{id: label} for one pass, batch by batch, cached by (model, pass, batch content)."""
    labels_cache.mkdir(parents=True, exist_ok=True)
    out: dict[int, str] = {}
    api_k: str | None = None
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        items = "\n".join(json.dumps({"id": r["id"], "context": r["context"], "sentence": r["sentence"]},
                                     ensure_ascii=False) for r in batch)
        key = hashlib.sha1(f"{MODEL}|{run}|{items}".encode()).hexdigest()
        path = labels_cache / f"{key}.json"
        if not path.exists():
            if api_k is None:
                api_k = key_fn()
            path.write_text(json.dumps(request(PROMPT + items, key=api_k), ensure_ascii=False), "utf-8")
        answer = json.loads(path.read_text("utf-8"))
        ids = {r["id"] for r in batch}
        for a in answer:
            if a.get("id") in ids and a.get("label") in LABELS:
                out[a["id"]] = a["label"]
    return out


def main() -> None:
    from ml.engine.catalog import load_catalog

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "artifacts")
    ap.add_argument("--exports-dir", type=Path, default=ROOT / "data" / "raw" / "letterboxd")
    ap.add_argument("--critics-dir", type=Path, default=ROOT / "data" / "curated" / "critics_profiles")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache" / "review")
    ap.add_argument("--per-author", type=int, default=PER_AUTHOR)
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="sample and count, no requests")
    args = ap.parse_args()
    os.environ["DATA_DIR"] = str(args.data_dir)
    logging.disable(logging.WARNING)

    labels_cache = args.cache_dir / "labels"
    out_parquet = args.cache_dir / "sentence_labels.parquet"
    existing_df = pl.read_parquet(out_parquet) if out_parquet.exists() else None
    existing_rows = existing_df.to_dicts() if existing_df is not None else []

    cat = load_catalog(args.data_dir)
    hist = profiles(cat, args.exports_dir, args.critics_dir)
    new_rows = sample_sentences(hist, per_author=args.per_author, existing_rows=existing_rows)
    print(f"existentes: {len(existing_rows)}  nuevas: {len(new_rows)}  tandas por pasada: {-(-len(new_rows) // BATCH)}")
    if new_rows:
        print(pl.DataFrame(new_rows).group_by("author").len().sort("author"))
    if args.dry_run or not new_rows:
        return

    key_fn = lambda: load_api_key(args.env_file)
    p1 = label_pass(new_rows, 1, labels_cache=labels_cache, key_fn=key_fn)
    p2 = label_pass(new_rows, 2, labels_cache=labels_cache, key_fn=key_fn)
    both = [r["id"] for r in new_rows if r["id"] in p1 and r["id"] in p2]
    agree = sum(p1[i] == p2[i] for i in both) / len(both) if both else 0.0
    if agree < MIN_AGREEMENT:
        print(f"acuerdo entre pasadas (lote nuevo) {agree:.3f} < {MIN_AGREEMENT}: etiquetas ambiguas, se corta (D-154)")
        return
    p3 = label_pass(
        [r for r in new_rows if r["id"] in p1 and r["id"] in p2 and p1[r["id"]] != p2[r["id"]]],
        3,
        labels_cache=labels_cache,
        key_fn=key_fn,
    )
    for r in new_rows:
        a, b = p1.get(r["id"]), p2.get(r["id"])
        r["label1"], r["label2"], r["label3"] = a, b, p3.get(r["id"])
        r["label"] = a if a == b else (r["label3"] if r["label3"] in (a, b) else None)

    new_df = pl.DataFrame(
        new_rows,
        schema=existing_df.schema if existing_df is not None else {
            "author": pl.String, "tconst": pl.String, "lang": pl.String,
            "context": pl.String, "sentence": pl.String, "id": pl.Int64,
            "label1": pl.String, "label2": pl.String, "label3": pl.String, "label": pl.String,
        },
    )
    df = pl.concat([existing_df, new_df]) if existing_df is not None else new_df
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_parquet)

    all_both = df.filter(pl.col("label1").is_not_null() & pl.col("label2").is_not_null())
    combined_agree = (
        float((all_both["label1"] == all_both["label2"]).mean()) if len(all_both) else 0.0
    )
    print(f"acuerdo lote nuevo: {agree:.3f} (n={len(both)})   acuerdo combinado: {combined_agree:.3f} (n={len(all_both)})")
    print(f"total filas: {len(df)}   sin etiqueta final: {df['label'].null_count()}")
    print(df.group_by("label").len().sort("label"))


if __name__ == "__main__":
    main()
