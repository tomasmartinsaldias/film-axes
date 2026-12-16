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
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import polars as pl

from ml.engine import review_words as rw
from ml.offline.check_gemini_knowledge import api_key

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "review" / "labels"
OUT = ROOT / "data" / "cache" / "review" / "sentence_labels.parquet"
MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 1.0
LABELS = ("themes", "form", "plot", "other")  # the first two feed the word list (D-154)
PER_AUTHOR = 75  # ~500 sentences in all (D-154)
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


def sample_sentences(hist_by_author: list[tuple[str, list]], per_author: int = PER_AUTHOR) -> list[dict]:
    """Up to `per_author` (sentence, previous sentence) pairs of loved reviews >= MIN_REVIEW_CHARS per author."""
    rng = random.Random(SEED)
    rows = []
    for author, hist in hist_by_author:
        pool = []
        for h, loved in zip(hist, rw._loved_mask(hist)):
            if not loved or not h.review or len(rw._clean_text(h.review).strip()) < rw.MIN_REVIEW_CHARS:
                continue
            sents = split_sentences(h.review)
            pool += [{"author": author, "tconst": h.tconst, "lang": rw.detect_language(h.review),
                      "context": sents[k - 1] if k else "", "sentence": s} for k, s in enumerate(sents)]
        rows += rng.sample(pool, min(per_author, len(pool)))
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


def request(prompt: str) -> list:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": TEMPERATURE, "responseMimeType": "application/json",
                                 "responseSchema": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                                     "id": {"type": "INTEGER"}, "label": {"type": "STRING", "enum": list(LABELS)}},
                                     "required": ["id", "label"]}}}}
    call = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"})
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


def label_pass(rows: list[dict], run: int) -> dict[int, str]:
    """{id: label} for one pass, batch by batch, cached by (model, pass, batch content)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out: dict[int, str] = {}
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        items = "\n".join(json.dumps({"id": r["id"], "context": r["context"], "sentence": r["sentence"]},
                                     ensure_ascii=False) for r in batch)
        key = hashlib.sha1(f"{MODEL}|{run}|{items}".encode()).hexdigest()
        path = CACHE / f"{key}.json"
        if not path.exists():
            path.write_text(json.dumps(request(PROMPT + items), ensure_ascii=False), "utf-8")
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
    ap.add_argument("--dry-run", action="store_true", help="sample and count, no requests")
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    cat = load_catalog(args.data_dir)
    hist = profiles(cat, args.exports_dir, args.critics_dir)
    rows = sample_sentences(hist)
    by_author = pl.DataFrame(rows).group_by("author").len().sort("author")
    print(f"oraciones: {len(rows)}  tandas por pasada: {-(-len(rows) // BATCH)}")
    print(by_author)
    if args.dry_run:
        return
    p1, p2 = label_pass(rows, 1), label_pass(rows, 2)
    both = [r["id"] for r in rows if r["id"] in p1 and r["id"] in p2]
    agree = sum(p1[i] == p2[i] for i in both) / len(both) if both else 0.0
    if agree < MIN_AGREEMENT:
        print(f"acuerdo entre pasadas {agree:.3f} < {MIN_AGREEMENT}: etiquetas ambiguas, se corta (D-154)")
        return
    p3 = label_pass([r for r in rows if r["id"] in p1 and r["id"] in p2 and p1[r["id"]] != p2[r["id"]]], 3)
    for r in rows:
        a, b = p1.get(r["id"]), p2.get(r["id"])
        r["label1"], r["label2"], r["label3"] = a, b, p3.get(r["id"])
        r["label"] = a if a == b else (r["label3"] if r["label3"] in (a, b) else None)
    df = pl.DataFrame(rows)
    df.write_parquet(OUT)
    print(f"acuerdo entre pasadas: {agree:.3f} (n={len(both)})   sin etiqueta final: {df['label'].null_count()}")
    print(df.group_by("label").len().sort("label"))


if __name__ == "__main__":
    main()
