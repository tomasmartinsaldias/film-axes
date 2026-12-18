"""D-244: E9 distinctive review words, counting unit film vs franchise (both with film-text and proper-name filters).

Pre-registered rule (decisiones.md D-244), applied literally:
  concentration = share of the top-20 words where more than half of the films containing the word in the target
                  reviews come from a single TMDB collection (films without collection never concentrate).
  condition (1): film-unit concentration <= 10% in the majority of exports with reviews.
  condition (2): blind A/B by Tomas on his own export (lists.md / key.json in data/eval/e9_ab/, key is never printed).

Usage: python -m ml.eval.e9_unit_compare [--data DIR] [--exports-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from ml.engine import review_words as rw
from ml.engine.catalog import load_catalog
from ml.offline.build_review_background import DEFAULT_CRITICS_DIR, build_background
from ml.engine.letterboxd_parser import parse_letterboxd_zip

TOP = 20
AB_USER = "trener2603"
AB_SEED = 244
VARIANTS = ("old", "film", "franchise")


def _words(hist, bg, ctx, variant):
    film_text, names, coll = ctx
    kw = {} if variant == "old" else {"unit": variant, "film_text": film_text, "proper_names": names, "collection": coll}
    return rw.distinctive_word_forms(hist, bg, k=TOP, **kw)


def _concentration(hist, forms_list, ctx, variant):
    """Share of the words with > half of their films in one collection (films as counted by the variant's tokens)."""
    film_text, names, coll = ctx
    loved = rw._loved_mask(hist)
    target = [h for h in rw._recent_loved_items(hist, loved) if h.review]
    if not forms_list or not target:
        return None
    langs = [rw.detect_language(h.review) for h in target]
    lang = "es" if sum(x == "es" for x in langs) >= len(langs) / 2 else "en"
    flt = None if variant == "old" else rw.ReviewFilter(lang, (h.review for h in hist if h.review), film_text, names)
    toks = {h.tconst: set() for h in target}
    for h in target:
        ts = flt.tokens(h.tconst, h.review) if flt else rw.tokenize(h.review)
        toks[h.tconst] |= set(ts)
    hits = 0
    for _, forms in forms_list:
        films = [t for t, ts in toks.items() if ts & forms]
        by_coll = Counter(coll[t] for t in films if t in coll)
        hits += bool(films) and bool(by_coll) and by_coll.most_common(1)[0][1] > len(films) / 2
    return hits / len(forms_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "data/artifacts"))
    ap.add_argument("--exports-dir", default="data/raw/letterboxd")
    a = ap.parse_args()
    cat = load_catalog(Path(a.data))
    bg = rw.load_background(a.data)
    if not bg:  # no review_background.json in the artifacts: build the same one in memory (never written)
        bg = rw.ReviewBackground(sources=build_background(DEFAULT_CRITICS_DIR, Path(a.exports_dir), cat)["sources"])
    ctx = rw.build_film_context(cat)
    with_cast = sum(1 for t in ctx[0] if t in cat.cast_by_tconst)
    print(f"film_text for {len(ctx[0])} catalog films; cast for {with_cast}; "
          f"{len(ctx[1])} name-candidate tokens; {len(ctx[2])} films with a collection")

    rows, lost_all, ab = [], {}, {}
    for z in sorted(Path(a.exports_dir).glob("*.zip")):
        user = z.stem.split("-")[1] if "-" in z.stem else z.stem
        hist, _, _ = parse_letterboxd_zip(z.read_bytes(), cat)
        res = {v: _words(hist, bg, ctx, v) for v in VARIANTS}
        if not res["film"] and not res["franchise"]:
            print(f"{user}: not enough loved reviews, skipped")
            continue
        conc = {v: _concentration(hist, res[v], ctx, v) for v in VARIANTS}
        rows.append((user, {v: (len(res[v]), conc[v]) for v in VARIANTS}))
        lost_all[user] = [w for w, _ in res["film"] if w not in {x for x, _ in res["franchise"]}]
        ab[user] = {v: [w for w, _ in res[v]] for v in ("film", "franchise")}

    print(f"\nTop-{TOP} words per variant: n words / concentration (share of words > half from one collection)")
    print(f"{'user':<16}" + "".join(f"{v:>20}" for v in VARIANTS))
    for user, d in rows:
        print(f"{user:<16}" + "".join(f"{d[v][0]:>8} / {'n/a' if d[v][1] is None else format(d[v][1], '.0%'):>7}   " for v in VARIANTS))
    print("\nWords with `film` that are lost with `franchise`:")
    for user, ws in lost_all.items():
        print(f"  {user}: {len(ws)} -> {', '.join(ws) if ws else '-'}")

    ok = [u for u, d in rows if d["film"][1] is not None and d["film"][1] <= 0.10]
    c1 = len(ok) > len(rows) / 2
    print(f"\ncondition (1): film concentration <= 10% in {len(ok)}/{len(rows)} exports -> {'ok' if c1 else 'no'}")
    print("condition (2): pending blind A/B (data/eval/e9_ab/lists.md)")

    if AB_USER in ab:
        out = Path("data/eval/e9_ab")
        out.mkdir(parents=True, exist_ok=True)
        order = ["film", "franchise"]
        random.Random(AB_SEED).shuffle(order)
        key = dict(zip(("X", "Y"), order))
        text = "# E9: dos listas de palabras de tus reseñas (a ciegas)\n\n" + "\n".join(
            f"## Lista {lab}\n\n" + ", ".join(ab[AB_USER][v]) + "\n" for lab, v in key.items())
        (out / "lists.md").write_text(text, encoding="utf-8")
        (out / "key.json").write_text(json.dumps(key), encoding="utf-8")
        print(f"\nblind lists for {AB_USER} written to {out / 'lists.md'} (key kept apart)")


if __name__ == "__main__":
    main()
