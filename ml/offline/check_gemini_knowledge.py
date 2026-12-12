"""Ask Gemini who directed each film of the Gold Standard sample and swap the ones it does not know.

Films released after MAX_YEAR are swapped too. A replacement keeps the era, vote band and type of the film it replaces, and must itself be known.
Writes data/curated/gold_replacements.csv; answers are cached in data/cache/gemini/.

    python -m ml.offline.check_gemini_knowledge
    python -m ml.offline.build_gold_sample   # applies the replacements
"""

import json
import random
import time
import urllib.error
import urllib.request

import polars as pl

from ml.offline import build_gold_sample as build

# 3.8 Flash allows 20 free requests a day; 3.5 Flash answers this question about the same.
MODEL = "gemini-3.5-flash"
EARLIER_MODEL = "gemini-3.8-flash"  # its cached answers are reused
BATCH = 25
MIN_MIDDLE_RATED = 60  # rubric: films rated 6.0 to 6.9, the bulk of the catalog
MIN_LOW_RATED_KEPT = 36  # low rated films left after making room for them
MAX_PER_COUNTRY_ERA = 5  # rubric: no single country other than these fills an era
UNCAPPED_COUNTRIES = {"US", "GB", ""}
MAX_YEAR = 2024  # Gemini reports not having seen later releases (rubric, "Qué conoce el LLM")
TRIES_PER_FILM = 6
CACHE = build.ROOT / "data" / "cache" / "gemini" / f"knowledge_{MODEL}.json"
PROMPT = ('For each film, say what you actually know. Do not guess: use null when you do not know. '
          'Return a JSON list of {"i": int, "director": string|null, "confidence": "high"|"low"|"none"}.\n\n')


def api_key() -> str:
    for line in (build.ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "GEMINI_API_KEY":
            return value.strip().strip("\"'")
    raise SystemExit("GEMINI_API_KEY missing in .env")


def ask(prompt: str) -> list:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"})
    last = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(json.load(response)["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 503):
                raise SystemExit(f"Gemini HTTP {error.code}") from None
            last = error.code
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            last = type(error).__name__
        time.sleep(30 * (attempt + 1))
    raise SystemExit(f"Gemini gave up ({last}); rerun to continue from the cache")


def name_parts(name: str) -> list[str]:
    name = name.replace("ł", "l").replace("Ł", "L").replace("ø", "o").replace("Ø", "O")
    return [w for w in (build.normalize(part) for part in name.split()) if w]


def knows(film: dict, answer: dict) -> bool:
    """Lenient on spelling: same name without spaces and hyphens, or same surname."""
    got = name_parts(answer.get("director") or "")
    if not got:
        return False
    given = "".join(got)
    for director in film["director_names"]:
        parts = name_parts(director)
        if parts and ("".join(parts) in given or parts[-1] in got):
            return True
    return False


def over_country_cap(films: dict, tconsts: list[str], kinds: dict) -> list[str]:
    """Films beyond the cap of their country and era; typed strata stay first, then the most voted."""
    kept: build.Counter = build.Counter()
    excess = []
    for t in sorted(tconsts, key=lambda t: (kinds[t] == "other", -films[t]["num_votes"], t)):
        key = films[t]["country"], films[t]["era"]
        if key[0] in UNCAPPED_COUNTRIES:
            continue
        kept[key] += 1
        if kept[key] > MAX_PER_COUNTRY_ERA:
            excess.append(t)
    return excess


def is_middle(film: dict) -> bool:
    return 6.0 <= film["average_rating"] < 7.0


def middle_swaps(films: dict, tconsts: list[str], rows: list[dict], kinds: dict, handmade: set) -> list[str]:
    """Untyped, non-top films to give up so that enough middle rated films fit.

    Surplus low rated films go first, then films rated 8 or more (oldest era first), then 7 to 8.
    Hand proposed films stay, and so does any film whose genre is at its floor.
    """
    new = {r["out_tconst"]: r["in_tconst"] for r in rows}
    current = [new.get(t, t) for t in tconsts]
    need = MIN_MIDDLE_RATED - sum(is_middle(films[t]) for t in current)
    if need <= 0:
        return []
    free = sorted(t for t in tconsts if t not in new and t not in handmade and kinds[t] == "other" and not films[t]["top"])
    random.Random(build.SEED).shuffle(free)
    surplus = max(sum(films[t]["low"] for t in current) - MIN_LOW_RATED_KEPT, 0)
    low = [t for t in free if films[t]["low"]][:surplus]
    rest = [t for t in free if not films[t]["low"] and not is_middle(films[t])]
    rest.sort(key=lambda t: (films[t]["average_rating"] < 8, films[t]["era"] != "classic"))
    genres = build.Counter(g for t in current for g in films[t]["genres"])
    outs = []
    for t in low + rest:
        floored = [g for g in films[t]["genres"] if g in build.GENRE_FLOOR]
        if len(outs) < need and all(genres[g] > build.GENRE_FLOOR[g] for g in floored):
            genres.subtract(floored)
            outs.append(t)
    return outs


def merge_replacements(old: list[dict], new: list[dict]) -> list[dict]:
    """Keep earlier swaps; swapping out a film that was itself a replacement updates its row."""
    rows = [dict(r) for r in old]
    by_incoming = {r["in_tconst"]: r for r in rows}
    for r in new:
        earlier = by_incoming.get(r["out_tconst"])
        if earlier is None:
            rows.append(r)
        else:
            earlier.update({k: r[k] for k in ("in_tconst", "in_title", "in_year", "reason", "model")})
    return rows


def check(films: dict, tconsts: list[str], cache: dict) -> None:
    pending = [t for t in tconsts if t not in cache]
    for start in range(0, len(pending), BATCH):
        chunk = pending[start:start + BATCH]
        listing = "\n".join(f'{i}. {films[t]["title"]} ({films[t]["year"]})' for i, t in enumerate(chunk))
        answers = {a["i"]: a for a in ask(PROMPT + listing)}
        cache.update({t: {**answers[i], "model": MODEL} for i, t in enumerate(chunk) if i in answers})
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"checked {min(start + BATCH, len(pending))}/{len(pending)}", flush=True)


def main() -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    for model in (EARLIER_MODEL, MODEL):
        answers = CACHE.with_name(f"knowledge_{model}.json")
        if answers.exists():
            for tconst, answer in json.loads(answers.read_text(encoding="utf-8")).items():
                cache.setdefault(tconst, {"model": model, **answer})
    films = build.load_films()
    sample = pl.read_csv(build.CURATED / "gold_sample_250.csv")
    pairs = pl.read_csv(build.CURATED / "gold_pairs_210.csv")
    pair_films = sorted(set(pairs["tconst_a"]) | set(pairs["tconst_b"]))
    check(films, sample["tconst"].to_list(), cache)

    missing = [t for t in sample["tconst"]
               if films[t]["year"] > MAX_YEAR or not knows(films[t], cache.get(t, {}))]

    groups = build.resolve_candidates(films)
    path = build.CURATED / "gold_replacements.csv"
    earlier = pl.read_csv(path).to_dicts() if path.exists() else []
    for r in earlier:
        r["gemini_answer"] = r["gemini_answer"] or ""
    dropped = {r["out_tconst"] for r in earlier}  # never bring a swapped out film back
    excluded = set(sample["tconst"]) | set(pair_films) | set(groups["reference"]) | dropped
    handmade = {t for group in groups.values() for t in group}
    kinds = {r["tconst"]: r["stratum"].split(":")[1] for r in sample.iter_rows(named=True)}
    cached_tmdb = [t for t in films if t not in excluded and films[t]["year"] <= MAX_YEAR and (build.CACHE / f"{t}.json").exists()]
    build.add_languages(films, sorted(set(cached_tmdb) | set(sample["tconst"])))
    crowded = over_country_cap(films, [t for t in sample["tconst"] if t not in missing], kinds)
    missing += crowded
    print(f"to replace in sample: {len(missing)} ({len(crowded)} over the country cap)")
    countries = build.Counter((films[t]["country"], films[t]["era"]) for t in sample["tconst"] if t not in missing)

    rng = random.Random(build.SEED)
    order = build.weighted_order(films, cached_tmdb, rng)
    directors = build.Counter(d for t in sample["tconst"] for d in films[t]["director_ids"])

    def traits(t: str) -> tuple:
        return films[t]["low"], films[t]["language"] != "en", films[t]["top"]

    rows, used = [], set()

    def swap(outs: list[str], reason, wanted=lambda film: True) -> None:
        """Replace each of `outs` with a known film of its cell and type that passes `wanted`."""
        options = {}
        for t in outs:
            kind = kinds[t]
            if kind == "other":
                found = [c for c in order if c not in handmade]
            else:
                found = [c for c in order if c in groups.get(kind, [])]
            found = [c for c in found if films[c]["cell"] == films[t]["cell"] and wanted(films[c])]
            # Same quota traits first, then same main genre.
            found.sort(key=lambda c: (sum(a != b for a, b in zip(traits(c), traits(t))),
                                      films[c]["genres"][:1] != films[t]["genres"][:1]))
            options[t] = found

        for _ in range(TRIES_PER_FILM):
            waiting = [t for t in outs if t not in {r["out_tconst"] for r in rows}]
            proposals = {}
            for t in waiting:
                pending = build.Counter((films[c]["country"], films[c]["era"]) for c in proposals.values())
                free = [c for c in options[t] if c not in used and c not in proposals.values()
                        and all(directors[d] + sum(d in films[p]["director_ids"] for p in proposals.values())
                                < build.MAX_PER_DIRECTOR for d in films[c]["director_ids"])
                        and (films[c]["country"] in UNCAPPED_COUNTRIES
                             or countries[key := (films[c]["country"], films[c]["era"])] + pending[key] < MAX_PER_COUNTRY_ERA)]
                if free:
                    proposals[t] = free[0]
            if not proposals:
                break
            check(films, list(proposals.values()), cache)
            for out, new in proposals.items():
                used.add(new)
                if knows(films[new], cache.get(new, {})):
                    directors.update(films[new]["director_ids"])
                    directors.subtract(films[out]["director_ids"])
                    countries[films[new]["country"], films[new]["era"]] += 1
                    rows.append({"out_tconst": out, "out_title": films[out]["title"], "out_year": films[out]["year"],
                                 "in_tconst": new, "in_title": films[new]["title"], "in_year": films[new]["year"],
                                 "reason": reason(out), "gemini_answer": cache[out].get("director") or "",
                                 "model": cache[out]["model"]})

    swap(missing, lambda out: ("country_cap" if out in crowded else
                               "release_year" if films[out]["year"] > MAX_YEAR else "unknown_to_llm"))
    middle = middle_swaps(films, sample["tconst"].to_list(), rows, kinds, handmade)
    for t in middle:
        countries[films[t]["country"], films[t]["era"]] -= 1
    swap(middle, lambda out: "rating_quota", is_middle)
    missing += middle

    for r in rows:
        print(f"  {r['out_title']} ({r['out_year']}, said: {r['gemini_answer'] or '-'}) -> {r['in_title']} ({r['in_year']})")
    left = [films[t]["title"] for t in missing if t not in {r["out_tconst"] for r in rows}]
    print(f"replaced {len(rows)}; without replacement: {left}")
    if rows:
        pl.DataFrame(merge_replacements(earlier, rows)).write_csv(path)


if __name__ == "__main__":
    main()
