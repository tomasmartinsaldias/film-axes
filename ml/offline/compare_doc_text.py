"""Compare doc_text recipes for the Layer 1 Ridge on the 250 Gold Standard films.

Features are only the 14 anchor cosines and their 7 polar differences, so the comparison isolates the text.
Wikipedia extracts are cached untrimmed in data/cache/wiki_gold.json; embeddings in data/cache/embeddings/.

Usage: python ml/offline/compare_doc_text.py
"""

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from contracts.schemas import AXES

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
WIKI_CACHE = CACHE / "wiki_gold.json"
MODEL = "BAAI/bge-large-en-v1.5"
ALPHAS = np.logspace(-3, 2, 16)
USER_AGENT = "film-axes/0.1 (offline-data-pipeline)"

HEADING = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
# A subsection inherits the kind of its parent unless its own heading names one.
KINDS = {
    "excluded": ("box office", "home media", "accolades", "awards", "marketing", "release", "soundtrack",
                 "cast", "references", "external links", "see also", "notes", "bibliography", "sequel"),
    "plot": ("plot", "synopsis", "premise"),
    "themes": ("theme", "analysis", "interpretation", "style"),
    "making": ("filming", "cinematograph", "photography", "design", "editing", "visual", "production"),
    "reception": ("reception", "critical"),
}


def get_json(url: str, params: dict) -> dict:
    request = urllib.request.Request(url, data=urllib.parse.urlencode(params).encode(),
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == 7:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 5 * (attempt + 1)))
    raise RuntimeError("unreachable")


def fetch_wiki(tconsts: list[str]) -> dict[str, str]:
    cache = json.loads(WIKI_CACHE.read_text(encoding="utf-8")) if WIKI_CACHE.exists() else {}
    pending = [t for t in tconsts if t not in cache]
    if pending:
        query = (
            "SELECT ?imdb ?title WHERE { VALUES ?imdb { %s } ?f wdt:P345 ?imdb. "
            "?a schema:about ?f; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title. }"
        ) % " ".join(f'"{t}"' for t in pending)
        rows = get_json("https://query.wikidata.org/sparql", {"query": query, "format": "json"})
        titles = {b["imdb"]["value"]: b["title"]["value"] for b in rows["results"]["bindings"]}
        for i, tconst in enumerate(pending):
            text = ""
            if tconst in titles:
                data = get_json("https://en.wikipedia.org/w/api.php", {
                    "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                    "titles": titles[tconst], "format": "json"})
                text = next(iter(data["query"]["pages"].values())).get("extract", "")
                time.sleep(2)
            cache[tconst] = text
            if i % 20 == 19 or i == len(pending) - 1:
                WIKI_CACHE.parent.mkdir(parents=True, exist_ok=True)
                WIKI_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                print(f"wikipedia {i + 1}/{len(pending)}", flush=True)
    return cache


def sections(text: str) -> list[tuple[str, str]]:
    """(kind, body) pairs in article order."""
    matches = list(HEADING.finditer(text))
    out, parents = [], {}
    for i, match in enumerate(matches):
        level, heading = len(match.group(1)), match.group(2).lower()
        inherited = next((parents[p] for p in sorted(parents, reverse=True) if p < level), None)
        own = next((k for k, words in KINDS.items() if any(w in heading for w in words)), None)
        kind = "excluded" if inherited == "excluded" else own or inherited
        parents = {p: k for p, k in parents.items() if p < level} | {level: kind}
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if kind and kind != "excluded" and body:
            out.append((kind, body))
    return out


def clip_words(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


def build_texts(row: dict, tmdb: dict, article: str) -> dict[str, str]:
    directors = ", ".join(row["director_names"][:4])
    keywords = ", ".join(k["name"] for k in tmdb.get("keywords", {}).get("keywords", [])[:20])
    head = f"{row['title']} ({row['year']}) | Director: {directors} | Genres: {', '.join(row['genres'])}"
    head += f" | Keywords: {keywords}"
    overview = tmdb.get("overview") or ""
    found = sections(article)

    def of(kind: str, limit: int) -> str:
        return clip_words(" ".join(body for k, body in found if k == kind), limit)

    # As in PR #29: plot, themes and reception in article order, one shared cap (no production).
    current = clip_words(" ".join(b for k, b in found if k != "making"), 3500)
    craft = [of("themes", 3000), of("making", 3000), of("reception", 2000)]
    parts = {
        "tmdb": [head, overview],
        "actual": [head, overview, current],
        "sin_trama": [head, *craft],
        "combinada": [head, *craft, overview, of("plot", 1000)],
    }
    return {name: " | ".join(p for p in chunks if p) for name, chunks in parts.items()}


def embed(texts: list[str], model) -> np.ndarray:
    """L2-normalized mean of the embeddings of consecutive chunks that fit the model, so nothing is cut."""
    tokenizer, size = model.tokenizer, model.max_seq_length - 2
    chunks, owners = [], []
    for i, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        for start in range(0, max(len(ids), 1), size):
            chunks.append(tokenizer.decode(ids[start:start + size]))
            owners.append(i)
    vectors = model.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    out = np.zeros((len(texts), vectors.shape[1]))
    np.add.at(out, owners, vectors)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def cached_embed(name: str, texts: list[str], model) -> np.ndarray:
    key = hashlib.sha1(json.dumps([MODEL, texts]).encode()).hexdigest()[:12]
    path = CACHE / "embeddings" / f"{name}-{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = embed(texts, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    print(f"embedded {name}", flush=True)
    return vectors


def director_groups(director_ids: list[list[str]]) -> np.ndarray:
    """Films sharing any director end up in the same group."""
    parent = list(range(len(director_ids)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[str, int] = {}
    for i, ids in enumerate(director_ids):
        for director in ids:
            parent[root(i)] = root(seen.setdefault(director, i))
    return np.array([root(i) for i in range(len(director_ids))])


def inner_score(x: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float) -> float:
    error = 0.0
    for train, test in GroupKFold(5).split(x, y, groups):
        error += ((Ridge(alpha=alpha).fit(x[train], y[train]).predict(x[test]) - y[test]) ** 2).sum()
    return error / len(y)


def nested_cv(fit_x: list[np.ndarray], y: np.ndarray, groups: np.ndarray,
              test_x: list[np.ndarray] | None = None) -> np.ndarray:
    """Out-of-fold predictions. With several feature sets, the inner CV picks one along with alpha."""
    test_x = test_x or fit_x
    predictions = np.zeros(len(y))
    for train, test in GroupKFold(5).split(y, y, groups):
        _, alpha, which = min((inner_score(x[train], y[train], groups[train], a), a, i)
                              for i, x in enumerate(fit_x) for a in ALPHAS)
        model = Ridge(alpha=alpha).fit(fit_x[which][train], y[train])
        predictions[test] = model.predict(test_x[which][test])
    return predictions


def main() -> None:
    from sentence_transformers import SentenceTransformer

    gold = pl.read_csv(ROOT / "data" / "curated" / "gold_standard_250.csv")
    catalog = pl.read_parquet(ROOT / "data" / "artifacts" / "catalog_base.parquet")
    films = gold.join(catalog.select("tconst", "genres", "director_ids", "director_names"),
                      on="tconst", how="left", maintain_order="left")
    wiki = fetch_wiki(films["tconst"].to_list())

    texts: dict[str, list[str]] = {}
    for row in films.iter_rows(named=True):
        tmdb = json.loads((CACHE / "tmdb" / f"{row['tconst']}.json").read_text(encoding="utf-8"))
        for name, text in build_texts(row, tmdb, wiki[row["tconst"]]).items():
            texts.setdefault(name, []).append(text)

    anchors = yaml.safe_load((ROOT / "data" / "curated" / "anchors_14.yaml").read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL)
    poles = [anchors["axes"][axis][pole]["en"] for axis in AXES for pole in ("pos", "neg")]
    anchor_vectors = model.encode(poles, normalize_embeddings=True)

    features = {}
    for name, docs in texts.items():
        cos = cached_embed(name, docs, model) @ anchor_vectors.T
        features[name] = np.hstack([cos, cos[:, 0::2] - cos[:, 1::2]])

    groups = director_groups(films["director_ids"].to_list())
    names = ["tmdb", "actual", "sin_trama", "combinada"]
    rows = []
    for k, axis in enumerate(AXES):
        y = films[f"ax_{axis}"].to_numpy()
        predictions = {f"ridge_{n}": nested_cv([features[n]], y, groups) for n in names}
        predictions["ridge_elige"] = nested_cv([features[n] for n in names], y, groups)
        for n in names[1:]:  # trained with Wikipedia, applied to a film that has none
            predictions[f"{n}_sin_wiki"] = nested_cv([features[n]], y, groups, [features["tmdb"]])
        for n in names:  # anchors alone, no training
            predictions[f"anclas_{n}"] = features[n][:, 14 + k]
        rows.append({"axis": axis} | {n: float(spearmanr(p, y).statistic) for n, p in predictions.items()})
        print(f"done {axis}", flush=True)

    table = pl.DataFrame(rows)
    means = {"axis": "media"} | {c: float(table[c].mean()) for c in table.columns[1:]}
    table = pl.concat([table, pl.DataFrame([means])])
    print("\nSpearman rho, nested GroupKFold by director (N = %d)" % films.height)
    for column in table.columns[1:]:
        print(f"{column:22s}" + " ".join(f"{a[:8]}={v:+.2f}" for a, v in zip(table["axis"], table[column])))
    out = CACHE / "review" / "compare_doc_text.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out)
    lengths = {n: int(np.median([len(t) for t in d])) for n, d in texts.items()}
    print(f"median chars: {lengths}\nsaved {out}")


if __name__ == "__main__":
    main()
