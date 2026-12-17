"""Build the agent's offline artifacts (plots, franchise/companies, RT embeddings, plot embeddings).

    python -m ml.offline.build_agent_artifacts --only plots,extras,cast,rt,plot_minilm --data-dir data/artifacts

Reads data/cache/wiki.sqlite, data/cache/tmdb.sqlite and data/cache/rt_full/minilm_agg.npz (all local, no network).
plot_minilm encodes only the plot text and checkpoints per chunk, so it can resume.
"""

import argparse
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
PLOT_SECTIONS = ("plot", "synopsis", "plot summary")
THEME_SECTIONS = ("themes", "theme", "analysis", "thematic analysis", "themes and analysis",
                  "themes and influences", "themes and interpretations", "themes and inspirations")
MIN_THEMES = 200
CHUNK = 500


def _catalog_tconsts(data_dir: Path) -> list[str]:
    return pl.read_parquet(data_dir / "catalog_7axes.parquet", columns=["tconst"])["tconst"].to_list()


def _pick(sections: dict, names: tuple[str, ...]) -> str | None:
    lowered = {k.strip().lower(): v for k, v in sections.items()}
    for name in names:
        text = lowered.get(name)
        if text and text.strip():
            return text.strip()
    return None


def build_plots(data_dir: Path, wiki_db: Path, tmdb_db: Path) -> pl.DataFrame:
    wiki = sqlite3.connect(wiki_db)
    sections = {}
    query = ("SELECT l.tconst, a.sections_json FROM wiki_links l JOIN wiki_articles a ON a.wiki_title = l.wiki_title "
             "WHERE l.status='ok' AND a.status='ok'")
    for tconst, raw in wiki.execute(query):
        sections[tconst] = json.loads(raw) if raw else {}
    tmdb = sqlite3.connect(tmdb_db)
    overviews = {}
    for tconst, raw in tmdb.execute("SELECT tconst, payload FROM tmdb_movies WHERE status='ok'"):
        overview = (json.loads(raw) or {}).get("overview") if raw else None
        if overview and overview.strip():
            overviews[tconst] = overview.strip()
    rows = []
    for tconst in _catalog_tconsts(data_dir):
        sec = sections.get(tconst, {})
        plot, source = _pick(sec, PLOT_SECTIONS), "wiki"
        if plot is None:
            plot, source = overviews.get(tconst), "tmdb"
        if plot is None:
            continue
        themes = _pick(sec, THEME_SECTIONS)
        rows.append({"tconst": tconst, "plot": plot, "plot_source": source,
                     "themes_text": themes if themes and len(themes) > MIN_THEMES else None})
    return pl.DataFrame(rows, schema={"tconst": pl.Utf8, "plot": pl.Utf8, "plot_source": pl.Utf8,
                                      "themes_text": pl.Utf8})


def build_extras(data_dir: Path, tmdb_db: Path) -> pl.DataFrame:
    tmdb = sqlite3.connect(tmdb_db)
    found = {}
    for tconst, raw in tmdb.execute("SELECT tconst, payload FROM tmdb_movies WHERE status='ok'"):
        payload = json.loads(raw) if raw else {}
        coll = (payload.get("belongs_to_collection") or {}).get("name")
        coll = re.sub(r"\s+Collection$", "", coll).strip() if coll else None
        companies = [c["name"] for c in payload.get("production_companies") or [] if c.get("name")]
        found[tconst] = (coll or None, companies)
    rows = [{"tconst": t, "collection": found.get(t, (None, []))[0], "companies": found.get(t, (None, []))[1]}
            for t in _catalog_tconsts(data_dir)]
    return pl.DataFrame(rows, schema={"tconst": pl.Utf8, "collection": pl.Utf8, "companies": pl.List(pl.Utf8)})


def build_cast(data_dir: Path, tmdb_db: Path, top: int = 10) -> pl.DataFrame:
    """cast_top.parquet in the schema catalog.py reads: tconst, top_cast (by TMDb order), tagline."""
    tmdb = sqlite3.connect(tmdb_db)
    rows = []
    wanted = set(_catalog_tconsts(data_dir))
    for tconst, raw in tmdb.execute("SELECT tconst, payload FROM tmdb_movies WHERE status='ok'"):
        if tconst not in wanted or not raw:
            continue
        payload = json.loads(raw)
        cast = sorted(((payload.get("credits") or {}).get("cast") or []), key=lambda c: c.get("order", 999))
        names = [c["name"] for c in cast if c.get("name")][:top]
        tagline = (payload.get("tagline") or "").strip() or None
        rows.append({"tconst": tconst, "top_cast": names, "tagline": tagline})
    return pl.DataFrame(rows, schema={"tconst": pl.String, "top_cast": pl.List(pl.String), "tagline": pl.String})


def build_rt(data_dir: Path, rt_npz: Path) -> int:
    tconsts = _catalog_tconsts(data_dir)
    base = pl.read_parquet(data_dir / "catalog_base.parquet", columns=["tconst"])["tconst"].to_list()
    if base != tconsts:
        raise ValueError("catalog_base and catalog_7axes row order differ; cannot align rt agg")
    z = np.load(rt_npz)
    if z["sum_emb"].shape[0] != len(tconsts):
        raise ValueError("rt agg rows do not match the catalog")
    np.savez(data_dir / "rt_minilm_agg.npz", tconst=np.array(tconsts), sum_emb=z["sum_emb"].astype(np.float32),
             cnt=z["cnt"].astype(np.int32))
    return len(tconsts)


def build_plot_minilm(data_dir: Path) -> int:
    os.environ["DATA_DIR"] = str(data_dir)
    from ml.engine.text_encoder_onnx import encode_texts

    plots = pl.read_parquet(data_dir / "film_plots.parquet")
    tconsts, texts = plots["tconst"].to_list(), plots["plot"].to_list()
    ckpt = data_dir / "_plot_minilm_ckpt"
    ckpt.mkdir(exist_ok=True)
    start = time.time()
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    for i in range(n_chunks):
        path = ckpt / f"{i:04d}.npy"
        if path.exists():
            continue
        emb = encode_texts(texts[i * CHUNK:(i + 1) * CHUNK])
        np.save(path, emb.astype(np.float16))
        print(f"chunk {i + 1}/{n_chunks} done, {time.time() - start:.0f}s elapsed", flush=True)
    emb = np.concatenate([np.load(ckpt / f"{i:04d}.npy") for i in range(n_chunks)])
    np.savez(data_dir / "plot_minilm.npz", tconst=np.array(tconsts), emb=emb.astype(np.float16))
    return len(tconsts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="plots,extras,cast,rt,plot_minilm")
    p.add_argument("--data-dir", type=Path, default=Path(os.getenv("DATA_DIR") or ROOT / "data" / "artifacts"))
    p.add_argument("--cache-dir", type=Path, default=CACHE)
    a = p.parse_args()
    steps = set(a.only.split(","))
    d, c = a.data_dir.resolve(), a.cache_dir
    if "plots" in steps:
        df = build_plots(d, c / "wiki.sqlite", c / "tmdb.sqlite")
        df.write_parquet(d / "film_plots.parquet")
        print("film_plots", df.height, "wiki:", int((df["plot_source"] == "wiki").sum()),
              "themes:", int(df["themes_text"].is_not_null().sum()))
    if "extras" in steps:
        df = build_extras(d, c / "tmdb.sqlite")
        df.write_parquet(d / "film_extras.parquet")
        print("film_extras", df.height, "collection:", int(df["collection"].is_not_null().sum()))
    if "cast" in steps:
        df = build_cast(d, c / "tmdb.sqlite")
        df.write_parquet(d / "cast_top.parquet")
        print("cast_top", df.height, "with cast:", int((df["top_cast"].list.len() > 0).sum()))
    if "rt" in steps:
        print("rt_minilm_agg", build_rt(d, c / "rt_full" / "minilm_agg.npz"))
    if "plot_minilm" in steps:
        print("plot_minilm", build_plot_minilm(d))


if __name__ == "__main__":
    main()
